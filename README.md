# eval-miner

eval-miner turns production LLM logs into a growing eval dataset with no hand curation.

Every night it reads new gateway logs and picks out the interactions worth keeping: failures, retries, thumbs-downs, prompt injections and requests it has never seen. It turns each one into a labeled test case with a rubric, assertions and an expected behavior. Labels it is confident about go straight into the dataset. The rest go to a human review queue. Each night ends with a new, versioned dataset, and any model or prompt can be checked against it for regressions.

> In two weeks of simulated production traffic (7,000 requests), it built **336 test cases across 19 categories**. **74% were auto-labeled at 100% accuracy** against hidden ground truth, and the remaining 26% went to reviewers. It caught a degraded model: pass rate **−11.9 points**, **41 cases that used to pass now fail**, CI exit code 1.

It runs offline on a laptop: pure numpy, no API keys, no GPU. Ollama is optional, used as the LLM judge or as a model to evaluate.

![Dashboard after 14 simulated days: 336 cases, growth by label source, cases per category, category x difficulty coverage](docs/images/dashboard-overview.png)

## Architecture

```
gateway JSON logs ─┐                                     nightly (cron / Task Scheduler / compose loop)
OTel trace export ─┼─► ingest ─► annotate ─► sample ─► cluster ─► label ─► route ─► export ─► regress
SQLite log table ──┘   redact     signals    3 modes   DBSCAN     judge    auto ▸ dataset   vN.jsonl   any endpoint
                       dedupe     difficulty           names      rubric   human ▸ queue    manifest   exit 1 on drop
                       feedback   behavior             novelty    asserts         │
                                                                                  ▼
                                                     review API + page   ·   Streamlit dashboard
```

| Stage | What it does | Module |
|---|---|---|
| **Ingest** | Reads gateway `request served` lines, OpenTelemetry `gen_ai.*` spans, or a SQLite table, all into one schema: prompt, system prompt, response, model, feature, latency, tokens, session, feedback. Redacts PII (email, phone, Luhn-checked card numbers, API keys, IPs) before anything is stored. Dedupes, merges separate `feedback` events (up, down, edited) onto their request, and keeps a watermark so each night reads only new lines. Feedback that arrives a night after its request updates the stored case and re-labels it, so a late thumbs-down can pull an auto-accepted case back into review. | `ingest.py`, `redact.py` |
| **Annotate** | Detects retries: a similar prompt in the same session within 3 minutes. Flags errors, refusals, slow responses (over 2× p95), unusually long or short responses, thumbs-down, edits and injection attempts. Rates difficulty (simple, moderate, hard, adversarial) and the expected behavior (answer, refuse, clarify). | `signals.py` |
| **Sample** | Three modes. `uniform` is a random baseline. `stratified` keeps every feature × model × status segment. `signal` gives more weight to thumbs-down, retries, errors and injections. | `sampling.py` |
| **Cluster** | Hashed TF-IDF embeddings, then cosine DBSCAN; anything outside a cluster is a **novel** request. Clusters get names from their distinctive words. Each night's sample is clustered together with existing cases, so category names stay stable from one night to the next. | `embed.py`, `cluster.py` |
| **Label** | Votes from a heuristic judge, N runs of an LLM judge (optional) and user signals are combined into a confidence score (below). Each case gets a 1–5 quality score, expected behavior, rubric, `must_contain` and `must_not_contain` assertions, difficulty, category and a reference answer. | `judge.py`, `labels.py` |
| **Route** | Confidence ≥ 0.75 is accepted automatically. Anything lower goes to the human queue, least confident first. | `labels.py`, `store.py` |
| **Dedupe + coverage** | Skips any candidate with cosine similarity > 0.92 to an existing case (numbers count, so *12 + 30* and *55 + 7* stay distinct). Spends the labeling budget round-robin, thinnest category first, capped at 50 cases per category. | `embed.py`, `pipeline.py` |
| **Export** | Writes immutable `datasets/vN.jsonl` plus a manifest: sha256, counts by category, difficulty and behavior, auto vs human labels, 30-day freshness, coverage. | `export.py` |
| **Regress** | Runs any candidate against vN and scores every case on three metrics: quality, assertions and behavior. Reports pass rates by category and difficulty, diffs against the previous run, and exits 1 on a regression. | `regress.py` |
| **Curate** | A FastAPI review API with a single-page review queue, and a Streamlit dashboard (growth, explorer, queue with similar cases, eval runs, reviewer agreement). | `api.py`, `dashboard.py` |

## How a label earns trust

Several independent sources vote pass or fail. Each vote has a weight:

| Voter | Weight |
|---|---|
| Heuristic judge | 4 × its certainty. Certainty is 0.95 when it can verify the answer (arithmetic, a prompt-injection leak, an empty reply) and 0.35 when it can only say "looks on-topic". |
| Each LLM judge run | 2 × 0.6. Run 1 is greedy; later runs sample at temperature 0.7, so agreement between runs shows how stable the verdict is. |
| Thumbs up/down | 2 |
| User retried / edited the answer | 1 (fail) |

```
confidence = |Σ pass weights − Σ fail weights| / (Σ all weights + 1)
```

The `+1` prior means a single weak voter can never auto-accept. Voters that disagree cancel each other out. For example, a verifiably correct answer that the user still retried goes to a human.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest                                        # 73 tests, ~8 s, offline
.venv\Scripts\python -m eval_miner --data-dir data/sim simulate        # 14 simulated days, ~10 s
.venv\Scripts\python -m eval_miner --data-dir data/sim dashboard       # http://localhost:8501
```

Real logs, one night:

```powershell
python -m eval_miner nightly gateway.jsonl otel:traces.json "sqlite:logs.db?table=llm_logs" --candidate replay
```

Each stage also runs on its own: `ingest`, `sample --mode stratified`, `cluster`, `label`, `export`, `regress`, `serve`.

### Evaluating a model

```powershell
python -m eval_miner regress --candidate replay                                   # baseline: logged responses
python -m eval_miner regress --candidate ollama:qwen2.5:0.5b                      # local model
$env:EVAL_MINER_API_KEY="..."; python -m eval_miner regress --candidate "openai:http://localhost:8000/v1#balanced"
```

The `openai:` candidate works with any OpenAI-compatible endpoint, including [self-healing-llm-gateway](https://github.com/osho-m/self-healing-llm-gateway).

### Scheduling

- **Docker:** `docker compose up -d` starts the nightly loop, the review API (`:8077`) and the dashboard (`:8501`). `--profile llm` also starts Ollama for the judge. CI builds the image and smoke-tests the stack.
- **Windows:** `scripts\register-nightly-task.ps1` registers a Task Scheduler job that runs `scripts\nightly.ps1` at 02:00.
- **cron:** `0 2 * * * cd /srv/eval-miner && .venv/bin/python -m eval_miner nightly /var/log/gateway/*.jsonl --candidate replay`

### Configuration (env)

| Var | Default | Effect |
|---|---|---|
| `EVAL_MINER_DATA` | `data` | Working directory (`--data-dir` overrides it) |
| `EVAL_MINER_JUDGE_MODEL` | empty | Ollama model for the LLM judge. Empty means heuristic only. |
| `EVAL_MINER_JUDGE_RUNS` | `3` | LLM judge samples per case |
| `EVAL_MINER_EMBED_MODEL` | empty | Ollama embedding model. Empty means hashed TF-IDF. |
| `EVAL_MINER_API_KEY` | empty | Bearer token for `openai:` candidates |
| `EVAL_MINER_REVIEW_TOKEN` | empty | If set, review writes need `Authorization: Bearer <token>`. Open the page once as `/?token=...` and the browser keeps it. |
| `OLLAMA_URL` | `http://localhost:11434` | |

Any Ollama failure falls back to the offline path and is logged. A failed judge call is never cached, so it is retried the next night.

## Results: 14 simulated days

`python -m eval_miner simulate` generates 500 requests per day in the [self-healing-llm-gateway](https://github.com/osho-m/self-healing-llm-gateway) log format. The traffic covers 12 categories, including prompt injections, ambiguous requests and one-off novel prompts. Around 30% of responses are bad, and users react to them with feedback and retries. A new category (refund questions) appears on day 7. The generator writes ground truth to a separate file. The pipeline never reads that file; only the scorer does.

| | seed 7 | seed 11 (held out) |
|---|---|---|
| Test cases / categories | **336 / 19** | 334 / 19 |
| Auto-labeled → accuracy vs truth | 249 (74%) → **100%** | 245 (73%) → 100% |
| Human-routed → auto label would have been right | 87 → 88.5% | 89 → 88.8% |
| Final label accuracy (after simulated reviewers) | 97.9% | 98.2% |
| Category purity / novel prompts isolated | 100% / 8 of 8 | 100% / 8 of 8 |
| Difficulty / expected-behavior accuracy | 95.8% / 98.2% | 95.5% / 97.9% |
| Day-7 drift category in dataset | 50 cases (cap) | 50 cases (cap) |
| Inter-annotator agreement (2 simulated reviewers) | 91.3% | 89.7% |
| `degrade:0.3` vs `replay` | **−11.9 pts, 41 new failures, flagged** | −10.2 pts, 34 new failures, flagged |

**Growth** (cases per night, seed 7): 49 → 103 → 166 → 216 → 247 → 264 → 269 → 284 → 299 → 321 → 334 → 335 → 336. Growth flattens once each category reaches its cap and new traffic is mostly near-duplicates of existing cases. The refund category is the exception: it starts filling on day 7, as soon as it shows up. The dataset holds more negative cases (208) than positive ones (128) because signal sampling deliberately looks for failures.

**Live LLM judge.** `qwen2.5:0.5b` through Ollama, 3 runs per item, on one night of 300 requests with 30 cases labeled:

| | |
|---|---|
| LLM judge votes matching ground truth | 42 / 90 (47%, about a coin flip) |
| Heuristic judge matching ground truth | 27 / 30 (90%) |
| Auto-accepted | 14 / 30, all 14 correct |
| Sent to humans | 16 / 30. The auto label would have been right for 13 of them. |

A 0.5B model is a poor grader on its own: it gave stub code 5/5. Even so, routing kept the dataset clean. When the weak LLM disagreed with the heuristic, confidence fell below the threshold and the case went to a person, never into the dataset. The cost of a weak judge is more human review, not wrong labels. A stronger local judge (for example `qwen2.5:7b`) should move cases back toward auto-accept.

### What these numbers do and don't show

- **The heuristic judge and the traffic generator come from the same design**, so 100% auto-label accuracy is an upper bound. On real traffic, expect the heuristic to verify fewer cases and more of them to go to humans. That is the routing working as intended, not a failure. The difficulty and behavior rules were tuned on seed 7 and checked on seed 11, which is why both are reported.
- **Simulated reviewers** are the ground truth plus noise (95% and 90% accurate). They test the queue mechanics and the agreement metrics, not real human behavior.
- `eps = 0.55` for clustering was chosen by sweeping held-out seeds. Above about 0.55, DBSCAN chaining starts merging unrelated topics.

## Design notes

- **Redact first.** PII is removed at ingest, so nothing on disk downstream, including the dataset and the review DB, ever holds it. Tests check that no raw email reaches any dataset file. Redaction is regex-based: it does not catch personal names or addresses written in free text (named-entity detection would need a model that App Control blocks here), so treat the dataset as internal.
- **No scipy or scikit-learn.** DBSCAN, k-means++, silhouette and TF-IDF are each a few dozen lines of numpy, because Windows App Control blocks those wheels on the dev machine.
- **SQLite in WAL mode** holds review state. The nightly job, the API and the dashboard write to it at the same time and need atomic status changes. Every human decision is also written to a `reviews` table, which feeds the throughput and agreement metrics.
- **Immutable versions.** Dataset files are created in exclusive mode, `load()` recomputes the sha256 and rejects tampered files, and an export with unchanged content returns the existing version instead of creating a new one.
- **Runs are compared like for like.** `compare()` refuses runs made on different dataset hashes, and every run records its judge id.

## Using real gateway logs

Turn on payload logging in the gateway with `GATEWAY_LOG_PAYLOADS=true` (this also requires `GATEWAY_LOG_JSON=true`). Each `request served` line then includes `messages` and `response`, each capped at 8,000 characters. The flag is off by default because those logs hold raw user content. eval-miner redacts PII on ingest, but the gateway's own log store does not, so set its retention to match.
