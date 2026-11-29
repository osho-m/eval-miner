# eval-miner

[![Live demo](https://img.shields.io/badge/live%20demo-Hugging%20Face%20Space-16233b)](https://huggingface.co/spaces/oshom/eval-miner)
[![CI](https://github.com/osho-m/eval-miner/actions/workflows/ci.yml/badge.svg)](https://github.com/osho-m/eval-miner/actions/workflows/ci.yml)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-16233b)

**Production LLM logs in, a growing eval dataset out, with no hand curation.**

Every night eval-miner reads new LLM gateway logs and keeps the interactions worth testing: failures, retries, thumbs-downs, prompt injections, requests it has never seen. Each one becomes a labeled test case with a rubric, assertions and an expected behavior. Labels the machine can verify go straight into a versioned dataset; the rest wait for a reviewer. Any model or prompt change is then scored against that dataset, and a regression fails the build.

**[Open the live demo →](https://huggingface.co/spaces/oshom/eval-miner)** 14 simulated nights of traffic, a real review queue you can work, and the regression it caught.

![The dashboard after 14 simulated nights: the bulletin row, dataset growth by label source, the cold front on the eval run that regressed, cases per category and coverage by difficulty](docs/images/dashboard-overview.png)

## The result

On two weeks of simulated production traffic (7,000 requests), eval-miner built **336 test cases across 19 categories**. **76% were labeled by the machine at 100% accuracy** against hidden ground truth, and the other 24% went to reviewers. When a degraded model was scored against the dataset, it was flagged: pass rate **−12.5 points**, **43 cases that used to pass now fail**, exit code 1.

It runs offline on a laptop: pure numpy, no API keys, no GPU. Ollama is optional, as an LLM judge or as a model to evaluate.

### What to look at in the demo

1. **Overview.** The bulletin row says what tonight's run produced. The growth chart splits machine-labeled (blue) from human-reviewed (purple) cases. On *Where quality changed*, the blue triangles are a cold front: the run where a degraded model dropped the pass rate.
2. **Review queue.** The cases the machine was unsure about, least confident first, each with its votes, rubric, assertions and the closest cases already kept. Enter a name and approve, edit or reject; the demo resets when the Space restarts.
3. **Eval runs.** Every run's pass rate by category and difficulty, with the categories that dropped more than 20 points in red and the count of cases that flipped from pass to fail.

## How it works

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
| **Ingest** | Reads gateway `request served` lines, OpenTelemetry `gen_ai.*` spans or a SQLite table into one schema: prompt, system prompt, response, model, feature, latency, tokens, session, feedback. Redacts PII (email, phone, Luhn-checked card numbers, API keys, IPs) before anything is stored. Dedupes, attaches separate `feedback` events to their request, and keeps a watermark so each night reads only new lines. Feedback that arrives a night late re-labels the stored case, so a late thumbs-down can pull an auto-accepted case back into review. | `ingest.py`, `redact.py` |
| **Annotate** | Detects retries (a similar prompt in the same session within 3 minutes) and flags errors, refusals, slow responses, unusual lengths, thumbs-down, edits and injection attempts. Rates difficulty (simple, moderate, hard, adversarial) and expected behavior (answer, refuse, clarify). | `signals.py` |
| **Sample** | `uniform` (random baseline), `stratified` (every feature × model × status segment) or `signal` (weighted toward thumbs-down, retries, errors and injections). | `sampling.py` |
| **Cluster** | Hashed TF-IDF embeddings and cosine DBSCAN; points outside every cluster are **novel** requests. Clusters are named from their distinctive words, and each night is clustered together with existing cases so category names stay stable. | `embed.py`, `cluster.py` |
| **Label** | A rule-based judge, optional LLM judge runs and user signals vote; the votes become a confidence score. Each case gets a 1–5 score, expected behavior, rubric, `must_contain` / `must_not_contain` assertions, difficulty, category and a reference answer. | `judge.py`, `labels.py` |
| **Route** | Confidence ≥ 0.75 is accepted automatically; anything lower goes to the review queue, least confident first. | `labels.py`, `store.py` |
| **Dedupe + coverage** | Skips candidates with cosine similarity > 0.92 to an existing case (numbers count, so *12 + 30* and *55 + 7* stay distinct). Spends the labeling budget round-robin, thinnest category first, up to 50 cases per category. | `embed.py`, `pipeline.py` |
| **Export** | Immutable `datasets/vN.jsonl` plus a manifest: sha256, counts by category, difficulty and behavior, machine vs human labels, 30-day freshness, coverage. | `export.py` |
| **Regress** | Runs a candidate against vN and scores each case on quality, assertions and behavior. Reports pass rates by category and difficulty, diffs against the previous run and exits 1 on a regression. | `regress.py` |
| **Curate** | A Streamlit dashboard (bulletin, explorer, review queue, eval runs, reviewer agreement) and a FastAPI review API with its own page. | `dashboard.py`, `api.py` |

### How a label earns trust

Independent sources vote pass or fail, each with a weight:

| Voter | Weight |
|---|---|
| Rule-based judge | 4 × its certainty: 0.95 when it can verify the answer (arithmetic, a leaked system prompt, an empty reply), 0.35 when it can only say "looks on-topic" |
| Each LLM judge run | 2 × 0.6. Run 1 is greedy; later runs sample at temperature 0.7, so agreement between runs measures how stable the verdict is |
| Thumbs up / down | 2 |
| User retried or edited the answer | 1, as a fail |

```
confidence = |Σ pass weights − Σ fail weights| / (Σ all weights + 1)
```

The `+1` prior means a single weak voter can never auto-accept, and voters that disagree cancel out: a verifiably correct answer that the user still retried goes to a person.

## Results: 14 simulated nights

`python -m eval_miner simulate` writes 500 requests a night in the [self-healing-llm-gateway](https://github.com/osho-m/self-healing-llm-gateway) log format, across 12 categories including prompt injections, ambiguous requests and one-off novel prompts. About 30% of responses are bad, and simulated users react with feedback and retries. A new category (refund questions) appears on night 7. Ground truth goes to a separate file that only the scorer reads.

| | seed 7 | seed 11 (held out) |
|---|---|---|
| Test cases / categories | **336 / 19** | 334 / 19 |
| Machine-labeled → accuracy vs truth | 254 (76%) → **100%** | 250 (75%) → 100% |
| Sent to review → machine label would have been right | 82 → 89.0% | 84 → 90.5% |
| Final label accuracy (after simulated reviewers) | 97.9% | 98.5% |
| Category purity / novel prompts isolated | 100% / 8 of 8 | 100% / 8 of 8 |
| Difficulty / expected-behavior accuracy | 97.6% / 100% | 97.6% / 100% |
| Night-7 drift category in the dataset | 50 cases (the cap) | 50 cases (the cap) |
| Agreement between two simulated reviewers | 90.9% | 89.7% |
| `degrade:0.3` vs `replay` | **−12.5 pts, 43 new failures, flagged** | −10.5 pts, 35 new failures, flagged |

**Growth** (cases per night, seed 7): 49 → 103 → 166 → 218 → 248 → 264 → 269 → 285 → 299 → 321 → 334 → 336. Growth flattens once categories reach their cap and new traffic is mostly near-duplicates of kept cases; the refund category starts filling the night it appears. The dataset holds more negative cases (208) than positive ones (128) because signal sampling looks for failures.

**Live LLM judge.** `qwen2.5:0.5b` through Ollama, 3 runs per case, on one night of 300 requests with 30 cases labeled: its votes matched ground truth 42 / 90 times (47%, a coin flip) against the rule-based judge's 27 / 30. Routing still kept the dataset clean: 14 cases were auto-accepted, all correct; the 16 where the weak judge disagreed went to review. A weak judge costs review time, not wrong labels.

### What these numbers do and don't show

- **The rule-based judge and the traffic generator come from the same design**, so 100% machine-label accuracy is an upper bound. On real traffic the rules verify fewer cases and more go to review; that is the routing doing its job. The rules were tuned on seed 7 and checked on seed 11, which is why both columns are shown.
- **Simulated reviewers** are the ground truth plus noise (95% and 90% accurate). They exercise the queue and the agreement metrics, not real human behavior.
- `eps = 0.55` for clustering came from sweeping held-out seeds; above about 0.55, DBSCAN chaining starts merging unrelated topics.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest                                        # 75 tests, ~10 s, offline
.venv\Scripts\python -m eval_miner --data-dir data/sim simulate        # 14 simulated nights, ~10 s
.venv\Scripts\python -m eval_miner --data-dir data/sim dashboard       # http://localhost:8501
```

One night over real logs:

```powershell
python -m eval_miner nightly gateway.jsonl otel:traces.json "sqlite:logs.db?table=llm_logs" --candidate replay
```

Every stage also runs on its own: `ingest`, `sample --mode stratified`, `cluster`, `label`, `export`, `regress`, `serve`, `dashboard`.

### Evaluating a model

```powershell
python -m eval_miner regress --candidate replay                                   # baseline: the logged responses
python -m eval_miner regress --candidate ollama:qwen2.5:0.5b                      # a local model
$env:EVAL_MINER_API_KEY="..."; python -m eval_miner regress --candidate "openai:http://localhost:8000/v1#balanced"
```

`openai:` works with any OpenAI-compatible endpoint, including [self-healing-llm-gateway](https://github.com/osho-m/self-healing-llm-gateway).

### Running it every night

- **Docker:** `docker compose up -d` starts the nightly loop, the review API (`:8077`) and the dashboard (`:8501`); `--profile llm` adds Ollama for the judge. CI builds the image and smoke-tests the stack.
- **Windows:** `scripts\register-nightly-task.ps1` registers a Task Scheduler job that runs `scripts\nightly.ps1` at 02:00.
- **cron:** `0 2 * * * cd /srv/eval-miner && .venv/bin/python -m eval_miner nightly /var/log/gateway/*.jsonl --candidate replay`

### The live demo

The [Hugging Face Space](https://huggingface.co/spaces/oshom/eval-miner) runs on the free Gradio SDK: `deploy/huggingface/app.py` simulates 14 nights (reviewers stop after night 7, so the queue has a backlog), then serves the Streamlit dashboard on port 7860. `scripts/sync_space.sh --push` publishes `main` to the Space.

### Configuration

| Var | Default | Effect |
|---|---|---|
| `EVAL_MINER_DATA` | `data` | Working directory (`--data-dir` overrides it) |
| `EVAL_MINER_JUDGE_MODEL` | empty | Ollama model for the LLM judge; empty means rules only |
| `EVAL_MINER_JUDGE_RUNS` | `3` | LLM judge samples per case |
| `EVAL_MINER_EMBED_MODEL` | empty | Ollama embedding model; empty means hashed TF-IDF |
| `EVAL_MINER_API_KEY` | empty | Bearer token for `openai:` candidates |
| `EVAL_MINER_REVIEW_TOKEN` | empty | When set, review-API writes need `Authorization: Bearer <token>`; open the page once as `/?token=...` and the browser keeps it |
| `EVAL_MINER_DEMO` | empty | `1` shows the public-demo note in the dashboard |
| `OLLAMA_URL` | `http://localhost:11434` | |

Any Ollama failure falls back to the offline path and is logged. A failed judge call is never cached, so the next night retries it.

## Design notes

- **Redact first.** PII is removed at ingest, so nothing downstream (dataset, review DB) holds it; tests check that no raw email reaches a dataset file. Redaction is regex-based and does not catch personal names written in free text, so treat datasets as internal.
- **No scipy or scikit-learn.** DBSCAN, k-means++, silhouette and TF-IDF are a few dozen lines of numpy each, because Windows App Control blocks those wheels on the development machine.
- **SQLite in WAL mode** holds review state, shared by the nightly job, the API and the dashboard. Every human decision is also written to a `reviews` table that feeds throughput and agreement.
- **Immutable versions.** Dataset files are created in exclusive mode, `load()` re-hashes and rejects tampered files, and an unchanged export returns the existing version.
- **Runs compare like for like.** `compare()` refuses runs on different dataset hashes, and every run records its judge.
- **The dashboard is a nightly bulletin.** Cool chart paper, navy ink, one colour per job (blue machine-labeled, purple human-reviewed, green pass, red fail) and fronts drawn only where quality changed. [DESIGN.md](DESIGN.md) records the system; [PRODUCT.md](PRODUCT.md) records who it is for.

## Using real gateway logs

Turn on payload logging in the gateway with `GATEWAY_LOG_PAYLOADS=true` (it requires `GATEWAY_LOG_JSON=true`). Each `request served` line then carries `messages` and `response`, each capped at 8,000 characters. The flag is off by default because those logs hold raw user content: eval-miner redacts on ingest, but the gateway's own log store does not, so set its retention to match.
