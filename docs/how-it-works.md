# How eval-miner works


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

## How a label earns trust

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

The `+1` prior means a single weak voter can never auto-accept, and voters that disagree cancel out: at the default of 3 LLM judge runs, a verifiably correct answer that the user still retried goes to a person. With 6 or more runs, agreeing judges can outweigh the retry and auto-accept it.


## Design notes

- **Redact first.** PII is removed at ingest, so nothing downstream (dataset, review DB) holds it; tests check that no raw email reaches a dataset file. Redaction is regex-based and does not catch personal names written in free text, so treat datasets as internal.
- **No scipy or scikit-learn.** DBSCAN, k-means++, silhouette and TF-IDF are a few dozen lines of numpy each, because Windows App Control blocks those wheels on the development machine.
- **SQLite in WAL mode** holds review state, shared by the nightly job, the API and the dashboard. Every human decision is also written to a `reviews` table that feeds throughput and agreement.
- **Immutable versions.** Dataset files are created in exclusive mode, `load()` re-hashes and rejects tampered files, and an unchanged export returns the existing version.
- **Runs compare like for like.** `compare()` refuses runs on different dataset hashes, and every run records its judge.
- **The dashboard is a nightly bulletin.** Cool chart paper, navy ink, one colour per job (blue machine-labeled, purple human-reviewed, green pass, red fail) and fronts drawn only where quality changed. [DESIGN.md](../DESIGN.md) records the system; [PRODUCT.md](../PRODUCT.md) records who it is for.
