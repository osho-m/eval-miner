# eval-miner

Turns LLM gateway logs into a versioned, human-reviewed eval dataset and tracks regressions against it.

It runs offline. The defaults are pure numpy plus a heuristic judge, so it needs no API keys, GPU, scipy or scikit-learn. Ollama is optional and is used for embeddings and the LLM judge when configured.

## Pipeline

```
gateway JSONL logs
   │  ingest    parse "request served" lines, redact PII (email, phone, Luhn-checked cards, API keys, IPs), dedupe
   ▼
records.jsonl
   │  cluster   embed prompts (hashed TF-IDF or Ollama) → numpy k-means++ → k by silhouette
   │            pick per cluster: representative (nearest centroid) + outlier (farthest)
   │            plus global edges: errors, refusals, latency > 2×p95
   ▼
selected.jsonl
   │  label     LLM-as-judge: score 1–5, pass ≥ 3, reason. Ollama JSON mode (temp 0, seed 0),
   │            heuristic fallback, cached by sha256(judge|prompt|response)
   ▼
review.db (SQLite, WAL)  ◄── review API + page: approve / edit / reject
   │  export    accepted items → datasets/vN.jsonl + vN.manifest.json (sha256, counts, coverage)
   ▼
datasets/vN
   │  regress   run candidate on vN → judge → runs/vN/<run_id>.json → diff against previous run
   ▼
exit 1 if pass rate drops > 5 pts or any cluster (n ≥ 3) drops > 20 pts
```

| Module | Role |
|---|---|
| `ingest.py`, `redact.py` | Normalise log lines and redact before anything touches disk |
| `embed.py`, `cluster.py`, `sample.py` | Embeddings, k-means, sample selection |
| `judge.py` | Rubric, Ollama judge, heuristic fallback, cache |
| `store.py`, `api.py`, `review.html` | Review queue (SQLite + FastAPI + one static page) |
| `export.py` | Immutable dataset versions with hash verification on load |
| `regress.py` | Candidate runners, scoring, run diff |
| `pipeline.py`, `cli.py` | Restartable stages, one data dir |

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m eval_miner demo            # whole chain on 300 synthetic requests
.venv\Scripts\python -m pytest                     # 40 tests, ~4 s, offline
```

Stage by stage:

```powershell
python -m eval_miner synth --out logs/synthetic.jsonl -n 300
python -m eval_miner ingest logs/synthetic.jsonl
python -m eval_miner cluster
python -m eval_miner label
python -m eval_miner serve                          # http://127.0.0.1:8077 to review
python -m eval_miner export
python -m eval_miner regress --candidate replay     # first run = baseline
python -m eval_miner regress --candidate ollama:qwen2.5:0.5b
```

`regress` exits 1 on a regression, so it can gate CI.

### Configuration (env)

| Var | Default | Effect |
|---|---|---|
| `EVAL_MINER_DATA` | `data` | Working dir (`--data-dir` overrides) |
| `EVAL_MINER_JUDGE_MODEL` | empty | Ollama model for the judge; empty = heuristic |
| `EVAL_MINER_EMBED_MODEL` | empty | Ollama embedding model; empty = hashed TF-IDF |
| `OLLAMA_URL` | `http://localhost:11434` | |
| `EVAL_MINER_TIMEOUT_S` | `60` | Ollama request timeout |

Any Ollama failure falls back to the offline path and is logged. Judge fallbacks are not cached, so the next run retries the LLM.

### Candidates for `regress`

- `replay`: the logged reference response. Use it as the baseline.
- `ollama:<model>`: regenerate each prompt locally (temp 0, seed 0).
- `degrade:<rate>`: deterministic synthetic degradation (wrong final number or a refusal). Use it to test the alarm.

## API

| Method | Path | |
|---|---|---|
| GET | `/` | Review page |
| GET | `/healthz` | Liveness |
| GET | `/api/stats` | Counts by status |
| GET | `/api/items?status=pending&limit=50&offset=0` | Queue |
| GET | `/api/items/{id}` | One item |
| POST | `/api/items/{id}/review` | `{"action": "approve" \| "edit" \| "reject", "label": {"score": 1-5, "reason": "..."}, "note": "...", "reviewer": "..."}` |

Re-running `label` refreshes auto labels on pending items only. It never overwrites a human decision.

## Results (synthetic demo, 300 requests, seed 7)

| Stage | Result |
|---|---|
| Ingest | 313 lines → 300 records, 13 noise lines skipped, 0 dupes |
| PII redacted | 110 email, 58 phone, 54 card, 54 key, 54 IP. No raw `@example.com` left on disk (tested) |
| Cluster | hashed TF-IDF, k = 9 (silhouette 0.70), 9/9 clusters covered |
| Selected for review | 58: 9 representative, 9 outlier, 16 refusal, 14 error, 10 latency |
| Heuristic labels | 25 pass / 33 fail (the edge sampling deliberately over-weights failures) |
| Baseline `replay` | pass rate 43.1 %, mean score 2.67 |
| `degrade:0.3` | pass rate 29.3 %, **flagged**: −13.8 pts overall, 4 clusters dropped > 20 pts, exit 1 |
| Scale | 5 000 requests end to end in ~15 s on a laptop CPU |

Judge check on 29 items: `qwen2.5:0.5b` (Ollama) agreed with the heuristic on pass/fail **79 %** of the time, at about 2.5 s per item. The small model gave stub code (`return x`) a 5/5, which the heuristic catches. This is why every label goes through the human queue before export.

## Design notes

- **Redact first.** PII is stripped during ingest, so no later file, DB row or dataset ever holds it. Cards must pass a Luhn check, so ordinary long IDs survive. Ambiguous 13-digit runs get redacted as phones, which errs toward leaking less.
- **No scipy.** k-means++ and silhouette are about 60 lines of numpy. Silhouette keeps rising on templated traffic, so the tool takes the smallest k within 5 % of the best score instead of the largest k.
- **SQLite for review state.** The API and CLI write concurrently and need atomic status changes. JSONL would need hand-rolled locking.
- **Immutable versions.** Files are created in exclusive (`x`) mode, `load()` re-hashes and refuses tampered files, and an export with identical content returns the existing version instead of bumping N.
- **Comparable runs.** `compare()` refuses runs made on different dataset hashes. Each run also records the judge id, so a judge change is visible in the run.

## Using real gateway logs

`self-healing-llm-gateway` can log the payload when you set `GATEWAY_LOG_PAYLOADS=true`. Each `request served` line then carries the caller's `messages` and the `response`, with each field capped at 8 000 chars. The flag is off by default because those logs hold raw user content. eval-miner redacts on ingest, but the gateway's own log store does not, so set retention there to match.

```powershell
$env:GATEWAY_LOG_PAYLOADS="true"; uvicorn app.main:app > gateway.log
python -m eval_miner ingest gateway.log
```

Checked locally: 30 requests through the gateway app → 30 records, 31 non-request lines skipped, k = 5 for the 5 prompt types, emails redacted.
