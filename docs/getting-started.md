# Getting started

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

## Evaluating a model

```powershell
python -m eval_miner regress --candidate replay                                   # baseline: the logged responses
python -m eval_miner regress --candidate ollama:qwen2.5:0.5b                      # a local model
$env:EVAL_MINER_API_KEY="..."; python -m eval_miner regress --candidate "openai:http://localhost:8000/v1#balanced"
```

`openai:` works with any OpenAI-compatible endpoint, including [self-healing-llm-gateway](https://github.com/osho-m/self-healing-llm-gateway).

## Running it every night

- **Docker:** `docker compose up -d` starts the nightly loop, the review API (`:8077`) and the dashboard (`:8501`); `--profile llm` adds Ollama for the judge. CI builds the image and smoke-tests the stack.
- **Windows:** `scripts\register-nightly-task.ps1` registers a Task Scheduler job that runs `scripts\nightly.ps1` at 02:00.
- **cron:** `0 2 * * * cd /srv/eval-miner && .venv/bin/python -m eval_miner nightly /var/log/gateway/*.jsonl --candidate replay`

## The live demo

The [Hugging Face Space](https://huggingface.co/spaces/oshom/eval-miner) runs on the free Gradio SDK: `deploy/huggingface/app.py` simulates 14 nights (reviewers stop after night 7, so the queue has a backlog), then serves the Streamlit dashboard on port 7860. `scripts/sync_space.sh --push` publishes `main` to the Space.

## Configuration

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


## Using real gateway logs

Turn on payload logging in the gateway with `GATEWAY_LOG_PAYLOADS=true` (it requires `GATEWAY_LOG_JSON=true`). Each `request served` line then carries `messages` and `response`, each capped at 8,000 characters. The flag is off by default because those logs hold raw user content: eval-miner redacts on ingest, but the gateway's own log store does not, so set its retention to match.
