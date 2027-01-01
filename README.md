# eval-miner

[![Live demo](https://img.shields.io/badge/live%20demo-Hugging%20Face%20Space-16233b)](https://huggingface.co/spaces/oshom/eval-miner)
[![CI](https://github.com/osho-m/eval-miner/actions/workflows/ci.yml/badge.svg)](https://github.com/osho-m/eval-miner/actions/workflows/ci.yml)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-16233b)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Turns production LLM logs into a labeled, versioned eval dataset, every night, without hand curation.

**[Try the live demo](https://huggingface.co/spaces/oshom/eval-miner)**: 14 simulated nights of traffic, a review queue you can work, and the regression it caught. Its **Live check** tab sends your prompt through the [self-healing LLM gateway](https://github.com/osho-m/self-healing-llm-gateway) to a real open-source model, then has the rule-based judge and a second real model grade the answer.

![The dashboard after 14 simulated nights: the bulletin row, dataset growth by label source, the run where quality fell, cases per category and coverage by difficulty](docs/images/dashboard-overview.png)

![Demo: A low-confidence case waits (queue 19); Reviewer types a name, then presses Approve; Result: queue drops to 18; Eval run: a real drop is caught. Sources: Real output; Screen capture of a local run.](demo-workflow.gif)

## The problem

Eval sets go stale. Teams hand-curate a golden set once, production traffic moves on, and the failures users actually hit never become tests. eval-miner closes that loop: the logs you already have become the tests you need.

## How it works

Each night it reads new gateway logs and keeps the interactions worth testing: failures, retries, thumbs-downs, prompt injections and requests it has never seen.

1. **Ingest.** Reads gateway JSON logs, OpenTelemetry traces or a SQLite table into one schema, and redacts PII before anything is stored.
2. **Sample and cluster.** Picks a sample weighted toward failures, groups similar prompts into named categories, and flags novel ones.
3. **Label.** A rule-based judge, optional LLM judge runs and user feedback each vote. The agreement becomes a confidence score, and each case gets a rubric, assertions and an expected behavior.
4. **Route.** Confident labels go straight into the dataset; uncertain ones wait in a review queue, least confident first.
5. **Export and regress.** Writes an immutable, hashed dataset version, scores any model against it, and exits with code 1 when the pass rate drops more than 5 points overall or 20 points in any category (both configurable).

```
logs ─► ingest ─► sample ─► cluster ─► label ─► route ─┬─► dataset vN ─► regress (exit 1 on a drop)
        redact    3 modes   novelty    votes            └─► review queue
```

## Results

On 14 simulated nights (7,000 requests, seed 7):

| What | Result |
| --- | --- |
| Test cases built | 336 across 19 categories |
| Labeled by the machine | 76%, all correct against hidden ground truth |
| Sent to human review | 24% |
| Degraded model caught | Pass rate down 12.5 points, 43 cases flipped from pass to fail, exit code 1 |
| Second seed (11) | 334 cases, 100% machine-label accuracy, regression also flagged |
| Tests | 75 on Python 3.11 to 3.13, run on every change |

The rule-based judge and the traffic generator share one design, so 100% machine-label accuracy is an upper bound; on real traffic more cases go to review. [How the numbers were measured](docs/results.md).

## See it in the demo

| Review queue: uncertain cases with their votes, rubric and assertions | Eval runs: the degraded model and the cases it broke |
| --- | --- |
| ![Review queue showing a low-confidence case where user feedback outvoted the judge](docs/images/review-queue.png) | ![Eval runs comparing the replay baseline with a degraded model, 40 cases flipped to fail](docs/images/eval-runs.png) |

The demo regenerates its data when the Space starts, so its counts differ slightly from the seed-7 run above.

## Tech stack

Python, numpy (own DBSCAN, k-means++ and TF-IDF), SQLite in WAL mode, FastAPI, Streamlit, Altair, Ollama (optional), Docker Compose, GitHub Actions, Hugging Face Spaces.

It runs offline on a laptop: no API keys and no GPU.

## Learn more

- [Getting started](docs/getting-started.md): run it, evaluate a model, schedule it nightly, configuration, real gateway logs
- [How it works](docs/how-it-works.md): every stage, how a label earns trust, design notes
- [Results](docs/results.md): full tables, dataset growth, the live LLM judge, and what the numbers do and don't show
- Works with [self-healing-llm-gateway](https://github.com/osho-m/self-healing-llm-gateway) logs and endpoints

## License

[MIT](LICENSE)

