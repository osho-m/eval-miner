# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Two audiences, served equally by the public Hugging Face Space demo:

- **Hiring managers and AI-team leads** skim the project as a portfolio piece, often in one or two minutes. They need the headline result, how the pipeline works, and proof that it catches a regression, without reading code.
- **ML engineers** evaluate the tool itself. They want to browse the dataset, inspect labels and confidence votes, work the review queue, and compare eval runs.

In production the operators are the team that owns an LLM gateway: they run the nightly job and review the low-confidence queue.

## Product Purpose

eval-miner turns production LLM logs into a growing, versioned eval dataset without hand curation. Every night it mines failures, retries, thumbs-downs, prompt injections and novel requests, turns them into labeled test cases, auto-accepts confident labels, routes the rest to human review, and checks any model or prompt for regressions against the dataset. Success means the dataset keeps growing and staying correct while reviewers only see the cases a machine cannot verify.

## Positioning

The dataset supplies itself. Confidence routing combines independent votes (rule-based judge, LLM judge runs, user feedback and retries) so a weak judge can only send more work to humans, never put wrong labels in the dataset. It runs fully offline in pure numpy, with no API keys and no GPU.

## Operating Context

- Reads JSON logs from the companion self-healing-llm-gateway (`GATEWAY_LOG_PAYLOADS=true`), OpenTelemetry `gen_ai.*` traces, or a SQLite table.
- Runs nightly from cron, Windows Task Scheduler, or the docker-compose loop.
- The public demo is a Streamlit dashboard on a free CPU Hugging Face Space, seeded with a 14-day simulation of 7,000 requests.

## Capabilities and Constraints

- Dashboard tabs: Overview (growth, coverage), Explorer, Review queue, Eval runs, Reviewers.
- Must stay Streamlit + Altair (same code runs in docker-compose and on the Space).
- Public demo writes are allowed: anyone can approve, edit or reject labels. Demo data lives in the container and is rebuilt from the simulation on every restart.
- No authentication on the public demo. Data is synthetic and PII-redacted.

## Evidence on Hand

Real, reproducible numbers from `python -m eval_miner simulate` (seed 7, README): 336 test cases across 19 categories; 249 auto-labeled at 100% accuracy against hidden ground truth; 87 human-reviewed; a degraded candidate flagged at −11.9 pass-rate points with 41 new failures. Live Ollama judge results (qwen2.5:0.5b) in the README. No users, customers, testimonials or production deployments exist: never imply them.

## Product Principles

1. Show the evidence, not adjectives: every claim on screen comes from the data in the store.
2. Machine where it can verify, human where it cannot: the UI makes the routing decision visible.
3. Honest about limits: the demo is synthetic and says so.
4. Skimmable first, deep on demand: the story fits one screen; the tools are one click away.

## Accessibility & Inclusion

No product-specific requirement established; meet WCAG 2.1 AA contrast and never encode meaning in color alone.
