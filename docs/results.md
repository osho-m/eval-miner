# Results: 14 simulated nights

`python -m eval_miner simulate` writes 500 requests a night in the [self-healing-llm-gateway](https://github.com/osho-m/self-healing-llm-gateway) log format, across 12 categories including prompt injections, ambiguous requests and one-off novel prompts. About 30% of responses are bad, and simulated users react with feedback and retries. A new category (refund questions) appears on night 7. Ground truth goes to a separate file that only the scorer reads.

| | seed 7 | seed 11 (held out for the judge rules) |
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

**Growth** (cases per night, seed 7): 49 → 103 → 166 → 218 → 248 → 264 → 269 → 285 → 299 → 321 → 334 → 336 → 336 → 336 (nights 1 to 14). Growth flattens once categories reach their cap and new traffic is mostly near-duplicates of kept cases; the refund category starts filling the night it appears. The dataset holds more negative cases (208) than positive ones (128) because signal sampling looks for failures.

**Live LLM judge.** `qwen2.5:0.5b` through Ollama, 3 runs per case, on one night of 300 requests with 30 cases labeled: its votes matched ground truth 42 / 90 times (47%, a coin flip) against the rule-based judge's 27 / 30. In this run routing kept the dataset clean: 14 cases were auto-accepted, all correct, and the 16 where the weak judge disagreed went to review. That is not a guarantee: a weak judge that agrees with a wrong rule-based verdict raises the confidence and can push a wrong label past the 0.75 auto-accept threshold.

## What these numbers do and don't show

- **The rule-based judge and the traffic generator come from the same design**, so 100% machine-label accuracy is an upper bound. On real traffic the rules verify fewer cases and more go to review; that is the routing doing its job. The rules were tuned on seed 7 and checked on seed 11, which is why both columns are shown.
- **Simulated reviewers** are the ground truth plus noise (95% and 90% accurate). They exercise the queue and the agreement metrics, not real human behavior.
- `eps = 0.55` for clustering came from sweeping seeds 11 and 23, so seed 11 is not independent for the clustering results (category count, purity). It is held out only for the judge rules. Above about 0.55, DBSCAN chaining starts merging unrelated topics.
