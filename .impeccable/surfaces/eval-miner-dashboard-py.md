---
version: 1
slug: "eval-miner-dashboard-py"
primary_target: "eval_miner/dashboard.py"
related_targets: []
---

Scope: eval-miner Streamlit dashboard (eval_miner/dashboard.py). Visitor mode: Operate.

Audience and job: hiring managers skim the story in one screen (what it does, the dataset grew, it caught a regression); ML engineers work the tabs (explore cases, review the queue, compare runs, check reviewer agreement). Public demo on Hugging Face Spaces: synthetic data, writes allowed, resets on restart.

Constraints: Streamlit + Altair only; standard tabs, buttons, inputs, tables; same code in docker-compose and the Space. Every number comes from the store, manifests, runs and history files.

Decision: no answer came from the decision page (the user went away and said yes to every prompt), so the roll's assigned direction was built: The Daily Weather Report.

## Direction contract

THESIS: Each nightly run is a weather bulletin for the dataset: tonight's observations, the conditions they produced, and a front drawn wherever quality changed. It refuses the grey-card KPI dashboard with one blue accent.

OWN-WORLD: Cool chart-paper ground (#f1f3ef), isobar-navy ink (#16233b) for text, rules and the growth trace. Hairline one-pixel rules, no shadows, square corners. Colour is reserved per job: blue #1f5fbf = auto-labeled, purple #7a3e9d = human review, green #2e7d4f = pass, red #c8362f = fail/regression. Type is one workhorse sans (Source Sans 3, Streamlit's own) with tabular figures; rank comes from weight and case, two data sizes.

STORY: The visitor reads tonight's bulletin, sees the dataset grow night by night with auto and human labels apart, sees where coverage is thin, finds the regression run marked by a cold front, then opens the queue and approves or edits a label.

FIRST VIEWPORT: Masthead line: "eval-miner · Daily dataset bulletin", the night and dataset version, a demo note when public. Below it a ruled synoptic table (version, cases, new tonight, categories, auto, human, queue, fresh 30d). Then the tabs, Overview first: the growth chart with nightly observation ticks. Primary action: the Review queue tab, with its count in the label.

FORM: Operate shell with standard Streamlit tabs; candidate 7 of 7 on the grounded list. seed:b7e79719f93d1923. Signature move: on the Eval runs chart, a run that regressed is marked by a cold-front line of blue triangles at the drop; an improvement gets red semicircles (warm front).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
