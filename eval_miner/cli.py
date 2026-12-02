"""eval-miner: production LLM logs -> labeled, versioned, self-growing eval dataset + regression tracking."""

import argparse
import json
import logging
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from . import config, pipeline, simulate, synth
from .cluster import DEFAULT_EPS
from .labels import AUTO_THRESHOLD
from .regress import DEFAULT_GROUP_MAX_DROP, DEFAULT_MAX_DROP
from .sampling import MODES


def _print(obj):
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def build_parser():
    ap = argparse.ArgumentParser(prog="eval-miner", description=__doc__)
    ap.add_argument("--data-dir", help="working dir for all stages (env EVAL_MINER_DATA, default ./data)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write one day of synthetic gateway logs (+ hidden truth)")
    s.add_argument("--out", default="logs/synthetic.jsonl")
    s.add_argument("--truth", help="also write ground truth here")
    s.add_argument("-n", type=int, default=500)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--day", type=int, default=0)

    s = sub.add_parser("ingest", help="parse, redact, annotate logs newer than the watermark")
    s.add_argument("sources", nargs="+", help="JSONL file, otel:<file>, or sqlite:<path>?table=<name>")
    s.add_argument("--all", action="store_true", help="ignore the watermark")

    s = sub.add_parser("sample", help="pick records to consider")
    s.add_argument("--mode", choices=MODES, default="signal")
    s.add_argument("-n", type=int, default=200)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("cluster", help="embed + density-cluster the sample, name clusters")
    s.add_argument("--eps", type=float, default=DEFAULT_EPS)

    s = sub.add_parser("label", help="auto-label, dedupe, route by confidence")
    s.add_argument("--budget", type=int, default=100)
    s.add_argument("--threshold", type=float, default=AUTO_THRESHOLD)

    sub.add_parser("approve-all", help="approve every pending item (bootstrap only)")

    s = sub.add_parser("serve", help="review API + page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8077)

    s = sub.add_parser("dashboard", help="Streamlit dataset explorer, review queue and growth dashboard")
    s.add_argument("--port", type=int, default=8501)

    sub.add_parser("export", help="write next dataset version from accepted items")

    s = sub.add_parser("regress", help="run a candidate on a dataset; exit 1 on regression")
    s.add_argument("--candidate", default="replay", help="replay | degrade:<rate> | ollama:<model> | openai:<base_url>#<model>")
    s.add_argument("--dataset", help="version like v2 (default latest)")
    s.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP)
    s.add_argument("--group-max-drop", type=float, default=DEFAULT_GROUP_MAX_DROP)

    s = sub.add_parser("nightly", help="ingest -> sample -> cluster -> label -> export (-> regress)")
    s.add_argument("sources", nargs="+")
    s.add_argument("--mode", choices=MODES, default="signal")
    s.add_argument("--sample-size", type=int, default=200)
    s.add_argument("--budget", type=int, default=100)
    s.add_argument("--candidate", help="also run this candidate and exit 1 on regression")

    s = sub.add_parser("simulate", help="two weeks of synthetic traffic through the nightly job, scored vs truth")
    s.add_argument("--days", type=int, default=14)
    s.add_argument("--per-day", type=int, default=500)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--review-capacity", type=int, default=25, help="items simulated reviewers clear per day")
    s.add_argument("--reviewers-stop-day", type=int, help="reviewers stop from this day on, leaving a backlog")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = config.load()
    if args.data_dir:
        settings = replace(settings, data_dir=Path(args.data_dir))
    p = pipeline.Paths(settings.data_dir)
    p.root.mkdir(parents=True, exist_ok=True)

    if args.cmd == "synth":
        _print({"written": synth.write(args.out, args.n, args.seed, args.day, args.truth), "path": args.out})
    elif args.cmd == "ingest":
        _print(pipeline.run_ingest(p, args.sources, incremental=not args.all, settings=settings))
    elif args.cmd == "sample":
        _print(pipeline.run_sample(p, args.mode, args.n, args.seed))
    elif args.cmd == "cluster":
        _print(pipeline.run_cluster(p, settings, args.eps))
    elif args.cmd == "label":
        _print(pipeline.run_label(p, settings, args.budget, args.threshold))
    elif args.cmd == "approve-all":
        _print(pipeline.approve_all(p))
    elif args.cmd == "serve":
        import uvicorn

        from .api import create_app
        from .store import Store

        uvicorn.run(create_app(Store(p.db)), host=args.host, port=args.port)
    elif args.cmd == "dashboard":
        app = Path(__file__).with_name("dashboard.py")
        root = str(Path(__file__).resolve().parent.parent)  # so `import eval_miner` works from any cwd
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))}
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app),
                "--server.port",
                str(args.port),
                "--server.headless",
                "true",
                "--",
                "--data-dir",
                str(p.root),
            ],
            env=env,
        )
    elif args.cmd == "export":
        _print(pipeline.run_export(p))
    elif args.cmd == "regress":
        cur, cmp = pipeline.run_regress(p, settings, args.candidate, args.dataset, args.max_drop, args.group_max_drop)
        return _report(
            cur["summary"], cmp, {"run_id": cur["run_id"], "dataset": cur["dataset"], "candidate": cur["candidate"], "judge": cur["judge"]}
        )
    elif args.cmd == "nightly":
        out = pipeline.nightly(p, settings, args.sources, args.mode, args.sample_size, args.budget, candidate=args.candidate)
        reg = out.pop("regress", None)
        _print(out)
        if reg:
            return _report(reg["summary"], reg["compare"], {"candidate": args.candidate})
    elif args.cmd == "simulate":
        rep = simulate.simulate(
            p,
            settings,
            args.days,
            args.per_day,
            args.seed,
            capacity=args.review_capacity,
            reviewers_stop_day=args.reviewers_stop_day,
            log=lambda m: print(m, file=sys.stderr),
        )
        _print({k: rep[k] for k in ("final_dataset", "quality", "regression_demo")})
    return 0


def _report(summary, cmp, meta):
    _print({**meta, "summary": summary, "compare": cmp})
    if cmp and cmp["regression"]:
        print("REGRESSION: " + "; ".join(cmp["reasons"]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
