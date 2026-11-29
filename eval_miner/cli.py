"""eval-miner CLI: synth -> ingest -> cluster -> label -> (review) -> export -> regress."""
import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from . import config, pipeline, synth
from .regress import DEFAULT_CLUSTER_MAX_DROP, DEFAULT_MAX_DROP


def _print(obj):
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def build_parser():
    ap = argparse.ArgumentParser(prog="eval-miner", description=__doc__)
    ap.add_argument("--data-dir", help="working dir for all stages (env EVAL_MINER_DATA, default ./data)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write synthetic gateway logs")
    s.add_argument("--out", default="logs/synthetic.jsonl")
    s.add_argument("-n", type=int, default=300)
    s.add_argument("--seed", type=int, default=7)

    s = sub.add_parser("ingest", help="parse + redact JSONL logs")
    s.add_argument("logs", nargs="+")

    s = sub.add_parser("cluster", help="embed, cluster, pick samples")
    s.add_argument("--k-max", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)

    sub.add_parser("label", help="LLM-as-judge auto labels into review queue")
    sub.add_parser("approve-all", help="approve every pending item (demo/bootstrap only)")

    s = sub.add_parser("serve", help="review queue API + page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8077)

    sub.add_parser("export", help="write next dataset version from accepted items")

    s = sub.add_parser("regress", help="score a candidate on a dataset; exit 1 on regression")
    s.add_argument("--candidate", default="replay", help="replay | degrade:<rate> | ollama:<model>")
    s.add_argument("--dataset", help="version like v2 (default latest)")
    s.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP)
    s.add_argument("--cluster-max-drop", type=float, default=DEFAULT_CLUSTER_MAX_DROP)

    s = sub.add_parser("demo", help="run the whole chain on synthetic logs")
    s.add_argument("-n", type=int, default=300)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = config.load()
    if args.data_dir:
        settings = replace(settings, data_dir=Path(args.data_dir))
    p = pipeline.Paths(settings.data_dir)

    if args.cmd == "synth":
        _print({"written": synth.write(args.out, args.n, args.seed), "path": args.out})
    elif args.cmd == "ingest":
        _print(pipeline.run_ingest(p, args.logs))
    elif args.cmd == "cluster":
        _print(pipeline.run_cluster(p, settings, args.k_max, args.seed))
    elif args.cmd == "label":
        _print(pipeline.run_label(p, settings))
    elif args.cmd == "approve-all":
        _print(pipeline.approve_all(p))
    elif args.cmd == "serve":
        import uvicorn

        from .api import create_app
        from .store import Store
        p.root.mkdir(parents=True, exist_ok=True)
        uvicorn.run(create_app(Store(p.db)), host=args.host, port=args.port)
    elif args.cmd == "export":
        _print(pipeline.run_export(p))
    elif args.cmd == "regress":
        return _regress(p, settings, args.candidate, args.dataset, args.max_drop, args.cluster_max_drop)
    elif args.cmd == "demo":
        return _demo(p, settings, args.n)
    return 0


def _regress(p, settings, candidate, version, max_drop, cluster_max_drop):
    cur, cmp = pipeline.run_regress(p, settings, candidate, version, max_drop, cluster_max_drop)
    _print({"run": {k: cur[k] for k in ("run_id", "dataset", "candidate", "judge", "summary")}, "compare": cmp})
    if cmp and cmp["regression"]:
        print("REGRESSION: " + "; ".join(cmp["reasons"]), file=sys.stderr)
        return 1
    return 0


def _demo(p, settings, n):
    log_path = p.root / "logs" / "synthetic.jsonl"
    steps = [
        ("synth", lambda: {"written": synth.write(log_path, n)}),
        ("ingest", lambda: pipeline.run_ingest(p, [log_path])),
        ("cluster", lambda: pipeline.run_cluster(p, settings)),
        ("label", lambda: pipeline.run_label(p, settings)),
        ("approve-all", lambda: pipeline.approve_all(p, reviewer="demo")),
        ("export", lambda: pipeline.run_export(p)),
    ]
    for name, fn in steps:
        print(f"== {name}", file=sys.stderr)
        _print(fn())
    print("== regress baseline (replay)", file=sys.stderr)
    _regress(p, settings, "replay", None, DEFAULT_MAX_DROP, DEFAULT_CLUSTER_MAX_DROP)
    print("== regress candidate (degrade:0.3)", file=sys.stderr)
    caught = _regress(p, settings, "degrade:0.3", None, DEFAULT_MAX_DROP, DEFAULT_CLUSTER_MAX_DROP) == 1
    print("demo ok: degraded candidate flagged" if caught else "demo FAILED: regression not flagged", file=sys.stderr)
    return 0 if caught else 1


if __name__ == "__main__":
    sys.exit(main())
