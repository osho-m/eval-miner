"""Hugging Face Space entrypoint.

Free Spaces run the Gradio SDK on ZeroGPU hardware, which starts `python app.py`, serves whatever listens on
port 7860, and refuses to start unless at least one `@spaces.GPU` function is registered. eval-miner needs no
GPU, so it registers a no-op one, reports startup, builds the 14-night demo dataset (reviewers stop after
night 7 so the public queue has a backlog), then runs the Streamlit dashboard on port 7860.

The data lives in /tmp, so every restart rebuilds it: reviews made on the public demo reset with the Space.
"""

import os
import subprocess
import sys
from pathlib import Path

try:  # present on ZeroGPU Spaces; absent when this file is run anywhere else
    import spaces
except ImportError:  # pragma: no cover
    spaces = None

if spaces is not None:

    @spaces.GPU
    def _gpu_noop():
        """Registered only to satisfy ZeroGPU's startup check; never called."""
        return None

    try:
        spaces.zero.startup()
    except Exception as e:  # not on ZeroGPU hardware: nothing to report
        print(f"ZeroGPU startup report skipped: {e}", flush=True)

DATA = Path(os.environ.get("EVAL_MINER_DATA", "/tmp/eval-miner-demo"))  # noqa: S108 (ephemeral by design)
ROOT = Path(__file__).resolve().parent
env = {
    "EVAL_MINER_GATEWAY_SPACE": "oshom/self-healing-llm-gateway",
    "EVAL_MINER_TIMEOUT_S": "90",
    **os.environ,
    "EVAL_MINER_DEMO": "1",
    "PYTHONPATH": str(ROOT),
}

if not (DATA / "review.db").exists():
    subprocess.run(
        [sys.executable, "-m", "eval_miner", "--data-dir", str(DATA), "simulate", "--reviewers-stop-day", "7"],
        cwd=ROOT,
        env=env,
        check=True,
    )

# cwd = ROOT so .streamlit/config.toml (theme, toolbar) is picked up.
sys.exit(
    subprocess.call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "eval_miner" / "dashboard.py"),
            "--server.port",
            "7860",
            "--server.address",
            "0.0.0.0",  # noqa: S104 (container port)
            "--server.headless",
            "true",
            "--",
            "--data-dir",
            str(DATA),
        ],
        cwd=ROOT,
        env=env,
    )
)
