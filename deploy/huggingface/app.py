"""Hugging Face Space entrypoint.

Free Spaces run the Gradio SDK, which starts `python app.py` and serves whatever listens on port 7860.
This builds the 14-day demo dataset (synthetic traffic, reviewers stopping after day 7 so the public queue
has a backlog), then replaces itself with the Streamlit dashboard on that port. The data lives in /tmp,
so every restart rebuilds it: reviews made on the public demo reset with the Space.
"""
import os
import subprocess
import sys
from pathlib import Path

DATA = Path(os.environ.get("EVAL_MINER_DATA", "/tmp/eval-miner-demo"))
ROOT = Path(__file__).resolve().parent

os.environ["EVAL_MINER_DEMO"] = "1"
os.environ["PYTHONPATH"] = str(ROOT)

if not (DATA / "review.db").exists():
    subprocess.run([sys.executable, "-m", "eval_miner", "--data-dir", str(DATA), "simulate", "--reviewers-stop-day", "7"],
                   cwd=ROOT, check=True)

os.chdir(ROOT)  # .streamlit/config.toml (theme, toolbar) is read from the working directory
os.execvp(sys.executable, [sys.executable, "-m", "streamlit", "run", str(ROOT / "eval_miner" / "dashboard.py"),
                           "--server.port", "7860", "--server.address", "0.0.0.0", "--server.headless", "true",
                           "--", "--data-dir", str(DATA)])
