"""Runtime settings from env. One place, no magic."""
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    ollama_url: str
    judge_model: str  # empty -> heuristic judge only
    embed_model: str  # empty -> hashed n-gram embeddings
    timeout_s: float
    judge_runs: int = 3  # LLM judge samples per item; agreement feeds confidence


def load():
    return Settings(
        data_dir=Path(os.environ.get("EVAL_MINER_DATA", "data")),
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
        judge_model=os.environ.get("EVAL_MINER_JUDGE_MODEL", ""),
        embed_model=os.environ.get("EVAL_MINER_EMBED_MODEL", ""),
        timeout_s=float(os.environ.get("EVAL_MINER_TIMEOUT_S", "60")),
        judge_runs=int(os.environ.get("EVAL_MINER_JUDGE_RUNS", "3")),
    )
