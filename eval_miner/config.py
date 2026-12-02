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
    gateway_space: str = ""  # e.g. oshom/self-healing-llm-gateway: live answers + gateway LLM judge
    hf_token: str = ""  # the Space's free GPU time counts against this account


def load():
    return Settings(
        data_dir=Path(os.environ.get("EVAL_MINER_DATA", "data")),
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
        judge_model=os.environ.get("EVAL_MINER_JUDGE_MODEL", ""),
        embed_model=os.environ.get("EVAL_MINER_EMBED_MODEL", ""),
        timeout_s=float(os.environ.get("EVAL_MINER_TIMEOUT_S", "60")),
        judge_runs=int(os.environ.get("EVAL_MINER_JUDGE_RUNS", "3")),
        gateway_space=os.environ.get("EVAL_MINER_GATEWAY_SPACE", ""),
        hf_token=os.environ.get("HF_TOKEN", ""),
    )
