"""Structured step logs: one JSON line per graph node execution, plus cost estimates."""

import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import settings

ROOT = Path(__file__).resolve().parent.parent


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * settings.price_in_per_m + output_tokens * settings.price_out_per_m) / 1e6


def log_step(record: dict) -> dict:
    """Stamp, truncate args, append to logs/<date>.jsonl and return the record."""
    now = datetime.now(timezone.utc)
    record = {"ts": now.isoformat(timespec="milliseconds"), **record}
    if record.get("args") is not None:
        record["args"] = str(record["args"])[:500]
    logs = ROOT / settings.logs_dir  # an absolute logs_dir replaces ROOT
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / f"{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return record
