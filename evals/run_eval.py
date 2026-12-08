"""Small deterministic eval: run each case on a fresh thread, score facts/citations/tools/cost.

Run: python -m evals.run_eval [path/to/questions.jsonl]
"""

import asyncio
import json
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

from src.agent import RunResult, close_agent, run
from src.config import settings

HERE = Path(__file__).resolve().parent
CITATION = re.compile(r"\[[^\]]+ p\.\d+\]|https?://")


def _norm(s: str) -> str:
    return s.lower().replace(",", "").replace("$", "")


def score_case(case: dict, result: RunResult) -> dict:
    facts = case.get("expected_facts") or []
    found = sum(_norm(f) in _norm(result.answer) for f in facts)
    return {
        "id": case["id"],
        "facts_pct": round(100 * found / len(facts)) if facts else 100,
        "cited": bool(CITATION.search(result.answer)),
        "tools_ok": all(t in result.tools_used for t in case.get("expected_tools") or []),
        "steps": result.steps,
        "tokens": result.tokens,
        "cost_usd": round(result.cost_usd, 5),
        "latency_ms": result.latency_ms,
        "stop_reason": result.stop_reason,
    }


async def run_suite(cases: list[dict]) -> list[dict]:
    rows = []
    try:
        for case in cases:
            default = settings.max_tool_calls
            settings.max_tool_calls = case.get("max_tool_calls", default)
            try:
                result = await run(case["question"], thread_id=f"eval-{uuid.uuid4().hex}")
            finally:
                settings.max_tool_calls = default
            row = score_case(case, result)
            row["cite_ok"] = row["cited"] or not case.get("must_cite")
            rows.append(row)
            print(f"{row['id']:<14} facts {row['facts_pct']:>3}%  cited {row['cite_ok']!s:<5}  "
                  f"tools {row['tools_ok']!s:<5}  steps {row['steps']}  tok {row['tokens']:>6}  "
                  f"${row['cost_usd']:.4f}  {row['latency_ms']:>6} ms  {row['stop_reason'] or ''}",
                  flush=True)
    finally:
        await close_agent()
    return rows


def main(path: Path) -> None:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = asyncio.run(run_suite(cases))
    n = len(rows)
    print(f"\nTOTAL {n} cases: facts {sum(r['facts_pct'] for r in rows) / n:.0f}%  "
          f"cited {sum(r['cite_ok'] for r in rows)}/{n}  "
          f"tools {sum(r['tools_ok'] for r in rows)}/{n}  "
          f"tokens {sum(r['tokens'] for r in rows)}  ${sum(r['cost_usd'] for r in rows):.4f}  "
          f"avg {sum(r['latency_ms'] for r in rows) / n / 1000:.1f}s")
    out = HERE / f"results-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"Saved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "questions.jsonl")
