"""``upwell repro``: replay a run's steps and compare every recorded hash."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from upwell.mcp.toolbox import Toolbox


def run_repro(
    run_id: str,
    root: str | Path = ".",
    *,
    toolbox: Toolbox | None = None,
    out: Callable[[str], None] = print,
) -> dict[str, Any]:
    box = toolbox or Toolbox(root)
    original = box.ledger.get(run_id)
    if not original.steps:
        raise ValueError(f"run {run_id} has no replayable steps")
    box.open_run(f"repro of {run_id}")

    previous: str | None = None
    mismatches: list[str] = []
    for index, step in enumerate(original.steps):
        tool = step["tool"]
        args = dict(step["args"])
        if tool == "bars":
            artifact = box.bars(**args)
            previous = artifact["id"]
            if artifact["sha256"] != step["sha256"]:
                mismatches.append(
                    f"step {index} bars sha256: {artifact['sha256']} != {step['sha256']}"
                )
        elif tool == "backtest":
            if previous is None:
                mismatches.append(f"step {index} backtest has no bars input")
                continue
            args["data"] = previous
            result = box.backtest(**args)["result"]
            for key, expected in step["outputs"].items():
                actual = box.artifact(result[key], as_="meta")["sha256"]
                if actual != expected:
                    mismatches.append(f"step {index} {key} sha256: {actual} != {expected}")
            if result["metrics"] != step["metrics"]:
                mismatches.append(f"step {index} metrics differ")
        else:
            mismatches.append(f"step {index} unknown tool {tool!r}")

    status = "ok" if not mismatches else "error"
    box.finish(status, steps=original.steps)
    out(f"repro {run_id}: {'MATCH' if not mismatches else 'MISMATCH'}")
    for mismatch in mismatches:
        out(f"  {mismatch}")
    return {
        "run_id": run_id,
        "match": not mismatches,
        "mismatches": mismatches,
    }
