"""Measured floor and refusals: what this install can and cannot see."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from upwell.domain.core.clock import SystemClock

REFUSALS = [
    "sub-second and HFT strategies (bar resolution is the floor)",
    "market-making",
    "anything below the bar frequency or sample length of the data",
    "survivorship-biased universes without delisted names",
]


def bench(root: str | Path = ".") -> dict[str, Any]:
    from upwell.mcp.toolbox import Toolbox

    box = Toolbox(root)
    run = box.open_run("bench")
    started = time.perf_counter()
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", "2024-12-31T21:00:00Z")
    bars_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    result = box.backtest(bars["id"], params={"lookback": 20})["result"]
    backtest_ms = (time.perf_counter() - started) * 1000.0
    box.finish("ok")
    report = {
        "run_id": run.run_id,
        "bars_ms": round(bars_ms, 2),
        "backtest_ms": round(backtest_ms, 2),
        "rows": bars["rows"],
        "equity_sha256": box.artifact(result["equity"], as_="meta")["sha256"],
        "measured_at": SystemClock().iso(),
    }
    path = Path(root) / "runs" / "bench.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def limits_report(root: str | Path = ".") -> dict[str, Any]:
    bench_path = Path(root) / "runs" / "bench.json"
    measured = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
    return {
        "measured": measured is not None,
        "bench": measured,
        "resolution": {
            "min_freq": "1d",
            "annualisation": {"equity": 252, "crypto": 365},
            "note": "intraday requires a vendor that serves it; the demo lake is daily",
        },
        "data_depth": {
            "demo": "2019-01-02..2024-12-31",
            "binance": "public history, cached in the lake",
        },
        "latency_floor_ms": {
            "bars": measured["bars_ms"] if measured else None,
            "backtest": measured["backtest_ms"] if measured else None,
        },
        "refusals": REFUSALS,
        "run": "python -m upwell bench" if measured is None else None,
    }
