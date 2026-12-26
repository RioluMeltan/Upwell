"""Monte Carlo robustness: block bootstrap or iid resampling over returns."""

from __future__ import annotations

import random
import statistics
from typing import Any


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def monte_carlo(
    returns: list[float] | tuple[float, ...],
    *,
    method: str = "block_bootstrap",
    n: int = 1000,
    seed: int = 8123,
    block: int = 5,
    ruin: float = 0.5,
) -> dict[str, Any]:
    if method not in {"block_bootstrap", "iid"}:
        raise ValueError("Monte Carlo method is unknown; choose block_bootstrap or iid")
    if int(n) < 1000:
        raise ValueError("Monte Carlo n is below 1000; use at least 1000 paths")
    data = [float(value) for value in returns]
    if not data:
        raise ValueError("returns are empty; pass at least one observation")
    rng = random.Random(seed)
    block = max(1, min(int(block), len(data)))
    terminal: list[float] = []
    drawdowns: list[float] = []
    ruined = 0
    for _ in range(n):
        if method == "iid":
            path = [rng.choice(data) for _ in data]
        else:
            path = []
            while len(path) < len(data):
                start = rng.randrange(0, len(data) - block + 1)
                path.extend(data[start : start + block])
            path = path[: len(data)]
        equity = 1.0
        peak = 1.0
        worst = 0.0
        for period in path:
            equity *= 1.0 + period
            peak = max(peak, equity)
            worst = min(worst, equity / peak - 1.0)
        terminal.append(equity)
        drawdowns.append(worst)
        if equity <= ruin:
            ruined += 1
    return {
        "method": method,
        "n": int(n),
        "seed": int(seed),
        "n_obs": len(data),
        "terminal": {
            "p05": _percentile(terminal, 0.05),
            "median": _percentile(terminal, 0.5),
            "p95": _percentile(terminal, 0.95),
        },
        "drawdown": {
            "p05": _percentile(drawdowns, 0.05),
            "median": _percentile(drawdowns, 0.5),
            "p95": _percentile(drawdowns, 0.95),
        },
        "p_ruin": ruined / n,
        "mean_terminal": statistics.fmean(terminal),
    }
