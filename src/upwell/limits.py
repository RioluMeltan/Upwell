"""Measured floor and refusals: what this install can and cannot see.

The floor has three parts: measured latency (``upwell bench``), the data depth
and granularity this install can actually reach, and a resolution audit that
refuses a strategy whose required resolution sits below what the data,
execution path and cost model can support. A refusal carries a citation into
this report, so declining is a finding rather than an excuse.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from upwell._optional import require
from upwell.domain.core.artifact import Provenance
from upwell.domain.core.clock import SystemClock
from upwell.domain.core.hashing import sha256_bytes

REFUSALS = [
    "sub-second and HFT strategies (bar resolution is the floor)",
    "market-making",
    "anything below the bar frequency or sample length of the data",
    "survivorship-biased universes without delisted names",
]

REFUSAL_CODES = [
    "hft_class",
    "market_making_class",
    "sub_minute_without_quote_data",
    "survivorship_biased_universe",
]

REFUSAL_DETAILS = {
    "hft_class": (
        "sub-second and HFT strategies: bar resolution is the floor and retail "
        "round-trip is milliseconds, not microseconds"
    ),
    "market_making_class": (
        "market-making: requires L2 book, queue position and colocation this install does not have"
    ),
    "sub_minute_without_quote_data": (
        "sub-minute strategies without quote data: available data is coarser than the edge"
    ),
    "survivorship_biased_universe": (
        "survivorship-biased universes without delisted names: the result would overstate returns"
    ),
}

UNITS: dict[str, float] = {
    "us": 1e-6,
    "µs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "min": 60.0,
    "m": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
}

# Measured constants from docs/14-limits.md; `upwell bench` replaces the local
# tool timings with numbers from this install.
BASE_LATENCY = {
    "llm_turn_s": [1, 10],
    "mcp_call_ms": [1, 5],
    "python_op_us": [20, 10_000],
}


def _duration_s(value: float | int | str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().lower()
    for suffix in ("min", "day", "hr", "ms", "us", "µs", "s", "m", "h", "d"):
        if text.endswith(suffix):
            number = text[: -len(suffix)].strip()
            try:
                return float(number) * UNITS[suffix]
            except ValueError as exc:
                raise ValueError(f"not a duration: {value!r}") from exc
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"not a duration: {value!r}") from exc


def _format_duration(seconds: float) -> str:
    if seconds >= 86400.0:
        return f"{seconds / 86400.0:.3g}d"
    if seconds >= 3600.0:
        return f"{seconds / 3600.0:.3g}h"
    if seconds >= 60.0:
        return f"{seconds / 60.0:.3g}min"
    if seconds >= 1.0:
        return f"{seconds:.3g}s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3g}ms"
    return f"{seconds * 1e6:.3g}us"


def _memory_gb() -> float | None:
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024**3), 1)
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return round(page_size * pages / (1024**3), 1)
    except (AttributeError, OSError, ValueError):
        return None


def _compute_report() -> dict[str, Any]:
    return {
        "cores": os.cpu_count(),
        "ram_gb": _memory_gb(),
        "gpu": None,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def _kernel_benchmark(*, n: int = 500_000, window: int = 20) -> dict[str, Any]:
    from upwell.domain.quant.kernels import (
        available_paths,
        build_hash,
        numpy_impl,
        ref,
        rolling_mean_std,
        which,
    )

    numpy = require("numpy", extra="data")
    index = numpy.arange(n, dtype=numpy.float64)
    values = numpy.ascontiguousarray(
        100.0 + 10.0 * numpy.sin(index * 0.001) + 0.01 * numpy.cos(index * 0.017)
    )
    input_checksum = sha256_bytes(values.tobytes())

    started = time.perf_counter()
    ref_mean, ref_std = ref.rolling_mean_std(values, window)
    python_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    np_mean, np_std = numpy_impl.rolling_mean_std(values, window)
    numpy_ms = (time.perf_counter() - started) * 1000.0

    rust_ms: float | None = None
    rust_ok: bool | None = None
    has_rust = any(path.startswith("rust-") for path in available_paths())
    if has_rust:
        started = time.perf_counter()
        rust_mean, rust_std = rolling_mean_std(values, window, path="rust")
        rust_ms = (time.perf_counter() - started) * 1000.0
        rust_ok = bool(
            numpy.allclose(rust_mean, np_mean, rtol=1e-12, atol=0.0, equal_nan=True)
            and numpy.allclose(rust_std, np_std, rtol=1e-12, atol=0.0, equal_nan=True)
        )
    parity_ok = bool(
        numpy.allclose(
            numpy.asarray(ref_mean, dtype=numpy.float64),
            np_mean,
            rtol=1e-12,
            atol=0.0,
            equal_nan=True,
        )
        and numpy.allclose(
            numpy.asarray(ref_std, dtype=numpy.float64),
            np_std,
            rtol=1e-12,
            atol=0.0,
            equal_nan=True,
        )
    )
    checksum = sha256_bytes(
        numpy.asarray(np_mean, dtype=numpy.float64).tobytes()
        + numpy.asarray(np_std, dtype=numpy.float64).tobytes()
    )
    machine = _compute_report()
    speedup = round(numpy_ms / rust_ms, 4) if rust_ms is not None and rust_ms > 0.0 else None
    payload: dict[str, Any] = {
        "hot_path": "rolling_mean_std",
        "n": n,
        "window": window,
        "python_ms": round(python_ms, 4),
        "numpy_ms": round(numpy_ms, 4),
        "rust_ms": round(rust_ms, 4) if rust_ms is not None else None,
        "speedup": speedup,
        "checksum": checksum,
        "input_checksum": input_checksum,
        "parity": parity_ok,
        "rust_parity": rust_ok,
        "machine": machine,
        "kernel_path": which(),
        "available_paths": list(available_paths()),
        "build_hash": build_hash(),
    }
    return payload


def bench(
    root: str | Path = ".",
    *,
    kernel: bool = True,
    kernel_n: int = 500_000,
    kernel_window: int = 20,
) -> dict[str, Any]:
    from upwell.mcp.toolbox import Toolbox

    box = Toolbox(root)
    run = box.open_run("bench")
    started = time.perf_counter()
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", "2024-12-31T21:00:00Z")
    bars_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    result = box.backtest(bars["id"], params={"lookback": 20})["result"]
    backtest_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    box.artifact(bars["id"], as_="meta")
    tool_call_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    total = 0
    for index in range(10_000):
        total += index * index
    python_op_us = (time.perf_counter() - started) * 1_000_000.0
    machine = _compute_report()
    kernel_report = (
        _kernel_benchmark(n=kernel_n, window=kernel_window)
        if kernel
        else {
            "hot_path": "vector_backtest",
            "n": kernel_n,
            "python_ms": None,
            "numpy_ms": None,
            "rust_ms": None,
            "speedup": None,
            "checksum": None,
            "machine": machine,
        }
    )
    if kernel_report.get("python_ms") is not None:
        hot_path = (
            "rolling_mean_std"
            if float(kernel_report["python_ms"]) >= backtest_ms
            else "vector_backtest"
        )
    else:
        hot_path = "vector_backtest"
    kernel_report["hot_path"] = hot_path
    provenance = Provenance(
        tool="bench",
        args={"tool": "bench", "hot_path": hot_path, "kernel": kernel_report.get("kernel_path")},
    )
    artifact = box.store.write_json(
        kernel_report,
        kind="report",
        name="kernel_bench",
        provenance=provenance,
    )
    box._record(artifact)
    box.finish("ok")
    report = {
        "run_id": run.run_id,
        "bars_ms": round(bars_ms, 2),
        "backtest_ms": round(backtest_ms, 2),
        "vector_ms": round(backtest_ms, 4),
        "tool_call_ms": round(tool_call_ms, 3),
        "python_op_us": round(python_op_us, 1),
        "rows": bars["rows"],
        "equity_sha256": box.artifact(result["equity"], as_="meta")["sha256"],
        "op_checksum": total,
        "measured_at": SystemClock().iso(),
        "machine": machine,
        "hot_path": hot_path,
        "kernel_bench_artifact": artifact.id,
        "kernel_bench_sha256": artifact.sha256,
        **kernel_report,
    }
    path = Path(root) / "runs" / "bench.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def resolution_audit(
    *,
    holding_period_s: float | str,
    data_granularity_s: float | str,
    signal_half_life_s: float | str | None = None,
    rebalance_interval_s: float | str | None = None,
    execution_latency_s: float | str = 0.005,
    cost_floor_resolution_s: float | str = 0.0,
    safety_factor: float = 3.0,
    borderline_factor: float = 3.0,
) -> dict[str, Any]:
    """Compare the resolution an edge needs with what this install can see.

    ``required = min(holding period, signal half-life, rebalance interval) / safety_factor``.
    ``available`` is the coarsest binding constraint: data granularity,
    execution round-trip or the cost-implied holding floor. If the edge needs a
    finer duration than that (``required << available``) it is invisible and the
    audit refuses with a citation; within ``borderline_factor`` it is a
    sensitivity study; clearly coarser required resolution is feasible.
    """
    if safety_factor <= 0.0:
        raise ValueError("safety_factor is not positive; pass a value above zero")
    if borderline_factor <= 1.0:
        raise ValueError("borderline_factor is 1 or less; pass a value greater than 1")
    candidates = {
        "holding_period": _duration_s(holding_period_s),
        "data_granularity": _duration_s(data_granularity_s),
        "execution_latency": _duration_s(execution_latency_s),
        "cost_floor": _duration_s(cost_floor_resolution_s),
    }
    if candidates["holding_period"] <= 0.0 or candidates["data_granularity"] <= 0.0:
        raise ValueError(
            "holding period or data granularity is not positive; pass durations above zero"
        )
    if candidates["execution_latency"] < 0.0 or candidates["cost_floor"] < 0.0:
        raise ValueError("latency or cost floor is negative; pass zero or a positive duration")
    horizon_terms = [candidates["holding_period"]]
    if signal_half_life_s is not None:
        half_life = _duration_s(signal_half_life_s)
        if half_life <= 0.0:
            raise ValueError("signal half-life is not positive; pass a duration above zero")
        candidates["signal_half_life"] = half_life
        horizon_terms.append(half_life)
    if rebalance_interval_s is not None:
        rebalance = _duration_s(rebalance_interval_s)
        if rebalance <= 0.0:
            raise ValueError("rebalance interval is not positive; pass a duration above zero")
        candidates["rebalance_interval"] = rebalance
        horizon_terms.append(rebalance)

    required_s = min(horizon_terms) / safety_factor
    available_components = {
        "data": candidates["data_granularity"],
        "execution": candidates["execution_latency"],
        "cost_floor": candidates["cost_floor"],
    }
    binding = max(available_components, key=lambda key: available_components[key])
    available_s = available_components[binding]
    if available_s <= 0.0:
        raise ValueError(
            "available resolution is not positive; check data_granularity_s and execution_latency_s"
        )

    ratio = required_s / available_s
    if required_s * borderline_factor < available_s:
        verdict = "impossible"
    elif required_s > available_s * borderline_factor:
        verdict = "feasible"
    else:
        verdict = "borderline"
    refused = verdict == "impossible"

    field = {"data": "data", "execution": "execution", "cost_floor": "cost_floor"}[binding]
    if verdict == "impossible":
        reason = (
            f"required resolution {_format_duration(required_s)} is below the available "
            f"floor {_format_duration(available_s)} imposed by {binding} "
            f"({_format_duration(required_s)} vs {_format_duration(available_s)})"
        )
        citation = f"cannot evaluate this: {reason} (limits.{field})"
    elif verdict == "borderline":
        reason = (
            f"required resolution {_format_duration(required_s)} is within "
            f"{borderline_factor:g}x of available {_format_duration(available_s)} "
            f"({binding}); treat as a sensitivity study, not a proof"
        )
        citation = f"borderline: {reason} (limits.{field})"
    else:
        reason = (
            f"required resolution {_format_duration(required_s)} is supported by available "
            f"{_format_duration(available_s)} ({binding})"
        )
        citation = f"supported: {reason} (limits.{field})"

    return {
        "required_s": required_s,
        "available_s": available_s,
        "available_components_s": available_components,
        "binding": binding,
        "ratio": ratio,
        "safety_factor": safety_factor,
        "horizon_s": candidates,
        "verdict": verdict,
        "refused": refused,
        "proceed": verdict == "feasible",
        "reason": reason,
        "citation": citation,
    }


def refuse(
    reason: str | dict[str, Any],
    *,
    root: str | Path = ".",
    limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured refusal carrying a citation into the limits report.

    Pass either a resolution audit returned by :func:`resolution_audit` or a
    refusal code/reason string. Declining is a finding, so the response names
    the limit it cites instead of raising an uncited exception.
    """
    if isinstance(reason, dict):
        audit = dict(reason)
        verdict = str(audit.get("verdict", "impossible"))
        return {
            "refused": bool(audit.get("refused", verdict == "impossible")),
            "code": "resolution",
            "verdict": verdict,
            "reason": audit.get("reason") or audit.get("citation") or "resolution refusal",
            "citation": audit.get("citation") or "(limits.resolution)",
            "audit": audit,
        }
    report = limits if limits is not None else limits_report(root)
    code = str(reason)
    details = report.get("refusal_reasons", REFUSAL_DETAILS)
    if code in details:
        detail = str(details[code])
        citation = f"cannot evaluate this: {detail} (limits.refuses[{code}])"
    elif code in report.get("refuses", []):
        detail = REFUSAL_DETAILS.get(code, code)
        citation = f"cannot evaluate this: {detail} (limits.refuses[{code}])"
    else:
        detail = code
        citation = f"cannot evaluate this: {detail} (limits.report)"
    return {
        "refused": True,
        "code": code,
        "reason": detail,
        "citation": citation,
    }


def limits_report(root: str | Path = ".") -> dict[str, Any]:
    bench_path = Path(root) / "runs" / "bench.json"
    measured = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
    return {
        "measured": measured is not None,
        "bench": measured,
        "kernel": {
            "hot_path": measured.get("hot_path") if measured else None,
            "python_ms": measured.get("python_ms") if measured else None,
            "numpy_ms": measured.get("numpy_ms") if measured else None,
            "rust_ms": measured.get("rust_ms") if measured else None,
            "speedup": measured.get("speedup") if measured else None,
            "artifact": measured.get("kernel_bench_artifact") if measured else None,
        },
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
            "tool_call": measured.get("tool_call_ms") if measured else None,
        },
        "latency": {
            "llm_turn_s": list(BASE_LATENCY["llm_turn_s"]),
            "mcp_call_ms": list(BASE_LATENCY["mcp_call_ms"]),
            "python_op_us": list(BASE_LATENCY["python_op_us"]),
            "measured_at": measured.get("measured_at") if measured else None,
            "bench": measured.get("run_id") if measured else None,
            "bars_ms": measured.get("bars_ms") if measured else None,
            "backtest_ms": measured.get("backtest_ms") if measured else None,
            "tool_call_ms": measured.get("tool_call_ms") if measured else None,
            "python_op_us_measured": measured.get("python_op_us") if measured else None,
        },
        "data": {
            "equity": "1d (free) / 1m (paid)",
            "crypto": "1d, 1h, 1m",
            "order_book": False,
            "demo": "2019-01-02..2024-12-31",
        },
        "execution": {"min_round_trip_ms": 5, "colocation": False},
        "statistics": {"min_trades_for_claim": 100, "min_obs_for_dsr": 2000},
        "compute": _compute_report(),
        "refuses": list(REFUSAL_CODES),
        "refusal_reasons": dict(REFUSAL_DETAILS),
        "refusals": REFUSALS,
        "run": "python -m upwell bench" if measured is None else None,
    }


__all__ = [
    "BASE_LATENCY",
    "REFUSALS",
    "REFUSAL_CODES",
    "REFUSAL_DETAILS",
    "bench",
    "limits_report",
    "refuse",
    "resolution_audit",
]
