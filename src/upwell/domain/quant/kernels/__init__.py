"""Rolling kernel loader: numpy fallback, optional Rust/PyO3 extension.

The loader imports numpy lazily so a core-only install can import this module.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

from upwell._optional import require

from .ref import rolling_mean_std as rolling_mean_std_ref

__all__ = [
    "available_paths",
    "build_hash",
    "which",
    "rolling_mean_std",
    "rolling_mean_std_ref",
]


def _rust_module() -> Any | None:
    try:
        return importlib.import_module("upwell_kernels")
    except Exception:
        return None


def _rust_label(module: Any) -> str:
    version = str(getattr(module, "__version__", "0.1.0"))
    return f"rust-rolling-{version}"


def _choice(path: str | None = None) -> str:
    selected = (path or os.environ.get("UPWELL_KERNEL_PATH") or "auto").strip().lower()
    if selected in {"numpy", "python"}:
        return "numpy"
    if selected in {"rust", "auto", ""}:
        return selected or "auto"
    return "auto"


def available_paths() -> tuple[str, ...]:
    module = _rust_module()
    if module is None:
        return ("numpy",)
    return ("numpy", _rust_label(module))


def which(path: str | None = None) -> str:
    """Name the kernel path that a call would execute and manifests record."""
    choice = _choice(path)
    module = _rust_module()
    if choice == "numpy" or module is None:
        return "numpy"
    return _rust_label(module)


def _build_record() -> dict[str, Any] | None:
    candidates = [
        Path(__file__).resolve().parents[5] / "kernels" / "rolling" / "build.json",
        Path.cwd() / "kernels" / "rolling" / "build.json",
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            return payload
    return None


def build_hash() -> str | None:
    module = _rust_module()
    if module is not None:
        embedded = getattr(module, "__build_hash__", None)
        if embedded:
            return str(embedded)
    record = _build_record()
    if record is not None:
        value = record.get("source_sha256") or record.get("build_hash")
        if value:
            return str(value)
    return None


def provenance(path: str | None = None) -> dict[str, str | None]:
    return {"kernel": which(path), "kernel_build_hash": build_hash()}


def rolling_mean_std(
    x: Any,
    window: int,
    *,
    path: str | None = None,
) -> tuple[Any, Any]:
    """Run the rolling mean/std kernel through the selected backend."""
    if window < 1:
        raise ValueError("window is below 1; pass an integer of at least 1")
    numpy = require("numpy", extra="data")
    values = numpy.ascontiguousarray(x, dtype=numpy.float64)
    if values.ndim != 1:
        raise ValueError(
            "kernel input has the wrong shape or dtype; pass a contiguous 1-D float64 array"
        )
    choice = _choice(path)
    module = _rust_module()
    if choice != "numpy" and module is not None:
        result = module.rolling_mean_std(values, int(window))
        return numpy.asarray(result[0], dtype=numpy.float64), numpy.asarray(
            result[1], dtype=numpy.float64
        )
    from . import numpy_impl

    return numpy_impl.rolling_mean_std(values, int(window))
