"""Kernel loader fallback, reference parity and manifest provenance."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("numpy")

import numpy as np

from upwell.domain.quant.kernels import (
    available_paths,
    build_hash,
    numpy_impl,
    ref,
    rolling_mean_std,
    which,
)


def _values() -> np.ndarray:
    x = np.linspace(10.0, 30.0, 256, dtype=np.float64)
    x[7] = np.nan
    x[128] = np.inf
    return np.ascontiguousarray(x)


def test_reference_and_numpy_match_with_nan_policy() -> None:
    values = _values()
    ref_mean, ref_std = ref.rolling_mean_std(values.tolist(), 8)
    np_mean, np_std = numpy_impl.rolling_mean_std(values, 8)
    expected_mean = np.asarray(ref_mean, dtype=np.float64)
    expected_std = np.asarray(ref_std, dtype=np.float64)
    assert np.array_equal(np.isnan(np_mean), np.isnan(expected_mean))
    assert np.array_equal(np.isnan(np_std), np.isnan(expected_std))
    assert np.all(np.isnan(np_mean[:7]))
    assert np.all(np.isnan(np_mean[7:15]))
    assert np.all(np.isnan(np_mean[128:136]))
    np.testing.assert_allclose(np_mean, expected_mean, rtol=1e-12, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(np_std, expected_std, rtol=1e-12, atol=0.0, equal_nan=True)


def test_loader_falls_back_to_numpy_and_which_names_the_path(monkeypatch) -> None:
    values = _values()
    monkeypatch.setenv("UPWELL_KERNEL_PATH", "numpy")
    assert which() == "numpy"
    mean, std = rolling_mean_std(values, 8)
    np_mean, np_std = numpy_impl.rolling_mean_std(values, 8)
    np.testing.assert_allclose(mean, np_mean, rtol=1e-12, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(std, np_std, rtol=1e-12, atol=0.0, equal_nan=True)
    if any(path.startswith("rust-") for path in available_paths()):
        monkeypatch.setenv("UPWELL_KERNEL_PATH", "rust")
        assert which().startswith("rust-rolling-")
    assert build_hash() is None or len(str(build_hash())) == 64


def test_factor_rolling_uses_kernel_path_and_preserves_values(monkeypatch) -> None:
    from upwell.domain.factors import evaluate_factor

    time_steps = 80
    t = np.arange(time_steps, dtype=np.float64).reshape(-1, 1)
    panel = {"close": np.hstack([100.0 + t * 0.1 + np.sin(t * 0.2), 50.0 + t * 0.05])}
    panel["close"][10, 0] = np.nan
    expr = "ts_mean(close, 5) + 2 * ts_std(close, 5) + ts_zscore(close, 5)"
    if any(path.startswith("rust-") for path in available_paths()):
        monkeypatch.setenv("UPWELL_KERNEL_PATH", "numpy")
        numpy_result = evaluate_factor(expr, panel)
        monkeypatch.setenv("UPWELL_KERNEL_PATH", "rust")
        rust_result = evaluate_factor(expr, panel)
        assert numpy_result == rust_result
    else:
        monkeypatch.setenv("UPWELL_KERNEL_PATH", "numpy")
        assert evaluate_factor(expr, panel)[0][0] is None


def test_manifest_records_kernel_path(tmp_path, monkeypatch) -> None:
    from upwell.mcp.toolbox import Toolbox

    monkeypatch.setenv("UPWELL_KERNEL_PATH", "numpy")
    box = Toolbox(tmp_path)
    box.open_run("kernel manifest")
    bars = box.bars(["SPY"], "2024-01-01", "2024-01-31", "2024-01-31T21:00:00Z")
    result = box.backtest(bars["id"], params={"lookback": 10})
    box.finish("ok")
    manifest = json.loads(
        (tmp_path / "runs" / box.run.run_id / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["kernel"] == "numpy"
    assert "kernel_build_hash" in manifest
    assert result["result"]["spec"]["kernel"] == "numpy"
