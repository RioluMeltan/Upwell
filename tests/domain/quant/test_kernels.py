"""Compiled rolling kernel parity: skipped cleanly when the crate is not built."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("upwell_kernels")

import numpy as np

from upwell.domain.quant.kernels import numpy_impl, ref, rolling_mean_std


def _fixture() -> np.ndarray:
    values = np.arange(512, dtype=np.float64)
    values = 50.0 + np.sin(values * 0.07) * 4.0
    values[37] = np.nan
    values[211] = np.inf
    values[400] = -np.inf
    return np.ascontiguousarray(values, dtype=np.float64)


def test_compiled_kernel_matches_reference_with_nan_mask() -> None:
    values = _fixture()
    window = 12
    ref_mean, ref_std = ref.rolling_mean_std(values.tolist(), window)
    np_mean, np_std = numpy_impl.rolling_mean_std(values, window)
    comp_mean, comp_std = rolling_mean_std(values, window, path="rust")
    expected_mean = np.asarray(ref_mean, dtype=np.float64)
    expected_std = np.asarray(ref_std, dtype=np.float64)
    assert np.array_equal(np.isnan(comp_mean), np.isnan(expected_mean))
    assert np.array_equal(np.isnan(comp_std), np.isnan(expected_std))
    assert np.array_equal(np.isnan(comp_mean), np.isnan(np_mean))
    np.testing.assert_allclose(comp_mean, expected_mean, rtol=1e-12, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(comp_std, expected_std, rtol=1e-12, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(comp_mean, np_mean, rtol=1e-12, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(comp_std, np_std, rtol=1e-12, atol=0.0, equal_nan=True)


def test_perturbing_one_value_fails_parity() -> None:
    values = _fixture()
    window = 12
    ref_mean, _ = ref.rolling_mean_std(values.tolist(), window)
    expected = np.asarray(ref_mean, dtype=np.float64)
    changed = values.copy()
    changed[100] += 1.0
    perturbed_mean, _ = rolling_mean_std(changed, window, path="rust")
    assert not np.array_equal(perturbed_mean, expected)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(perturbed_mean, expected, rtol=1e-12, atol=0.0, equal_nan=True)


def test_same_strategy_same_equity_sha_under_both_kernel_paths(tmp_path, monkeypatch) -> None:
    from upwell.mcp.toolbox import Toolbox

    hashes: dict[str, str] = {}
    for path in ("numpy", "rust"):
        root = tmp_path / path
        monkeypatch.setenv("UPWELL_KERNEL_PATH", path)
        box = Toolbox(root)
        box.open_run("kernel path parity")
        bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", "2024-12-31T21:00:00Z")
        outcome = box.backtest(bars["id"], params={"lookback": 20})
        box.finish("ok")
        manifest = json.loads(
            (root / "runs" / box.run.run_id / "manifest.json").read_text(encoding="utf-8")
        )
        if path == "numpy":
            assert manifest["kernel"] == "numpy"
        else:
            assert manifest["kernel"].startswith("rust-rolling-")
        hashes[path] = box.artifact(outcome["result"]["equity"], as_="meta")["sha256"]
    assert hashes["numpy"] == hashes["rust"]
