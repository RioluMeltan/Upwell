"""Population Stability Index on known distributions and row windows."""

from __future__ import annotations

import math

import pytest

from upwell.domain.quant.drift import (
    categorical_psi,
    drift_report,
    drift_status,
    population_stability_index,
    psi,
)


def test_identical_samples_have_zero_psi() -> None:
    sample = [float(index) for index in range(100)]
    assert psi(sample, sample) == pytest.approx(0.0, abs=1e-12)
    assert population_stability_index(sample, sample) == pytest.approx(0.0, abs=1e-12)


def test_known_categorical_psi_matches_closed_form() -> None:
    expected = {"a": 0.5, "b": 0.5}
    actual = {"a": 0.9, "b": 0.1}
    closed_form = 0.4 * math.log(0.9 / 0.5) + (-0.4) * math.log(0.1 / 0.5)
    assert categorical_psi(expected, actual) == pytest.approx(closed_form)
    assert categorical_psi(["a", "b"], ["a", "b"]) == pytest.approx(0.0)


def test_shifted_live_window_raises_finite_psi() -> None:
    train = [float(index) for index in range(100)]
    small_shift = [value + 2.0 for value in train]
    large_shift = [value + 50.0 for value in train]
    small = psi(train, small_shift)
    large = psi(train, large_shift)
    assert small is not None and large is not None
    assert math.isfinite(small) and math.isfinite(large)
    assert 0.0 <= small < large
    assert large >= 0.25
    assert drift_status(small) in {"stable", "moderate", "significant"}
    assert drift_status(large) == "significant"
    assert drift_status(None) == "unknown"


def test_constant_reference_handles_identical_and_shifted_windows() -> None:
    constant = [1.0] * 50
    assert psi(constant, constant) == pytest.approx(0.0)
    shifted = psi(constant, [2.0] * 50)
    assert shifted is not None
    assert math.isfinite(shifted)
    assert shifted > 1.0


def test_empty_invalid_and_single_bin_edges() -> None:
    assert psi([], [1.0, 2.0]) is None
    assert psi([1.0, 2.0], []) is None
    assert psi([1.0, 2.0, 3.0], [100.0, 200.0], bins=1) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="bins"):
        psi([1.0, 2.0], [1.0, 2.0], bins=0)
    with pytest.raises(ValueError, match="epsilon"):
        psi([1.0, 2.0], [1.0, 2.0], epsilon=0.0)
    assert categorical_psi([], []) is None


def test_drift_report_for_numeric_sequence_and_rows() -> None:
    train = [float(index) for index in range(60)]
    live = [value + 100.0 for value in train]
    report = drift_report(train, live, bins=6)
    assert report["features"]["value"] is not None
    assert report["max_psi"] == pytest.approx(report["features"]["value"])
    assert report["status"] == "significant"
    assert report["drifted"] is True

    train_rows = [{"ts": "2024-01-01", "x": float(i), "y": float(i % 5)} for i in range(60)]
    live_rows = [{"ts": "2024-06-01", "x": float(i) + 100.0, "y": float(i % 5)} for i in range(60)]
    rows = drift_report(train_rows, live_rows, bins=6)
    assert set(rows["features"]) == {"x", "y"}
    assert rows["features"]["x"] >= 0.25
    assert rows["features"]["y"] == pytest.approx(0.0)
    assert rows["status"] == "significant"
    assert rows["drifted"] is True
    identical = drift_report(train_rows, train_rows, bins=6)
    assert identical["status"] == "stable"
    assert identical["drifted"] is False
