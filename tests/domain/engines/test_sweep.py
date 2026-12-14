"""Sweep records the whole grid and reports the winner's deflated Sharpe."""

from __future__ import annotations

import pytest

from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.tables import read_table_rows
from upwell.domain.engines.sweep import sweep_grid
from upwell.domain.quant.costs import CostModel


def bars(closes: list[float], symbol: str = "eq_us_SPY") -> list[dict]:
    return [
        {"instrument_id": symbol, "ts": f"2024-01-{index + 1:02d}", "price": close, "close": close}
        for index, close in enumerate(closes)
    ]


TREND = [100, 101, 102, 103, 104, 103, 105, 106, 107, 108, 107, 109, 110, 111, 112, 111]


def run(tmp_path, param_space=None, **overrides):
    store = ArtifactStore("run_sweep", root=tmp_path)
    options = {
        "store": store,
        "param_space": param_space or {"lookback": [1, 2, 3]},
        "costs": CostModel(commission_bps=2),
        "annualisation": 252,
        "data_hash": "d1",
    }
    options.update(overrides)
    return sweep_grid(bars(TREND), **options), store


def test_every_trial_is_recorded(tmp_path) -> None:
    outcome, store = run(tmp_path)
    assert outcome.n_trials == 3
    assert len(outcome.trials) == 3
    rows = read_table_rows(store, outcome.trials_artifact)
    assert [row["trial"] for row in rows] == [0, 1, 2]
    assert all("params" in row and "sharpe" in row for row in rows)


def test_the_winner_is_the_objective_maximum(tmp_path) -> None:
    outcome, _ = run(tmp_path)
    scores = [trial["metrics"]["sharpe"] for trial in outcome.trials]
    assert outcome.best["metrics"]["sharpe"] == max(scores)
    assert outcome.result.strategy["params"] == outcome.best["params"]


def test_the_winner_is_deflated_for_the_whole_grid(tmp_path) -> None:
    outcome, _ = run(tmp_path)
    metrics = outcome.result.metrics
    assert metrics["n_trials"] == 3
    assert metrics["dsr"] is not None
    assert metrics["dsr"] <= (metrics["psr"] or 0.0) + 1e-12


def test_a_single_trial_has_no_deflation(tmp_path) -> None:
    outcome, _ = run(tmp_path, param_space={"lookback": [2]})
    assert outcome.n_trials == 1
    assert outcome.result.metrics["dsr"] is None


def test_two_variables_make_the_cartesian_product(tmp_path) -> None:
    outcome, _ = run(tmp_path, param_space={"lookback": [1, 2], "unused": [0, 1]})
    assert outcome.n_trials == 4
    assert {tuple(sorted(trial["params"])) for trial in outcome.trials} == {("lookback", "unused")}


def test_empty_grids_and_bad_objectives_are_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="empty"):
        run(tmp_path, param_space={"lookback": []})
    with pytest.raises(ValueError, match="objective"):
        run(tmp_path, objective="magic")


def test_the_sweep_is_deterministic(tmp_path) -> None:
    first, first_store = run(tmp_path / "a")
    second, second_store = run(tmp_path / "b")
    assert (
        first_store.get(first.result.equity).sha256 == second_store.get(second.result.equity).sha256
    )
    assert first.result.metrics == second.result.metrics
