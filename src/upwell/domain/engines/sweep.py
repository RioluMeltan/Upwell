"""Sweep: run a parameter grid, record every trial, deflate the winner."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from upwell.domain.core.artifact import Artifact, ArtifactStore
from upwell.domain.core.result import Result
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.engines.vector import prepare_portfolio, vector_backtest
from upwell.domain.quant.costs import CostModel
from upwell.domain.quant.metrics import summarise

_OBJECTIVES = {"sharpe", "sortino", "calmar", "cagr", "total_return", "psr"}


@dataclass(frozen=True, slots=True)
class SweepOutcome:
    n_trials: int
    objective: str
    trials: list[dict[str, Any]]
    best: dict[str, Any]
    result: Result
    trials_artifact: Artifact
    leaderboard_artifact: Artifact


def _grid(
    param_space: Mapping[str, Sequence[Any]], max_trials: int
) -> tuple[list[str], list[tuple[Any, ...]]]:
    keys = list(param_space)
    if not keys:
        return [], [()]
    values: list[list[Any]] = []
    for key in keys:
        sequence = list(param_space[key])
        if not sequence:
            raise ValueError(f"param_space[{key!r}] is empty")
        values.append(sequence)
    return keys, list(product(*values))[:max_trials]


def sweep_grid(
    bars: Sequence[dict[str, Any]],
    *,
    store: ArtifactStore,
    strategy: str = "momentum",
    param_space: Mapping[str, Sequence[Any]],
    costs: CostModel | None = None,
    annualisation: int = 252,
    seed: int = 8123,
    data_hash: str = "",
    objective: str = "sharpe",
    freq: str = "1d",
    max_trials: int = 200,
) -> SweepOutcome:
    if objective not in _OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}; expected one of sorted(_OBJECTIVES)")
    keys, grid = _grid(param_space, max_trials)
    if not grid:
        raise ValueError("parameter grid is empty; add at least one value for a parameter")
    n_trials = len(grid)
    model = costs or CostModel()

    trials: list[dict[str, Any]] = []
    for index, combination in enumerate(grid):
        params = dict(zip(keys, combination, strict=True))
        prepared = prepare_portfolio(bars, strategy=strategy, params=params, costs=model, seed=seed)
        metrics = summarise(
            prepared.returns,
            annualisation,
            turnover=prepared.turnover,
            cost_returns=prepared.costs,
            n_trials=n_trials,
        )
        metrics["n_trades"] = sum(len(item["trades"]) for item in prepared.per_instrument)
        metrics["avg_hold_days"] = 0.0
        trials.append({"trial": index, "params": params, "metrics": metrics})

    def score(trial: dict[str, Any]) -> float:
        value = trial["metrics"].get(objective)
        return float(value) if value is not None else float("-inf")

    best = max(trials, key=score)
    result = vector_backtest(
        bars,
        store=store,
        strategy=strategy,
        params=best["params"],
        costs=model,
        annualisation=annualisation,
        seed=seed,
        data_hash=data_hash,
        freq=freq,
        n_trials=n_trials,
    )

    trial_rows = [
        {
            "trial": trial["trial"],
            "params": json.dumps(trial["params"], sort_keys=True),
            **trial["metrics"],
        }
        for trial in trials
    ]
    trials_artifact = write_table_artifact(store, trial_rows, name="sweep_trials")
    leaderboard = sorted(trials, key=score, reverse=True)[:20]
    leaderboard_artifact = store.write_json(
        {
            "objective": objective,
            "n_trials": n_trials,
            "trials": [
                {
                    "trial": trial["trial"],
                    "params": trial["params"],
                    "metrics": trial["metrics"],
                }
                for trial in leaderboard
            ],
        },
        kind="report",
        name="sweep_leaderboard",
    )
    return SweepOutcome(
        n_trials=n_trials,
        objective=objective,
        trials=trials,
        best=best,
        result=result,
        trials_artifact=trials_artifact,
        leaderboard_artifact=leaderboard_artifact,
    )
