"""Phase 4 exit: shuffled feature order is a contract error, not a number."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from upwell.domain.core.clock import FixedClock
from upwell.domain.core.errors import ConfigError, ContractError
from upwell.domain.core.tables import read_table_rows, write_table_artifact
from upwell.mcp.toolbox import Toolbox

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
AS_OF = "2024-12-31T21:00:00Z"


def test_phase4_exit_fit_predict_and_shuffled_contract(tmp_path) -> None:
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("phase4")
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    fitted = box.fit(bars["id"], ["open", "high", "low", "volume"], target="close")
    assert fitted["model"]["feature_contract"]["names"] == ["open", "high", "low", "volume"]
    assert fitted["model"]["metrics"]["mse"] >= 0
    assert "ic" in fitted["model"]["metrics"]

    predicted = box.predict(fitted["model_id"], bars["id"])
    assert predicted["rows"] == bars["rows"]
    assert box.artifact(predicted["predictions"]["id"], as_="table")[0]["prediction"] is not None

    rows = read_table_rows(box.store, bars["id"])
    shuffled_rows = [
        {key: row[key] for key in ("volume", "low", "high", "open", "ts", "instrument_id", "close")}
        for row in rows
    ]
    shuffled = write_table_artifact(box.store, shuffled_rows, name="shuffled")
    with pytest.raises(ContractError, match="reordering"):
        box.predict(fitted["model_id"], shuffled.id)


def test_forecast_is_one_contract_with_quantiles(tmp_path) -> None:
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("phase4 forecast")
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    result = box.forecast(bars["id"], horizon=5)
    forecast = result["forecast"]
    assert forecast["schema"] == "upwell.forecast.v1"
    assert len(forecast["point"]) == 5
    assert set(forecast["quantiles"]) == {"0.1", "0.5", "0.9"}
    assert forecast["fit_metrics"]["mae"] >= 0


def test_unknown_estimator_is_refused(tmp_path) -> None:
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("phase4")
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    with pytest.raises(ConfigError, match="ridge"):
        box.fit(bars["id"], ["open", "high"], estimator="xgb")
