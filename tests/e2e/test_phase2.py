"""Phase 2 exit: leaky strategy rejected; clean result deflated below raw Sharpe."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from upwell.domain.core.clock import FixedClock
from upwell.domain.core.errors import LookAheadError
from upwell.domain.quant.costs import CostModel
from upwell.mcp.toolbox import Toolbox

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
AS_OF = "2024-12-31T21:00:00Z"


def test_phase2_exit_leaky_is_rejected_and_clean_is_deflated(tmp_path) -> None:
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("phase2 exit")
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)

    # Leaky: reads close[t+1] through the DataView -> rejected structurally.
    with pytest.raises(LookAheadError):
        box.backtest(
            bars["id"],
            engine="event",
            strategy="momentum_next_close",
            params={"lookback": 20},
        )

    report = box.leakage_check(bars["id"])
    assert report["passed"] is True

    # Clean: raw Sharpe is reported beside a strictly lower deflated Sharpe.
    swept = box.sweep(bars["id"], {"lookback": [5, 10, 20, 40]})
    metrics = swept["best"]["metrics"]
    assert metrics["n_trials"] == 4
    assert metrics["sharpe"] is not None and metrics["dsr"] is not None
    assert metrics["dsr"] < metrics["sharpe"]
    assert set(swept["best"]["nulls"]) == {"buy_and_hold", "lagged_signal", "shuffled_entry"}

    # The event engine produces the same envelope through the ExecutionModel.
    event = box.backtest(bars["id"], engine="event", params={"lookback": 20})
    assert event["result"]["spec"]["engine"] == "event"
    assert isinstance(CostModel.from_dict(event["result"]["spec"]["costs"]), CostModel)
