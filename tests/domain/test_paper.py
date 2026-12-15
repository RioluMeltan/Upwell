"""Paper broker: same ExecutionModel as backtest, policy gates and a journal."""

from __future__ import annotations

import pytest

from upwell.domain.engines.base import ExecutionModel, Fill, Order, Rejection
from upwell.domain.engines.paper import (
    PaperBroker,
    PolicyRejection,
)
from upwell.domain.quant.costs import CostModel


def _bar(price: float = 100.0, volume: float = 10_000.0) -> dict[str, float]:
    return {
        "open": price,
        "high": price,
        "low": price,
        "close": price,
        "volume": volume,
    }


def test_paper_fill_matches_execution_model_and_reports_ratio(tmp_path) -> None:
    costs = CostModel(commission_bps=100.0)
    execution = ExecutionModel(costs, fill="close")
    broker = PaperBroker(tmp_path, execution=execution)
    bar = _bar(100.0)
    broker.set_bar("eq_us_X", bar)
    order = Order("eq_us_X", "buy", 2.0, "2024-01-02T00:00:00Z")
    expected = execution.fill_order(order, bar, adv=10_000.0)
    assert isinstance(expected, Fill)

    fill = broker.submit(order)
    assert isinstance(fill, Fill)
    assert fill.price == pytest.approx(expected.price)
    assert fill.cost == pytest.approx(expected.cost)
    assert broker.modelled_vs_realised() == pytest.approx(1.0)
    summary = broker.cost_summary()
    assert summary["n_fills"] == 1
    assert summary["modelled_cost"] == pytest.approx(expected.cost)
    assert summary["realised_cost"] == pytest.approx(expected.cost)
    assert summary["ratio"] == pytest.approx(1.0)

    account = broker.account()
    assert account["positions"]["eq_us_X"] == pytest.approx(2.0)
    assert account["fills"][0]["fill"]["price"] == pytest.approx(expected.price)
    assert account["costs"]["ratio"] == pytest.approx(1.0)
    assert broker.journal_path.exists()
    assert "eq_us_X" in broker.journal_path.read_text(encoding="utf-8")


def test_modelled_vs_realised_ratio_reflects_later_limit_fill(tmp_path) -> None:
    costs = CostModel(commission_bps=100.0)
    execution = ExecutionModel(costs, fill="close")
    broker = PaperBroker(tmp_path, execution=execution)
    broker.set_quote("eq_us_X", 100.0, adv=10_000.0)
    placed = broker.place(
        Order("eq_us_X", "buy", 1.0, "t0"),
        order_type="limit",
        limit=95.0,
    )
    assert placed["status"] == "open"
    assert broker.positions() == {}

    broker.set_quote("eq_us_X", 90.0, adv=10_000.0)
    processed = broker.process_open_orders("eq_us_X")
    assert len(processed) == 1
    assert processed[0]["status"] == "filled"
    fill = broker.fills()[0]
    assert fill.price == pytest.approx(90.9)
    assert fill.cost == pytest.approx(0.9)
    # Estimated on the placement bar (1% of 100 = 1.0), realised on the fill bar.
    assert broker.modelled_vs_realised() == pytest.approx(1.0 / 0.9)
    assert broker.cost_summary()["modelled_cost"] == pytest.approx(1.0)
    assert broker.cost_summary()["realised_cost"] == pytest.approx(0.9)


def test_cancel_and_flatten_update_account_and_journal(tmp_path) -> None:
    execution = ExecutionModel(CostModel(commission_bps=50.0), fill="close")
    broker = PaperBroker(tmp_path, execution=execution)
    broker.set_quote("eq_us_X", 100.0, adv=10_000.0)

    open_result = broker.order(
        "place",
        "eq_us_X",
        1.0,
        type="limit",
        limit=90.0,
        ts="t0",
    )
    assert open_result["status"] == "open"
    order_id = open_result["order_id"]
    assert len(broker.open_orders()) == 1
    assert broker.account("orders")["orders"][0]["status"] == "open"

    cancelled = broker.order("cancel", order_id=order_id)
    assert cancelled["cancelled"] is True
    assert cancelled["status"] == "cancelled"
    assert broker.cancel(order_id) is False
    assert broker.open_orders() == []

    placed = broker.order("place", "eq_us_X", 2.0, side="buy", ts="t1")
    assert placed["status"] == "filled"
    assert broker.positions()["eq_us_X"] == pytest.approx(2.0)

    flattened = broker.order("flatten", "eq_us_X", ts="t2")
    assert flattened["closed"] == pytest.approx(2.0)
    assert flattened["position"] == pytest.approx(0.0)
    assert broker.positions() == {}

    account = broker.account()
    assert account["positions"] == {}
    statuses = {order["order_id"]: order["status"] for order in account["orders"]}
    assert statuses[order_id] == "cancelled"
    assert list(statuses.values()).count("filled") == 2
    assert len(account["fills"]) == 2
    assert len(account["orders"]) == 3
    assert account["pnl"]["realised_pnl"] == pytest.approx(-2.0)
    journal = broker.journal_path.read_text(encoding="utf-8")
    assert '"cancelled"' in journal
    assert '"filled"' in journal


def test_journal_reloads_positions_and_fills(tmp_path) -> None:
    execution = ExecutionModel(CostModel(commission_bps=10.0))
    broker = PaperBroker(tmp_path, execution=execution, initial_cash=50_000.0)
    broker.set_quote("cx_binance_BTC-USDT", 50_000.0, adv=100.0)
    fill = broker.submit(Order("cx_binance_BTC-USDT", "buy", 0.1, "t0"))
    assert isinstance(fill, Fill)

    reloaded = PaperBroker(tmp_path, execution=execution, initial_cash=50_000.0)
    assert reloaded.positions() == broker.positions()
    assert len(reloaded.fills()) == 1
    assert reloaded.pnl()["cash"] == pytest.approx(broker.pnl()["cash"])
    assert reloaded.account()["orders"][0]["status"] == "filled"
    assert reloaded.modelled_vs_realised() == pytest.approx(1.0)


def test_refused_orders_name_their_policy_gate(tmp_path) -> None:
    execution = ExecutionModel(CostModel(commission_bps=10.0))

    live = PaperBroker(tmp_path / "live", execution=execution, mode="live")
    live.set_quote("eq_us_X", 100.0, adv=10_000.0)
    rejected = live.submit(Order("eq_us_X", "buy", 1.0, "t0"))
    assert isinstance(rejected, Rejection)
    assert isinstance(rejected, PolicyRejection)
    assert rejected.gate == "paper-only"
    assert rejected.reason.startswith("paper-only:")
    outcome = live.order("place", "eq_us_X", 1.0, ts="t0")
    assert outcome["status"] == "rejected"
    assert outcome["gate"] == "paper-only"
    assert outcome["fill"] is None

    sized = PaperBroker(tmp_path / "size", execution=execution, max_order_qty=5.0)
    sized.set_quote("eq_us_X", 100.0, adv=10_000.0)
    outcome = sized.order("place", "eq_us_X", 6.0, ts="t0")
    assert outcome["status"] == "rejected"
    assert outcome["gate"] == "size"
    assert "size" in outcome["reason"]

    positioned = PaperBroker(tmp_path / "position", execution=execution, max_position=5.0)
    positioned.set_quote("eq_us_X", 100.0, adv=10_000.0)
    rejection = positioned.submit(Order("eq_us_X", "buy", 6.0, "t0"))
    assert isinstance(rejection, PolicyRejection)
    assert rejection.gate == "position"

    participation = PaperBroker(tmp_path / "participation", execution=execution)
    participation.set_quote("eq_us_X", 100.0, adv=100.0)
    rejection = participation.submit(Order("eq_us_X", "buy", 6.0, "t0"))
    assert isinstance(rejection, PolicyRejection)
    assert rejection.gate == "participation"

    risk = PaperBroker(
        tmp_path / "risk",
        execution=execution,
        initial_cash=1_000.0,
        max_gross_exposure=0.1,
    )
    risk.set_quote("eq_us_X", 100.0, adv=10_000.0)
    rejection = risk.submit(Order("eq_us_X", "buy", 2.0, "t0"))
    assert isinstance(rejection, PolicyRejection)
    assert rejection.gate == "risk"
    assert risk.positions() == {}


def test_missing_quote_is_rejected_not_guessed(tmp_path) -> None:
    broker = PaperBroker(tmp_path)
    rejection = broker.submit(Order("eq_us_MISSING", "buy", 1.0, "t0"))
    assert isinstance(rejection, Rejection)
    assert isinstance(rejection, PolicyRejection)
    assert rejection.gate == "quote"
    assert broker.positions() == {}
