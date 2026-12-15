"""Phase-4 tool integration: memory, skills, flows, stats, L5 quant, paper broker."""

from __future__ import annotations

from datetime import UTC, datetime

from upwell.domain.core.clock import FixedClock
from upwell.mcp.toolbox import Toolbox

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
AS_OF = "2024-12-31T21:00:00Z"


def make_box(tmp_path):
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("phase4 integration")
    return box


def test_memory_remember_recall_and_verify(tmp_path) -> None:
    box = make_box(tmp_path)
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    record = box.memory("remember", "claim", {"statement": "momentum on SPY works"}, [bars["id"]])
    assert record["id"].startswith("clm_")
    recalled = box.memory("recall", query="momentum")
    assert recalled["records"][0]["id"] == record["id"]
    verified = box.records_verify()
    assert verified["ok"] is True


def test_skills_list_and_check(tmp_path) -> None:
    box = make_box(tmp_path)
    listed = box.skill("list")
    assert listed["skills"]
    assert all("body" not in row for row in listed["skills"])
    checked = box.skill("check")
    assert "ok" in checked


def test_flow_validate_and_run_headless(tmp_path) -> None:
    box = make_box(tmp_path)
    flow = {
        "schema": "upwell.flow.v1",
        "name": "smoke-bars",
        "version": "1.0.0",
        "nodes": [
            {
                "id": "b",
                "type": "tool",
                "tool": "bars",
                "params": {
                    "symbols": ["SPY"],
                    "start": "2024-01-01",
                    "end": "2024-01-31",
                    "as_of": "$run.as_of",
                },
            }
        ],
    }
    validated = box.flow("validate", graph=flow)
    assert validated["valid"] is True
    result = box.flow("run", graph=flow, params={"as_of": "2024-01-31T21:00:00Z"})
    assert result.get("status") == "ok", result


def test_stats_reconciles_to_the_ledger(tmp_path) -> None:
    box = make_box(tmp_path)
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    box.backtest(bars["id"], params={"lookback": 20})
    result = box.stats(run_id=box.run.run_id, json=True)
    reconcile = result["reconcile"]
    assert reconcile["reconciled"] is True
    assert reconcile["spend_usd"]["reconciled_to_cent"] is True


def test_factors_define_and_list(tmp_path) -> None:
    box = make_box(tmp_path)
    defined = box.factors("define", name="mom5", expr="ts_delta(close, 1) / delay(close, 1)")
    assert defined["factor_id"].startswith("fac_")
    assert any(item["name"] == "mom5" for item in box.factors("list")["factors"])


def test_optimize_rebalance_risk_and_monte_carlo(tmp_path) -> None:
    box = make_box(tmp_path)
    weights = box.optimize(
        method="min_var",
        returns={"A": [0.01, -0.01, 0.02] * 10, "B": [0.005, 0.002, -0.003] * 10},
    )["weights"]
    assert sum(weights.values()) == 1.0 or abs(sum(weights.values()) - 1.0) < 1e-6
    rebalanced = box.rebalance(
        weights={"A": 1.0},
        positions={},
        lots=1,
        drift_band=0.0,
        costs={"commission_bps": 1},
        prices={"A": 10.0},
        equity=1000.0,
    )
    assert rebalanced["n_trades"] == 1
    result = box.risk({"returns": [0.01, -0.02, 0.015, -0.005] * 20}, what="var")
    assert "var" in result and "cvar" in result

    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    box.backtest(bars["id"], params={"lookback": 20})
    mc = box.monte_carlo(run_id=box.run.run_id, n=1000)
    assert 0.0 <= mc["p_ruin"] <= 1.0
    assert mc["terminal"]["median"] > 0


def test_paper_order_and_account(tmp_path) -> None:
    box = make_box(tmp_path)
    placed = box.order(action="place", symbol="SPY", qty=1.0, side="buy")
    assert placed["status"] == "filled"
    assert box.account("positions")["positions"]["eq_us_SPY"] == 1.0


def test_debate_without_evidence_is_no_case_made(tmp_path) -> None:
    box = make_box(tmp_path)
    result = box.debate("momentum works")
    assert result["outcome"] == "no_case_made"
    assert result["no_case_made"] is True


def test_delegate_runs_tool_tasks(tmp_path) -> None:
    box = make_box(tmp_path)
    tasks = [
        {
            "id": "A1",
            "goal": "fetch bars",
            "tool": "bars",
            "args": {
                "symbols": ["SPY"],
                "start": "2024-01-01",
                "end": "2024-01-31",
                "as_of": "2024-01-31T21:00:00Z",
            },
        }
    ]
    result = box.delegate(tasks)
    assert result["n_workers"] == 1
    assert result["results"][0]["id"] == "A1"
