"""The measurable floor: limits report, resolution audits and cited refusals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from upwell.limits import bench, limits_report, refuse, resolution_audit


def test_limits_report_preserves_the_floor_and_adds_the_self_report(tmp_path: Path) -> None:
    report = limits_report(tmp_path)
    assert report["measured"] is False
    assert report["resolution"]["annualisation"] == {"equity": 252, "crypto": 365}
    assert any("HFT" in refusal for refusal in report["refusals"])
    assert "hft_class" in report["refuses"]
    assert "market_making_class" in report["refuses"]
    assert report["execution"]["min_round_trip_ms"] >= 1
    assert report["execution"]["colocation"] is False
    assert report["statistics"]["min_trades_for_claim"] >= 100
    assert report["statistics"]["min_obs_for_dsr"] >= 1000
    assert report["compute"]["python"]
    assert report["data"]["order_book"] is False
    assert report["data_depth"]["demo"]
    assert report["latency"]["llm_turn_s"] == [1, 10]
    assert report["latency"]["measured_at"] is None
    assert report["latency_floor_ms"]["bars"] is None
    assert report["run"] == "python -m upwell bench"


def test_resolution_audit_refuses_an_edge_below_the_data_floor() -> None:
    audit = resolution_audit(
        signal_half_life_s="40s",
        holding_period_s="1d",
        data_granularity_s="1min",
        execution_latency_s="5ms",
    )
    assert audit["required_s"] == pytest.approx(40.0 / 3.0)
    assert audit["available_s"] == pytest.approx(60.0)
    assert audit["binding"] == "data"
    assert audit["verdict"] == "impossible"
    assert audit["refused"] is True
    assert audit["proceed"] is False
    assert "cannot evaluate this" in audit["citation"]
    assert "(limits.data)" in audit["citation"]

    refusal = refuse(audit)
    assert refusal["refused"] is True
    assert refusal["code"] == "resolution"
    assert refusal["citation"] == audit["citation"]
    assert refusal["verdict"] == "impossible"


def test_resolution_audit_respects_cost_floor_and_returns_borderline_or_feasible() -> None:
    cost_bound = resolution_audit(
        holding_period_s="1d",
        data_granularity_s="1min",
        execution_latency_s="5ms",
        cost_floor_resolution_s="5d",
    )
    assert cost_bound["binding"] == "cost_floor"
    assert cost_bound["available_s"] == pytest.approx(5 * 86400.0)
    assert cost_bound["verdict"] == "impossible"
    assert "(limits.cost_floor)" in cost_bound["citation"]

    borderline = resolution_audit(
        holding_period_s="3d",
        data_granularity_s="1d",
        execution_latency_s="5ms",
    )
    assert borderline["verdict"] == "borderline"
    assert borderline["refused"] is False
    assert borderline["proceed"] is False
    assert "sensitivity study" in borderline["reason"]

    feasible = resolution_audit(
        holding_period_s="30d",
        data_granularity_s="1d",
        execution_latency_s="5ms",
    )
    assert feasible["verdict"] == "feasible"
    assert feasible["proceed"] is True
    assert feasible["refused"] is False
    not_refused = refuse(feasible)
    assert not_refused["refused"] is False


def test_refuse_accepts_codes_and_free_text_with_citations(tmp_path: Path) -> None:
    hft = refuse("hft_class", root=tmp_path)
    assert hft["refused"] is True
    assert "HFT" in hft["reason"] or "HFT" in hft["citation"]
    assert "(limits.refuses[hft_class])" in hft["citation"]

    custom = refuse("sample has only 12 trades", root=tmp_path)
    assert custom["refused"] is True
    assert "12 trades" in custom["citation"]
    assert "limits" in custom["citation"]

    with pytest.raises(ValueError, match="safety_factor"):
        resolution_audit(
            holding_period_s="1d",
            data_granularity_s="1d",
            safety_factor=0.0,
        )


def test_bench_measures_and_persists_the_floor(tmp_path: Path) -> None:
    measured = bench(tmp_path)
    assert measured["bars_ms"] >= 0
    assert measured["backtest_ms"] >= 0
    assert measured["rows"] > 0
    assert len(measured["equity_sha256"]) == 64
    assert measured["hot_path"] in {"rolling_mean_std", "vector_backtest"}
    assert measured["numpy_ms"] > 0
    assert measured["python_ms"] > measured["numpy_ms"]
    assert measured["n"] >= 100_000
    assert len(measured["checksum"]) == 64
    assert measured["machine"]["python"]
    assert measured["kernel_bench_artifact"].startswith("art_")
    if measured["rust_ms"] is not None:
        assert measured["rust_ms"] > 0
        assert measured["speedup"] is not None and measured["speedup"] > 0
    assert (tmp_path / "runs" / "bench.json").exists()
    index_path = tmp_path / "runs" / measured["run_id"] / "artifacts" / "index.jsonl"
    record = json.loads(index_path.read_text(encoding="utf-8").splitlines()[-1])
    artifact = json.loads((tmp_path / record["path"]).read_text(encoding="utf-8"))
    assert artifact["numpy_ms"] == measured["numpy_ms"]
    assert artifact["rust_ms"] == measured["rust_ms"]
    report = limits_report(tmp_path)
    assert report["measured"] is True
    assert report["bench"]["run_id"] == measured["run_id"]
    assert report["kernel"]["numpy_ms"] == measured["numpy_ms"]
    assert report["latency"]["measured_at"] == measured["measured_at"]
    assert report["latency_floor_ms"]["backtest"] == measured["backtest_ms"]
    assert report["run"] is None
