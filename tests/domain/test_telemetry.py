"""Telemetry registry, attribution rollups, exports, custom metrics and ledger reconciliation."""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from upwell.domain import telemetry as T
from upwell.domain.core.clock import FixedClock
from upwell.domain.core.errors import ConfigError
from upwell.domain.core.ledger import Ledger

CLOCK = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


def test_registry_covers_all_eleven_namespaces_with_declared_shape() -> None:
    expected = {
        "quant",
        "run",
        "agent",
        "model",
        "tool",
        "mcp",
        "data",
        "retrieval",
        "panel",
        "flow",
        "cache",
    }
    assert set(T.NAMESPACES) == expected
    assert len(T.NAMESPACES) == 11
    declared = T.declared_metrics()
    for namespace in T.NAMESPACES:
        names = [name for name in declared if name.startswith(f"{namespace}.")]
        assert names, f"no declared metrics for {namespace}"
    for spec in declared.values():
        assert set(spec) >= {"name", "kind", "unit", "scope", "source", "retention"}
        assert spec["kind"] in T.KINDS
        assert spec["scope"] in T.SCOPES
        assert spec["retention"] in T.RETENTIONS
        assert spec["unit"]


def test_unknown_namespace_and_unknown_metric_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="namespace"):
        T.declare("bogus.metric", kind="counter", unit="count", scope="run")
    with pytest.raises(ConfigError, match="registry"):
        T.Recorder(tmp_path, run_id="run_a", clock=CLOCK).record("custom.not_declared", 1)


def test_record_query_and_rollup_by_run_agent_node_and_call(tmp_path: Path) -> None:
    recorder = T.Recorder(tmp_path, run_id="run_a", clock=CLOCK)
    recorder.record(
        "run.cost_usd",
        0.04,
        agent_id="principal",
        node_id="plan",
        call_id="c1",
        tags={"model": "a"},
    )
    recorder.record("run.cost_usd", 0.02, agent_id="A3", node_id="backtest", call_id="c2")
    recorder.record("agent.context_used", 100, agent_id="principal", node_id="plan")
    recorder.record("agent.context_used", 150, agent_id="principal", node_id="plan")

    loaded = T.load_metrics(tmp_path)
    assert len(loaded) == 4
    assert loaded[0].unit == "usd"
    assert loaded[0].tags == {"model": "a"}

    principal = T.query(loaded, agent_id="principal")
    assert len(principal) == 3
    assert {point.name for point in principal} == {"run.cost_usd", "agent.context_used"}
    assert T.query(loaded, call_id="c2")[0].agent_id == "A3"
    assert len(T.query(loaded, node_id="backtest")) == 1
    assert len(T.query(loaded, namespace="run")) == 2
    assert len(recorder.query(name="run.cost_usd")) == 2

    by_agent = T.rollup(loaded, by="agent_id")
    assert by_agent["principal"]["run.cost_usd"] == pytest.approx(0.04)
    assert by_agent["A3"]["run.cost_usd"] == pytest.approx(0.02)
    # Gauges keep the latest value, counters sum.
    assert by_agent["principal"]["agent.context_used"] == 150

    by_node = T.rollup(loaded, by="node_id")
    assert by_node["plan"]["run.cost_usd"] == pytest.approx(0.04)
    assert by_node["backtest"]["run.cost_usd"] == pytest.approx(0.02)

    by_call = T.rollup(loaded, by="call_id")
    assert by_call["c1"]["run.cost_usd"] == pytest.approx(0.04)

    by_run_agent = T.rollup(loaded, by=("run_id", "agent_id"))
    assert by_run_agent[("run_a", "principal")]["run.cost_usd"] == pytest.approx(0.04)

    total = T.rollup(loaded, by="run_id")
    assert total["run_a"]["run.cost_usd"] == pytest.approx(0.06)


def test_wide_long_payload_and_exports(tmp_path: Path) -> None:
    recorder = T.Recorder(tmp_path, run_id="run_a", clock=CLOCK)
    recorder.record(
        "quant.sharpe",
        1.24,
        agent_id="principal",
        node_id="result",
        tags={"unit_test": True},
    )
    recorder.record("run.cost_usd", 0.041, call_id="c1")
    points = recorder.query()

    wide = T.wide_rows(points)
    assert wide[0]["run_id"] == "run_a"
    assert wide[0]["quant.sharpe"] == pytest.approx(1.24)
    assert wide[0]["run.cost_usd"] == pytest.approx(0.041)

    payload = T.to_payload(points, run_id="run_a")
    assert payload["schema"] == "upwell.metrics.v1"
    assert payload["kind"] == "metrics"
    assert len(payload["long"]) == 2
    assert payload["wide"][0]["run_id"] == "run_a"
    assert len(T.payload_sha256(payload)) == 64
    assert T.payload_sha256(payload) == T.payload_sha256(T.to_payload(points, run_id="run_a"))

    jsonl = T.export(points, "jsonl")
    rows = [json.loads(line) for line in jsonl.splitlines()]
    assert len(rows) == 2
    assert rows[0]["run_id"] == "run_a"

    csv_text = T.export(points, "csv")
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed) == 2
    assert set(parsed[0]) == {
        "run_id",
        "ts",
        "name",
        "value",
        "unit",
        "agent_id",
        "node_id",
        "call_id",
        "tags",
    }

    prometheus = T.export(points, "prometheus", path=tmp_path / "metrics.prom")
    assert "# TYPE quant_sharpe gauge" in prometheus
    assert "# TYPE run_cost_usd counter" in prometheus
    assert (
        'quant_sharpe{run_id="run_a",agent_id="principal",node_id="result",unit_test="True"} 1.24'
        in prometheus
    )
    assert (tmp_path / "metrics.prom").read_text(encoding="utf-8") == prometheus
    with pytest.raises(ConfigError, match="export format"):
        T.export(points, "xml")


def test_custom_metric_registration_and_failure_isolation(tmp_path: Path) -> None:
    ratio_name = "custom.test_gross_to_net_ratio"
    boom_name = "custom.test_boom"
    for name in (ratio_name, boom_name):
        T.unregister(name)
    try:

        @T.register(ratio_name, kind="gauge", unit="ratio", scope="run")
        def gross_to_net(result, run):
            return result["gross"] / result["net"]

        @T.register(boom_name, kind="gauge", unit="ratio", scope="run")
        def boom(result, run):
            raise RuntimeError("custom metric failed")

        manifest = T.custom_manifest()
        by_name = {row["name"]: row for row in manifest}
        assert ratio_name in by_name and boom_name in by_name
        assert len(by_name[ratio_name]["sha256"]) == 64
        assert T.custom_manifest() == manifest

        recorder = T.Recorder(tmp_path, run_id="run_a", clock=CLOCK)
        outcome = T.evaluate_custom(
            {"gross": 10.0, "net": 4.0},
            SimpleNamespace(run_id="run_a"),
            recorder=recorder,
        )
        assert outcome["values"][ratio_name] == pytest.approx(2.5)
        assert outcome["values"][boom_name] is None
        assert outcome["error_count"] == 1
        assert outcome["errors"][0]["name"] == boom_name
        assert "custom metric failed" in outcome["errors"][0]["message"]

        points = {point.name: point for point in recorder.query()}
        assert points[boom_name].value is None
        assert points["custom.errors"].value == 1
        assert points[ratio_name].tags["custom"] is True
    finally:
        T.unregister(ratio_name)
        T.unregister(boom_name)


def test_record_result_uses_declared_quant_metrics(tmp_path: Path) -> None:
    T.unregister("custom.test_result_extra")
    try:

        @T.register("custom.test_result_extra", kind="gauge", unit="ratio", scope="run")
        def extra(result, run):
            return 0.5

        recorder = T.Recorder(tmp_path, run_id="run_a", clock=CLOCK)
        result = SimpleNamespace(run_id="run_a", metrics={"sharpe": 1.1, "dsr": 0.8, "unknown": 9})
        outcome = T.record_result(result, SimpleNamespace(run_id="run_a"), recorder)
        assert set(outcome["recorded"]) == {"quant.sharpe", "quant.dsr"}
        assert recorder.query(name="quant.unknown") == []
        assert recorder.query(name="custom.test_result_extra")[0].value == 0.5
    finally:
        T.unregister("custom.test_result_extra")


def _seed_ledger(root: Path) -> Ledger:
    clock = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
    ledger = Ledger(root, clock=clock)
    first = ledger.start(task="momentum", run_id="run_aaaa")
    ledger.finish(
        first,
        status="ok",
        spend_usd=0.041,
        calls=3,
        artifacts=["art_1", "art_2"],
        tokens={"in": 1200, "out": 300},
    )
    second = ledger.start(task="backtest", run_id="run_bbbb")
    ledger.finish(
        second,
        status="error",
        spend_usd=0.019,
        calls=2,
        artifacts=["art_3"],
        tokens={"in": 800, "out": 200},
    )
    return ledger


def _record_run_spend(root: Path) -> None:
    clock = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
    for run_id, spend, tokens_in, tokens_out, artifacts in (
        ("run_aaaa", 0.041, 1200, 300, 2),
        ("run_bbbb", 0.019, 800, 200, 1),
    ):
        recorder = T.Recorder(root, run_id=run_id, clock=clock)
        recorder.record("run.cost_usd", spend)
        recorder.record("run.tokens_in", tokens_in)
        recorder.record("run.tokens_out", tokens_out)
        recorder.record("run.artifacts", artifacts)
        recorder.record("run.tool_calls", 3 if run_id == "run_aaaa" else 2)


def test_spend_and_tokens_reconcile_to_the_cent_with_the_ledger(tmp_path: Path) -> None:
    _seed_ledger(tmp_path)
    _record_run_spend(tmp_path)
    report = T.reconcile_ledger(tmp_path)
    assert report["reconciled"] is True
    assert report["spend_usd"]["reconciled_to_cent"] is True
    assert report["spend_usd"]["telemetry"] == pytest.approx(0.06)
    assert report["spend_usd"]["ledger"] == pytest.approx(0.06)
    assert report["spend_usd"]["delta"] == 0.0
    assert report["tokens"]["telemetry"] == 2500
    assert report["tokens"]["ledger"] == 2500
    assert report["tokens"]["delta"] == 0

    # A one-cent discrepancy must be caught, not hidden by float tolerance.
    points = T.load_metrics(tmp_path)
    extra = T.MetricPoint(
        run_id="run_aaaa",
        ts=CLOCK.iso(),
        name="run.cost_usd",
        value=0.01,
        unit="usd",
    )
    mismatch = T.reconcile_ledger(tmp_path, records=[*points, extra])
    assert mismatch["reconciled"] is False
    assert mismatch["spend_usd"]["delta"] == pytest.approx(0.01)
    assert mismatch["spend_usd"]["reconciled_to_cent"] is False

    stats = T.stats_report(tmp_path)
    assert stats["schema"] == "upwell.metrics.v1"
    assert stats["reconciliation"]["reconciled"] is True
    assert stats["summary"]["runs"] == 2
    assert stats["summary"]["tokens"] == 2500
    assert set(stats["rollup"]) == {"run_aaaa", "run_bbbb"}


def test_sync_ledger_writes_idempotent_run_metrics(tmp_path: Path) -> None:
    ledger = _seed_ledger(tmp_path)
    records = T.sync_ledger(tmp_path, ledger=ledger)
    assert {point.run_id for point in records} == {"run_aaaa", "run_bbbb"}
    assert T.sync_ledger(tmp_path, ledger=ledger) == records
    report = T.reconcile_ledger(tmp_path, runs=ledger.list())
    assert report["reconciled"] is True
    assert report["spend_usd"]["delta"] == 0.0
    assert report["tokens"]["delta"] == 0
