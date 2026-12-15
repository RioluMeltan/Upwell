from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from upwell.domain.flows import (
    FlowEngine,
    FlowGraph,
    FlowValidationError,
    compile_from_run,
    list_flows,
    save_flow,
    validate_flow,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def test_graph_hash_is_stable_and_moves_when_graph_changes() -> None:
    first = {
        "schema": "upwell.flow.v1",
        "name": "nightly",
        "version": "1.2.0",
        "seed": 8123,
        "budget": {"cost_usd": 0.25, "wall_s": 900},
        "nodes": [
            {
                "id": "bars_eq",
                "type": "tool",
                "tool": "bars",
                "params": {"symbols": ["SPY"], "as_of": "$run.as_of"},
            },
            {
                "id": "gate",
                "type": "gate",
                "input": "bars_eq",
                "assert": {"metric": "data.freshness_s", "op": "<=", "value": 900},
            },
        ],
        "edges": [["bars_eq", "gate"]],
    }
    reordered = {
        "edges": [["bars_eq", "gate"]],
        "nodes": [
            {
                "params": {"as_of": "$run.as_of", "symbols": ["SPY"]},
                "tool": "bars",
                "type": "tool",
                "id": "bars_eq",
            },
            {
                "assert": {"value": 900, "op": "<=", "metric": "data.freshness_s"},
                "input": "bars_eq",
                "type": "gate",
                "id": "gate",
            },
        ],
        "budget": {"wall_s": 900, "cost_usd": 0.25},
        "seed": 8123,
        "version": "1.2.0",
        "name": "nightly",
        "schema": "upwell.flow.v1",
    }
    left = FlowGraph.from_dict(first)
    right = FlowGraph.from_dict(reordered)
    assert left.graph_hash == right.graph_hash
    assert len(left.graph_hash) == 64

    edited = {**first, "seed": 9999}
    assert FlowGraph.from_dict(edited).graph_hash != left.graph_hash


def test_validate_catches_bad_bindings_and_cycles() -> None:
    bad_binding = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "broken-binding",
            "nodes": [
                {
                    "id": "bt",
                    "type": "tool",
                    "tool": "backtest",
                    "params": {"data": "$nodes.missing.artifact", "costs": "$secret.costs"},
                }
            ],
        }
    )
    issues = validate_flow(bad_binding)
    assert any("unknown node 'missing'" in issue for issue in issues)
    assert any("unknown binding '$secret.costs'" in issue for issue in issues)

    cycle = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "cycle",
            "nodes": [
                {"id": "a", "type": "tool", "tool": "bars", "params": {}},
                {"id": "b", "type": "tool", "tool": "bars", "params": {}},
            ],
            "edges": [["a", "b"], ["b", "a"]],
        }
    )
    cycle_issues = validate_flow(cycle)
    assert any("cycle" in issue for issue in cycle_issues)

    no_budget = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "agent-budget",
            "nodes": [
                {"id": "ask", "type": "agent", "goal": "do a thing", "skill": "split-hygiene"}
            ],
        }
    )
    budget_issues = validate_flow(no_budget)
    assert any("cost_usd and wall_s" in issue for issue in budget_issues)

    unknown_tool = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "tool-check",
            "nodes": [{"id": "n", "type": "tool", "tool": "news", "params": {}}],
        }
    )
    assert any(
        "tools.enabled" in issue for issue in validate_flow(unknown_tool, enabled_tools=["bars"])
    )


def test_deterministic_tool_flow_runs_headless() -> None:
    bars_sha = _sha("bars")
    calls: list[str] = []

    def bars(**kwargs: Any) -> dict[str, Any]:
        calls.append("bars")
        assert kwargs["as_of"] == "2024-12-31T21:00:00Z"
        return {
            "id": "art_bars",
            "kind": "table",
            "sha256": bars_sha,
            "metrics": {"data.freshness_s": 120.0},
        }

    def backtest(**kwargs: Any) -> dict[str, Any]:
        calls.append("backtest")
        assert kwargs["data"] == "art_bars"
        assert kwargs["costs"] == {"commission_bps": 0.5}
        metrics = {"sharpe": 1.24, "cost_drag_ann": -0.02, "n_trials": 1}
        return {
            "result": {"metrics": metrics},
            "result_artifact": {"id": "art_res", "sha256": _sha("result")},
        }

    flow = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "nightly-momentum",
            "version": "1.2.0",
            "seed": 8123,
            "budget": {"cost_usd": 0.25, "wall_s": 900},
            "nodes": [
                {
                    "id": "bars_eq",
                    "type": "tool",
                    "tool": "bars",
                    "params": {"symbols": ["SPY"], "as_of": "$run.as_of"},
                },
                {
                    "id": "gate_fresh",
                    "type": "gate",
                    "input": "bars_eq",
                    "assert": {"metric": "data.freshness_s", "op": "<=", "value": 900},
                },
                {
                    "id": "bt",
                    "type": "tool",
                    "tool": "backtest",
                    "params": {
                        "data": "$nodes.bars_eq.artifact",
                        "costs": "$config.costs",
                    },
                },
                {"id": "out", "type": "output", "exports": ["bt"]},
            ],
            "edges": [
                ["bars_eq", "gate_fresh"],
                ["gate_fresh", "bt"],
                ["bt", "out"],
            ],
        }
    )
    assert flow.validate() == []
    engine = FlowEngine(
        tools={"bars": bars, "backtest": backtest},
        config={"costs": {"commission_bps": 0.5}},
        run_context={"as_of": "2024-12-31T21:00:00Z"},
    )
    run = engine.run(flow)
    assert run.status == "ok", run.error
    assert calls == ["bars", "backtest"]
    assert run.nodes["gate_fresh"].status == "ok"
    assert run.nodes["gate_fresh"].value["passed"] is True
    assert run.metrics["sharpe"] == 1.24
    assert run.outputs["bt"] == "art_res"
    assert "art_bars" in run.artifacts
    kinds = [event["kind"] for event in run.events]
    assert kinds.count("node.start") == 4
    assert kinds.count("node.end") == 4
    assert all(event["run_id"] == run.run_id for event in run.events)

    # No LLM or framework object was needed; the same inputs match exactly.
    second = engine.run(flow, run_id="run_second")
    assert second.metrics == run.metrics
    assert second.outputs == run.outputs
    assert second.graph_hash == run.graph_hash


def test_gate_failure_and_budget_stop_at_node_boundaries() -> None:
    calls: list[str] = []

    def bars(**kwargs: Any) -> dict[str, Any]:
        calls.append("bars")
        return {"id": "art_bars", "sha256": _sha("bars"), "metrics": {"data.freshness_s": 5000}}

    def backtest(**kwargs: Any) -> dict[str, Any]:
        calls.append("backtest")
        return {"result": {"metrics": {"sharpe": 2.0}}}

    failing = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "gate-stops",
            "nodes": [
                {"id": "b", "type": "tool", "tool": "bars", "params": {}},
                {
                    "id": "g",
                    "type": "gate",
                    "input": "b",
                    "assert": {"metric": "data.freshness_s", "op": "<=", "value": 900},
                },
                {
                    "id": "bt",
                    "type": "tool",
                    "tool": "backtest",
                    "params": {"data": "$nodes.b.artifact"},
                },
            ],
            "edges": [["b", "g"], ["g", "bt"]],
        }
    )
    run = FlowEngine(tools={"bars": bars, "backtest": backtest}).run(failing)
    assert run.status == "failed"
    assert run.nodes["g"].status == "failed"
    assert "bt" not in run.nodes
    assert calls == ["bars"]

    def spendy(**kwargs: Any) -> dict[str, Any]:
        calls.append("spendy")
        return {"ok": True, "cost_usd": 0.2}

    budget_flow = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "budget",
            "budget": {"cost_usd": 0.1, "wall_s": 10},
            "nodes": [
                {"id": "one", "type": "tool", "tool": "spendy", "params": {}},
                {"id": "two", "type": "tool", "tool": "spendy", "params": {}},
            ],
            "edges": [["one", "two"]],
        }
    )
    calls.clear()
    budget_run = FlowEngine(tools={"spendy": spendy}).run(budget_flow)
    assert budget_run.status == "budget_exceeded"
    assert calls == ["spendy"]
    assert "one" in budget_run.nodes
    assert "two" not in budget_run.nodes


def test_compile_from_run_reproduces_metrics_and_result_hashes() -> None:
    bar_sha = _sha("bars-content")
    eq_sha = _sha("equity-content")
    trades_sha = _sha("trades-content")
    positions_sha = _sha("positions-content")
    result_sha = _sha("result-content")
    metrics = {
        "sharpe": 1.24,
        "max_dd": -0.184,
        "cost_drag_ann": -0.021,
        "n_trials": 1,
        "psr": 0.91,
    }

    def bars(**kwargs: Any) -> dict[str, Any]:
        return {
            "id": "art_bars",
            "kind": "table",
            "sha256": bar_sha,
            "metrics": {"data.freshness_s": 120.0},
        }

    def backtest(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["data"] == "art_bars"
        assert kwargs["params"] == {"lookback": 20}
        return {
            "result": {
                "schema": "upwell.result.v1",
                "equity": "art_eq",
                "trades": "art_tr",
                "positions": "art_pos",
                "metrics": metrics,
            },
            "result_artifact": {"id": "art_res", "sha256": result_sha},
            "artifacts": {
                "equity": {"id": "art_eq", "sha256": eq_sha},
                "trades": {"id": "art_tr", "sha256": trades_sha},
                "positions": {"id": "art_pos", "sha256": positions_sha},
            },
        }

    recorded_run = {
        "run_id": "run_91ab",
        "task": "overnight momentum",
        "steps": [
            {
                "tool": "bars",
                "args": {
                    "symbols": ["SPY"],
                    "start": "2024-01-01",
                    "end": "2024-01-31",
                    "as_of": "2024-12-31T21:00:00Z",
                },
                "sha256": bar_sha,
            },
            {
                "tool": "backtest",
                "args": {
                    "data": "$previous",
                    "strategy": "momentum",
                    "params": {"lookback": 20},
                },
                "outputs": {
                    "equity": eq_sha,
                    "trades": trades_sha,
                    "positions": positions_sha,
                },
                "metrics": metrics,
                "result_sha256": result_sha,
            },
        ],
    }
    compiled = compile_from_run(
        recorded_run,
        tools={"bars": bars, "backtest": backtest},
    )
    assert compiled.verified is True, compiled.verification.mismatches
    assert compiled.draft is False
    assert compiled.verification.ok is True
    assert compiled.verification.metrics_match is True
    assert compiled.verification.artifact_hashes_match is True
    assert compiled.flow.validate() == []
    assert compiled.flow.nodes[0].get("params", {}).get("as_of") == "$run.as_of"
    assert compiled.flow.nodes[1].get("params", {}).get("data") == "$nodes.bars_1.artifact"
    assert compiled.flow.metadata["source_run"] == "run_91ab"
    assert compiled.flow.metadata["verified"] is True

    tampered = {
        **recorded_run,
        "steps": [
            recorded_run["steps"][0],
            {
                **recorded_run["steps"][1],
                "outputs": {
                    "equity": _sha("different-equity"),
                    "trades": trades_sha,
                    "positions": positions_sha,
                },
            },
        ],
    }
    failed = compile_from_run(tampered, tools={"bars": bars, "backtest": backtest})
    assert failed.verified is False
    assert failed.draft is True
    assert any("equity" in mismatch for mismatch in failed.verification.mismatches)


def test_save_and_list_flow_validates_first(tmp_path: Path) -> None:
    flow = {
        "schema": "upwell.flow.v1",
        "name": "saved-flow",
        "version": "1.0.0",
        "nodes": [{"id": "bars", "type": "tool", "tool": "bars", "params": {}}],
    }
    path = save_flow(flow, tmp_path, enabled_tools=["bars"])
    assert path.exists()
    rows = list_flows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["name"] == "saved-flow"
    assert rows[0]["graph_hash"] == FlowGraph.from_dict(flow).graph_hash
    assert rows[0]["valid"] is True

    bad = {
        "schema": "upwell.flow.v1",
        "name": "bad-flow",
        "nodes": [{"id": "x", "type": "tool", "tool": "bars", "params": {"a": "$nope.a"}}],
    }
    try:
        save_flow(bad, tmp_path)
    except FlowValidationError as exc:
        assert any("unknown binding" in issue for issue in exc.issues)
    else:  # pragma: no cover
        raise AssertionError("invalid flow was saved")


def test_map_reduce_loop_branch_human_and_subflow_run_headless() -> None:
    def fetch(symbol: str) -> dict[str, Any]:
        return {"symbol": symbol, "metrics": {"bars": 10}}

    def inc(value: Any = None) -> dict[str, Any]:
        if isinstance(value, dict):
            current = int(value.get("value", 0))
        elif isinstance(value, int):
            current = value
        else:
            current = 0
        return {"value": current + 1, "metrics": {"n": current + 1}}

    subgraph = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "child",
            "nodes": [
                {"id": "marker", "type": "tool", "tool": "inc", "params": {"value": 5}},
                {"id": "child_out", "type": "output", "exports": ["marker"]},
            ],
            "edges": [["marker", "child_out"]],
        }
    )
    flow = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "features",
            "budget": {"cost_usd": 1.0, "wall_s": 30},
            "nodes": [
                {
                    "id": "fan",
                    "type": "map",
                    "over": ["A", "B"],
                    "max_parallel": 2,
                    "tool": "fetch",
                    "params": {"symbol": "$item"},
                },
                {
                    "id": "merged",
                    "type": "reduce",
                    "input": "fan",
                    "mode": "concat",
                },
                {
                    "id": "loop_node",
                    "type": "loop",
                    "max_iter": 5,
                    "tool": "inc",
                    "params": {"value": "$loop.prev"},
                    "init": 0,
                    "until": {"metric": "n", "op": ">=", "value": 3},
                },
                {
                    "id": "choice",
                    "type": "branch",
                    "input": "loop_node",
                    "metric": "n",
                    "op": ">",
                    "value": 1,
                },
                {
                    "id": "sub",
                    "type": "subflow",
                    "graph": subgraph.to_dict(),
                },
                {"id": "approve", "type": "human", "prompt": "ship it?"},
                {
                    "id": "done",
                    "type": "output",
                    "exports": ["merged", "loop_node", "sub", "approve"],
                },
            ],
            "edges": [
                ["fan", "merged"],
                ["merged", "loop_node"],
                ["loop_node", "choice"],
                ["choice", "sub", "true"],
                ["sub", "approve"],
                ["approve", "done"],
            ],
        }
    )
    engine = FlowEngine(
        tools={"fetch": fetch, "inc": inc},
        config={},
        flows={"child": subgraph},
    )
    assert flow.validate() == []
    run = engine.run(flow, approvals={"approve": True})
    assert run.status == "ok", run.error
    assert run.nodes["fan"].value == [fetch(symbol="A"), fetch(symbol="B")]
    assert run.nodes["merged"].value == [fetch(symbol="A"), fetch(symbol="B")]
    assert run.nodes["loop_node"].value["value"] == 3
    assert run.nodes["loop_node"].outputs["iterations"] == 3
    assert run.nodes["choice"].outputs["port"] == "true"
    assert run.nodes["sub"].value["status"] == "ok"
    assert run.nodes["approve"].value == {"approved": True}
    assert run.nodes["done"].value["merged"] == [fetch(symbol="A"), fetch(symbol="B")]


def test_human_node_pauses_and_resumes_with_same_run_id() -> None:
    flow = FlowGraph.from_dict(
        {
            "schema": "upwell.flow.v1",
            "name": "approval",
            "nodes": [
                {"id": "check", "type": "human", "prompt": "approve?"},
                {"id": "out", "type": "output", "exports": ["check"]},
            ],
            "edges": [["check", "out"]],
        }
    )
    engine = FlowEngine(tools={})
    paused = engine.run(flow, run_id="run_human", approvals={})
    assert paused.status == "awaiting_input"
    assert paused.pending_node == "check"
    assert paused.run_id == "run_human"
    assert "out" not in paused.nodes

    resumed = engine.resume("run_human", approved=True)
    assert resumed.status == "ok"
    assert resumed.run_id == "run_human"
    assert resumed.nodes["check"].status == "ok"
    assert resumed.nodes["check"].value == {"approved": True}
    assert "out" in resumed.nodes
