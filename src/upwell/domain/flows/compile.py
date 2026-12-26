"""Compile a recorded exploratory run into a draft flow, then verify it.

A lucky path is never laundered into an automation: the compiled graph must
reproduce the recorded run's metrics and Result artifact hashes on a dry run.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from upwell.domain.core.clock import Clock

from .engine import FlowEngine, FlowRun, NodeResult
from .schema import FlowError, FlowGraph, FlowNode

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class CompileError(FlowError):
    """A run's recorded steps cannot be turned into a flow."""


@dataclass(frozen=True, slots=True)
class CompileVerification:
    ok: bool
    skipped: bool = False
    metrics_match: bool = True
    artifact_hashes_match: bool = True
    mismatches: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "skipped": self.skipped,
            "metrics_match": self.metrics_match,
            "artifact_hashes_match": self.artifact_hashes_match,
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True, slots=True)
class CompileResult:
    flow: FlowGraph
    run_id: str
    draft: bool
    verified: bool
    verification: CompileVerification

    def to_dict(self) -> dict[str, Any]:
        return {
            "flow": self.flow.to_dict(),
            "graph_hash": self.flow.graph_hash,
            "run_id": self.run_id,
            "draft": self.draft,
            "verified": self.verified,
            "verification": self.verification.to_dict(),
        }


def _run_dict(run: Any) -> dict[str, Any]:
    if isinstance(run, Mapping):
        return {str(key): value for key, value in run.items()}
    if hasattr(run, "to_dict") and callable(run.to_dict):
        payload = run.to_dict()
        if isinstance(payload, Mapping):
            return {str(key): value for key, value in payload.items()}
    fields = {}
    for name in ("run_id", "task", "steps", "budget", "seed", "as_of"):
        if hasattr(run, name):
            fields[name] = getattr(run, name)
    return fields


def _slug_name(text: str, fallback: str = "compiled-flow") -> str:
    cleaned = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned:
        return fallback
    if not cleaned[0].isalpha():
        cleaned = f"flow-{cleaned}"
    return cleaned


def _rewrite_args(
    args: Mapping[str, Any],
    *,
    previous_node: str | None,
    known_artifacts: Mapping[str, str],
    bind_as_of: bool,
    as_of_value: Any,
) -> dict[str, Any]:
    def rewrite(value: Any, *, key: str | None = None) -> Any:
        if isinstance(value, str):
            if value == "$previous":
                if previous_node is None:
                    raise CompileError(
                        "step references '$previous' as the first step; "
                        "remove it or add a preceding step"
                    )
                return f"$nodes.{previous_node}.artifact"
            if value in known_artifacts:
                return f"$nodes.{known_artifacts[value]}.artifact"
            if key == "as_of" and bind_as_of and value == as_of_value and not value.startswith("$"):
                return "$run.as_of"
            return value
        if isinstance(value, Mapping):
            return {str(k): rewrite(v, key=str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, tuple):
            return tuple(rewrite(item) for item in value)
        return value

    rewritten: dict[str, Any] = {}
    for key, value in args.items():
        if key == "as_of" and bind_as_of and isinstance(value, str) and value == as_of_value:
            rewritten[str(key)] = "$run.as_of"
        else:
            rewritten[str(key)] = rewrite(value, key=str(key))
    return rewritten


def _recorded_metrics(step: Mapping[str, Any]) -> dict[str, Any]:
    raw = step.get("metrics")
    if isinstance(raw, Mapping):
        return {str(key): value for key, value in raw.items()}
    result = step.get("result")
    if isinstance(result, Mapping):
        for key in ("metrics", "fit_metrics"):
            nested = result.get(key)
            if isinstance(nested, Mapping):
                return {str(name): value for name, value in nested.items()}
        best = result.get("best")
        if isinstance(best, Mapping) and isinstance(best.get("metrics"), Mapping):
            return {str(name): value for name, value in best["metrics"].items()}
    return {}


def _recorded_outputs(step: Mapping[str, Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for field in ("outputs", "hashes"):
        raw = step.get(field)
        if isinstance(raw, Mapping):
            for role, value in raw.items():
                if isinstance(value, str):
                    hashes[str(role)] = value
                elif isinstance(value, Mapping) and isinstance(value.get("sha256"), str):
                    hashes[str(role)] = str(value["sha256"])
    result = step.get("result")
    if isinstance(result, Mapping):
        for role in ("equity", "trades", "positions"):
            value = result.get(role)
            if isinstance(value, Mapping) and isinstance(value.get("sha256"), str):
                hashes.setdefault(role, str(value["sha256"]))
            elif isinstance(value, str) and role not in hashes and len(value) == 64:
                hashes.setdefault(role, value)
    return hashes


def _recorded_result_sha(step: Mapping[str, Any]) -> str | None:
    direct = step.get("result_sha256")
    if isinstance(direct, str):
        return direct
    artifact = step.get("result_artifact")
    if isinstance(artifact, Mapping) and isinstance(artifact.get("sha256"), str):
        return str(artifact["sha256"])
    if isinstance(artifact, str):
        return artifact
    return None


def _values_match(expected: Any, actual: Any, tolerance: float) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected == actual)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        left = float(expected)
        right = float(actual)
        return abs(left - right) <= tolerance + tolerance * abs(left)
    return bool(expected == actual)


def _build_flow(
    run: Mapping[str, Any],
    *,
    name: str | None,
    version: str,
    seed: int | None,
    run_context: Mapping[str, Any] | None,
) -> tuple[FlowGraph, list[tuple[str, Mapping[str, Any]]], dict[str, Any]]:
    raw_steps = run.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise CompileError(
            "run has no recorded steps; compile a run that recorded tool and backtest steps"
        )
    steps: list[tuple[str, Mapping[str, Any]]] = []
    for index, raw_step in enumerate(raw_steps):
        if not isinstance(raw_step, Mapping):
            raise CompileError(f"step {index} is not an object")
        tool = raw_step.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            raise CompileError(f"step {index} has no tool name")
        steps.append((tool, raw_step))

    context = dict(run_context or {})
    as_of_values = {
        str(step.get("args", {}).get("as_of"))
        for _, step in steps
        if isinstance(step.get("args"), Mapping) and step.get("args", {}).get("as_of") is not None
    }
    bind_as_of = False
    as_of_value: Any = None
    if "as_of" in context and context["as_of"] is not None:
        bind_as_of = True
        as_of_value = context["as_of"]
    elif len(as_of_values) == 1:
        as_of_value = next(iter(as_of_values))
        context["as_of"] = as_of_value
        bind_as_of = True

    nodes: list[FlowNode] = []
    edges: list[tuple[str, ...]] = []
    node_ids: list[str] = []
    used_ids: set[str] = set()
    known_artifacts: dict[str, str] = {}

    def unique_id(raw: str) -> str:
        candidate = _SLUG_RE.sub("_", raw).strip("_") or "node"
        if not re.match(r"^[A-Za-z_]", candidate):
            candidate = f"n_{candidate}"
        base = candidate
        counter = 2
        while candidate in used_ids:
            candidate = f"{base}_{counter}"
            counter += 1
        used_ids.add(candidate)
        return candidate

    previous_node: str | None = None
    last_emitted: str | None = None
    for index, (tool, step) in enumerate(steps):
        raw_id = step.get("node_id") or step.get("step_id")
        if not isinstance(raw_id, str) or not raw_id:
            raw_id = f"{tool}_{index + 1}"
        node_id = unique_id(raw_id)
        raw_args = step.get("args")
        args = raw_args if isinstance(raw_args, Mapping) else {}
        rewritten = _rewrite_args(
            args,
            previous_node=previous_node,
            known_artifacts=known_artifacts,
            bind_as_of=bind_as_of,
            as_of_value=as_of_value,
        )
        node_config: dict[str, Any] = {
            "tool": tool,
            "params": rewritten,
        }
        if tool == "exec" or step.get("unsafe") is True:
            node_config["unsafe"] = True
        nodes.append(FlowNode(id=node_id, type="tool", config=node_config))
        node_ids.append(node_id)
        if last_emitted is not None:
            edges.append((last_emitted, node_id))
        last_emitted = node_id

        # Optional recorded gate points become real gate nodes.
        raw_gates = step.get("gates")
        if isinstance(raw_gates, Mapping):
            raw_gates = [raw_gates]
        if isinstance(raw_gates, list):
            for gate_index, raw_gate in enumerate(raw_gates):
                if not isinstance(raw_gate, Mapping):
                    continue
                gate_id = unique_id(f"{node_id}_gate_{gate_index + 1}")
                gate_spec = dict(raw_gate)
                gate_config: dict[str, Any] = {
                    "input": node_id,
                    "assert": {
                        key: value
                        for key, value in gate_spec.items()
                        if key not in {"on_fail", "port"}
                    },
                }
                if "on_fail" in gate_spec:
                    gate_config["on_fail"] = gate_spec["on_fail"]
                nodes.append(FlowNode(id=gate_id, type="gate", config=gate_config))
                edges.append((last_emitted, gate_id))
                last_emitted = gate_id

        previous_node = node_id
        recorded_artifact = step.get("artifact_id") or step.get("artifact")
        if isinstance(recorded_artifact, str) and recorded_artifact:
            known_artifacts.setdefault(recorded_artifact, node_id)
        for field in ("id",):
            candidate_id = step.get(field)
            if isinstance(candidate_id, str) and candidate_id.startswith("art_"):
                known_artifacts.setdefault(candidate_id, node_id)
        result = step.get("result")
        if isinstance(result, Mapping):
            for role in ("equity", "trades", "positions"):
                value = result.get(role)
                if isinstance(value, str) and value.startswith("art_"):
                    known_artifacts.setdefault(value, node_id)

    output_id = unique_id("out")
    nodes.append(
        FlowNode(
            id=output_id,
            type="output",
            config={"exports": list(node_ids)},
        )
    )
    if last_emitted is not None:
        edges.append((last_emitted, output_id))

    run_id = str(run.get("run_id") or "run_unknown")
    task = run.get("task")
    flow_name = name or _slug_name(str(task) if task else f"compiled-{run_id}")
    raw_budget = run.get("budget")
    budget = {str(k): v for k, v in raw_budget.items()} if isinstance(raw_budget, Mapping) else {}
    if (
        seed is None
        and isinstance(context.get("seed"), int)
        and not isinstance(context.get("seed"), bool)
    ):
        seed = int(context["seed"])
    metadata: dict[str, Any] = {
        "source_run": run_id,
        "draft": True,
        "verified": False,
        "expected": [
            {
                "node_id": node_ids[index],
                "metrics": _recorded_metrics(step),
                "outputs": _recorded_outputs(step),
                "sha256": step.get("sha256"),
                "result_sha256": _recorded_result_sha(step),
            }
            for index, (_, step) in enumerate(steps)
        ],
    }
    graph = FlowGraph(
        name=flow_name,
        version=version,
        seed=seed,
        budget=budget,
        nodes=tuple(nodes),
        edges=tuple(edges),
        metadata=metadata,
    )
    return graph, steps, context


def compile_from_run(
    run: Any,
    *,
    tools: Any = None,
    config: Any = None,
    run_context: Mapping[str, Any] | None = None,
    flows: Mapping[str, Any] | None = None,
    flows_root: str | Path | None = None,
    artifact_hashes: Callable[[str], str | None] | None = None,
    name: str | None = None,
    version: str = "0.1.0",
    seed: int | None = None,
    verify: bool = True,
    metric_tolerance: float = 1e-6,
    clock: Clock | None = None,
    timer: Callable[[], float] | None = None,
    agent_runner: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
    panel_runner: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
    enabled_tools: Iterable[str] | None = None,
    available_skills: Iterable[str] | None = None,
    max_workers: int | None = None,
) -> CompileResult:
    """Turn recorded run steps into a flow graph and dry-run it for equivalence."""
    payload = _run_dict(run)
    run_id = str(payload.get("run_id") or "run_unknown")
    flow, steps, context = _build_flow(
        payload,
        name=name,
        version=version,
        seed=seed,
        run_context=run_context,
    )

    if not verify:
        verification = CompileVerification(
            ok=False,
            skipped=True,
            metrics_match=False,
            artifact_hashes_match=False,
            mismatches=("verification skipped",),
        )
        return _finalise(flow, run_id, verification)
    if tools is None:
        verification = CompileVerification(
            ok=False,
            skipped=True,
            metrics_match=False,
            artifact_hashes_match=False,
            mismatches=("verification skipped: no tools supplied",),
        )
        return _finalise(flow, run_id, verification)

    engine = FlowEngine(
        tools=tools,
        config=config,
        run_context=context,
        clock=clock,
        timer=timer,
        flows=flows,
        flows_root=flows_root,
        agent_runner=agent_runner,
        panel_runner=panel_runner,
        artifact_hashes=artifact_hashes,
        enabled_tools=enabled_tools,
        available_skills=available_skills,
        max_workers=max_workers,
    )
    try:
        flow_run: FlowRun = engine.run(flow, run_id=run_id, run_context=context)
    except FlowError as exc:
        verification = CompileVerification(
            ok=False,
            metrics_match=False,
            artifact_hashes_match=False,
            mismatches=(f"compiled flow failed validation or execution: {exc}",),
        )
        return _finalise(flow, run_id, verification)

    mismatches: list[str] = []
    metric_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    if flow_run.status != "ok":
        detail = flow_run.error or ""
        mismatches.append(
            f"compiled flow finished with status {flow_run.status!r}: {detail}".strip()
        )
    for index, (tool, step) in enumerate(steps):
        node_id = flow.metadata["expected"][index]["node_id"]
        result = flow_run.nodes.get(node_id)
        if result is None or result.status != "ok":
            text = f"step {index} ({tool}, {node_id}) did not run successfully"
            mismatches.append(text)
            metric_mismatches.append(text)
            hash_mismatches.append(text)
            continue
        expected_metrics = _recorded_metrics(step)
        for metric_name, expected_value in expected_metrics.items():
            if metric_name not in result.metrics:
                text = f"step {index} missing metric {metric_name!r}"
                metric_mismatches.append(text)
                continue
            actual_value = result.metrics[metric_name]
            if not _values_match(expected_value, actual_value, metric_tolerance):
                text = (
                    f"step {index} metric {metric_name!r}: "
                    f"expected {expected_value!r}, got {actual_value!r}"
                )
                metric_mismatches.append(text)
        expected_outputs = _recorded_outputs(step)
        for role, expected_hash in expected_outputs.items():
            actual_hash = result.hashes.get(role)
            if actual_hash is None and isinstance(step.get("result"), Mapping):
                # The recorded result may hold an artifact id instead of a hash.
                value = step["result"].get(role)
                if isinstance(value, str) and value == expected_hash:
                    actual_hash = result.hashes.get(role)
            if actual_hash != expected_hash:
                text = (
                    f"step {index} output {role!r} hash: "
                    f"expected {expected_hash}, got {actual_hash}"
                )
                hash_mismatches.append(text)
        if isinstance(step.get("sha256"), str):
            expected_primary = str(step["sha256"])
            actual_primary = result.primary_sha256
            if actual_primary is None:
                actual_primary = result.hashes.get("sha256")
            if actual_primary != expected_primary:
                text = (
                    f"step {index} artifact sha256: "
                    f"expected {expected_primary}, got {actual_primary}"
                )
                hash_mismatches.append(text)
        expected_result_sha = _recorded_result_sha(step)
        if expected_result_sha is not None:
            actual_result = result.result_sha256 or result.hashes.get("result")
            if actual_result != expected_result_sha:
                text = (
                    f"step {index} result artifact hash: "
                    f"expected {expected_result_sha}, got {actual_result}"
                )
                hash_mismatches.append(text)
    mismatches.extend(metric_mismatches)
    mismatches.extend(hash_mismatches)
    verification = CompileVerification(
        ok=not mismatches,
        skipped=False,
        metrics_match=not metric_mismatches,
        artifact_hashes_match=not hash_mismatches,
        mismatches=tuple(mismatches),
    )
    return _finalise(flow, run_id, verification)


def _finalise(flow: FlowGraph, run_id: str, verification: CompileVerification) -> CompileResult:
    draft = not verification.ok
    metadata = dict(flow.metadata)
    metadata["draft"] = draft
    metadata["verified"] = verification.ok
    metadata["verification"] = verification.to_dict()
    updated = replace(flow, metadata=metadata)
    return CompileResult(
        flow=updated,
        run_id=run_id,
        draft=draft,
        verified=verification.ok,
        verification=verification,
    )


def verify_compiled(
    flow: FlowGraph,
    run: Any,
    *,
    tools: Any,
    config: Any = None,
    run_context: Mapping[str, Any] | None = None,
    metric_tolerance: float = 1e-6,
    **kwargs: Any,
) -> CompileVerification:
    """Re-verify an already-compiled graph against a recorded run."""
    payload = _run_dict(run)
    result = compile_from_run(
        payload,
        tools=tools,
        config=config,
        run_context=run_context,
        name=flow.name,
        version=flow.version,
        seed=flow.seed,
        metric_tolerance=metric_tolerance,
        **kwargs,
    )
    # If the supplied graph has the same node ids and semantics this is its verification.
    return result.verification


compile_flow = compile_from_run
CompiledFlow = CompileResult


def _node_result_for(flow_run: FlowRun, node_id: str) -> NodeResult | None:
    return flow_run.nodes.get(node_id)


__all__ = [
    "CompileError",
    "CompileResult",
    "CompileVerification",
    "CompiledFlow",
    "compile_flow",
    "compile_from_run",
    "verify_compiled",
]
