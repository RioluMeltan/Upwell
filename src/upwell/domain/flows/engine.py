"""Deterministic DAG flow engine. No LLM, no TUI, no framework imports.

Tools, agent/panel runners and approval handlers are injected, so a deterministic
flow runs headless in tests with nothing but Python callables.
"""

from __future__ import annotations

import inspect
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from upwell.domain.core.clock import Clock, SystemClock, to_iso
from upwell.domain.core.ids import new_run_id

from .schema import (
    FlowBindingError,
    FlowError,
    FlowExecutionError,
    FlowGraph,
    FlowNode,
    FlowValidationError,
    load_flow,
)

_FLOW_RUN_SCHEMA = "upwell.flow_run.v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ARTIFACT_ID = re.compile(r"^art_[A-Za-z0-9_]+$")
_RESERVED_NODE_KEYS = {
    "id",
    "type",
    "tool",
    "params",
    "call",
    "what",
    "kind",
    "unsafe",
    "budget",
    "cost_usd",
    "wall_s",
    "goal",
    "mode",
    "max_rounds",
    "model",
    "skills",
    "skill",
    "tools",
    "tool_allowlist",
    "max_parallel",
    "over",
    "items",
    "input",
    "inputs",
    "exports",
    "on_fail",
    "assert",
    "branches",
    "when",
    "condition",
    "metric",
    "op",
    "value",
    "body",
    "flow",
    "graph",
    "subflow",
    "with",
    "max_iter",
    "until",
    "init",
    "ports",
    "default",
    "true_port",
    "false_port",
    "key",
    "k",
    "order",
    "prompt",
}


@dataclass(frozen=True, slots=True)
class NodeResult:
    node_id: str
    type: str
    status: str = "ok"
    value: Any = None
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    hashes: dict[str, str] = field(default_factory=dict)
    primary_sha256: str | None = None
    result_sha256: str | None = None
    artifacts: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    elapsed_ms: int = 0
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    branch_continue: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "type": self.type,
            "status": self.status,
            "value": self.value,
            "outputs": self.outputs,
            "metrics": dict(self.metrics),
            "hashes": dict(self.hashes),
            "primary_sha256": self.primary_sha256,
            "result_sha256": self.result_sha256,
            "artifacts": list(self.artifacts),
            "cost_usd": self.cost_usd,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
            "warnings": list(self.warnings),
            "branch_continue": self.branch_continue,
        }


@dataclass(frozen=True, slots=True)
class FlowRun:
    run_id: str
    flow_name: str
    flow_version: str
    graph_hash: str
    status: str
    nodes: dict[str, NodeResult] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    events: tuple[dict[str, Any], ...] = ()
    warnings: list[str] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    error: str | None = None
    pending_node: str | None = None
    incomplete: bool = False
    schema: str = _FLOW_RUN_SCHEMA

    def node(self, node_id: str) -> NodeResult | None:
        return self.nodes.get(node_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "flow": self.flow_name,
            "flow_version": self.flow_version,
            "graph_hash": self.graph_hash,
            "status": self.status,
            "nodes": {key: value.to_dict() for key, value in self.nodes.items()},
            "outputs": self.outputs,
            "metrics": dict(self.metrics),
            "artifacts": list(self.artifacts),
            "events": list(self.events),
            "warnings": list(self.warnings),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "pending_node": self.pending_node,
            "incomplete": self.incomplete,
        }


@dataclass(slots=True)
class _PausedRun:
    graph: FlowGraph
    run_id: str
    context: dict[str, Any]
    results: dict[str, NodeResult]
    order: list[str]
    next_index: int
    events: list[dict[str, Any]]
    seq: int
    started_at: str
    spent_usd: float
    warnings: list[str]
    scheduled: bool
    approvals: dict[str, bool]
    depth: int
    timer_started: float


class _Awaiting(Exception):
    def __init__(self, node_id: str, result: NodeResult) -> None:
        super().__init__(node_id)
        self.node_id = node_id
        self.result = result


class _BudgetExceeded(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _RunBindings:
    run: dict[str, Any]
    config: Any
    nodes: dict[str, NodeResult]
    extras: dict[str, Any] = field(default_factory=dict)


def _lookup_path(value: Any, path: str) -> Any:
    if not path:
        return value
    if isinstance(value, Mapping) and path in value:
        return value[path]
    current = value
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            raise KeyError(path)
    return current


def _config_root_lookup(config: Any, path: str) -> Any:
    if config is None:
        raise FlowBindingError(f"no config available for binding $config.{path}")
    if hasattr(config, "as_dict") and callable(config.as_dict):
        flat = dict(config.as_dict())
        if path in flat:
            return flat[path]
        prefix = path + "."
        nested = {
            key[len(prefix) :]: value for key, value in flat.items() if key.startswith(prefix)
        }
        if nested:
            return nested
        # A Config section such as ``models`` may not be a key itself.
        if "." in path:
            head, tail = path.split(".", 1)
            section = {
                key[len(head) + 1 :]: value
                for key, value in flat.items()
                if key.startswith(head + ".")
            }
            if section:
                try:
                    return _lookup_path(section, tail)
                except KeyError as exc:
                    raise FlowBindingError(f"unknown config binding: $config.{path}") from exc
        raise FlowBindingError(f"unknown config binding: $config.{path}")
    if isinstance(config, Mapping):
        try:
            return _lookup_path(config, path)
        except KeyError:
            prefix = path + "."
            nested = {
                str(key)[len(prefix) :]: value
                for key, value in config.items()
                if isinstance(key, str) and key.startswith(prefix)
            }
            if nested:
                return nested
            raise FlowBindingError(f"unknown config binding: $config.{path}") from None
    if hasattr(config, "get"):
        try:
            return config.get(path)
        except Exception as exc:  # ConfigError or custom error
            raise FlowBindingError(f"unknown config binding: $config.{path}") from exc
    raise FlowBindingError(f"unknown config binding: $config.{path}")


def _node_outputs(result: NodeResult) -> dict[str, Any]:
    return result.outputs or {"value": result.value, "metrics": result.metrics}


def resolve_binding(
    binding: str,
    bindings: _RunBindings,
    *,
    allow_iteration_vars: bool = False,
) -> Any:
    if not binding.startswith("$"):
        return binding
    if binding == "$":
        raise FlowBindingError(
            "flow binding '$' is empty; write a path after '$' (for example, $config.costs)"
        )
    if binding.startswith("$run."):
        path = binding[len("$run.") :]
        try:
            return _lookup_path(bindings.run, path)
        except KeyError as exc:
            raise FlowBindingError(f"unknown run binding: {binding}") from exc
    if binding.startswith("$config."):
        path = binding[len("$config.") :]
        return _config_root_lookup(bindings.config, path)
    if binding.startswith("$nodes."):
        rest = binding[len("$nodes.") :]
        node_id, _, path = rest.partition(".")
        result = bindings.nodes.get(node_id)
        if result is None:
            raise FlowBindingError(
                f"binding {binding} references node {node_id!r} that has not run"
            )
        payload = _node_outputs(result)
        if not path:
            return result.value
        try:
            return _lookup_path(payload, path)
        except KeyError as exc:
            raise FlowBindingError(f"unknown node output binding: {binding}") from exc
    root = binding[1:].split(".", 1)[0]
    rest = binding[len(root) + 2 :]
    if root in bindings.extras:
        value = bindings.extras[root]
        if not rest:
            return value
        try:
            return _lookup_path(value, rest)
        except KeyError as exc:
            raise FlowBindingError(f"unknown binding path: {binding}") from exc
    if root in {"item", "index", "loop", "map"}:
        if not allow_iteration_vars:
            raise FlowBindingError(f"binding {binding} is only valid inside map/loop nodes")
        raise FlowBindingError(f"binding {binding} has no iteration context")
    if root in bindings.nodes:
        result = bindings.nodes[root]
        if not rest:
            return result.value
        try:
            return _lookup_path(_node_outputs(result), rest)
        except KeyError as exc:
            raise FlowBindingError(f"unknown node output binding: {binding}") from exc
    raise FlowBindingError(f"unknown binding: {binding}")


def resolve_value(
    value: Any,
    bindings: _RunBindings,
    *,
    allow_iteration_vars: bool = False,
) -> Any:
    if isinstance(value, str):
        if value.startswith("$"):
            return resolve_binding(value, bindings, allow_iteration_vars=allow_iteration_vars)
        return value
    if isinstance(value, Mapping):
        return {
            key: resolve_value(item, bindings, allow_iteration_vars=allow_iteration_vars)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            resolve_value(item, bindings, allow_iteration_vars=allow_iteration_vars)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            resolve_value(item, bindings, allow_iteration_vars=allow_iteration_vars)
            for item in value
        )
    return value


def _extract_metrics(value: Any) -> dict[str, Any]:
    collected: dict[str, Any] = {}
    if isinstance(value, Mapping):
        metrics = value.get("metrics")
        if isinstance(metrics, Mapping):
            collected.update(metrics)
        for key in ("result", "best"):
            nested = value.get(key)
            if isinstance(nested, Mapping):
                nested_metrics = nested.get("metrics")
                if isinstance(nested_metrics, Mapping):
                    collected.update(nested_metrics)
        forecast = value.get("forecast")
        if isinstance(forecast, Mapping) and isinstance(forecast.get("fit_metrics"), Mapping):
            collected.setdefault("fit_metrics", dict(forecast["fit_metrics"]))
    return collected


def _sha_from_item(item: Any, lookup: Callable[[str], str | None] | None) -> str | None:
    if isinstance(item, str):
        if _HEX64.fullmatch(item):
            return item
        if item.startswith("art_") and lookup is not None:
            return lookup(item)
        return None
    if isinstance(item, Mapping):
        sha = item.get("sha256")
        if isinstance(sha, str):
            return sha
        artifact_id = item.get("id")
        if isinstance(artifact_id, str) and lookup is not None:
            return lookup(artifact_id)
    return None


def _extract_artifact_info(
    value: Any,
    lookup: Callable[[str], str | None] | None = None,
) -> tuple[list[str], dict[str, str], str | None, str | None]:
    artifact_ids: list[str] = []
    hashes: dict[str, str] = {}
    primary: str | None = None
    result_sha: str | None = None

    def add_artifact(identifier: str) -> None:
        if identifier not in artifact_ids:
            artifact_ids.append(identifier)

    def visit(item: Any, key_name: str | None = None) -> None:
        nonlocal primary, result_sha
        if isinstance(item, str):
            if _ARTIFACT_ID.fullmatch(item):
                add_artifact(item)
            return
        if isinstance(item, list):
            for element in item:
                visit(element)
            return
        if not isinstance(item, Mapping):
            return
        if (
            "sha256" in item
            and isinstance(item["sha256"], str)
            and ("id" in item or "kind" in item or "path" in item)
        ):
            sha = str(item["sha256"])
            if primary is None:
                primary = sha
            identifier = item.get("id")
            if isinstance(identifier, str):
                add_artifact(identifier)
            if key_name:
                hashes.setdefault(key_name, sha)
        if key_name in {"equity", "trades", "positions", "result", "artifact"} and isinstance(
            item.get("sha256"), str
        ):
            hashes.setdefault(key_name, str(item["sha256"]))
        for role in ("equity", "trades", "positions"):
            if role in item:
                role_sha = _sha_from_item(item[role], lookup)
                if role_sha:
                    hashes.setdefault(role, role_sha)
        for mapping_key in ("artifacts", "hashes", "outputs"):
            sub = item.get(mapping_key)
            if isinstance(sub, Mapping):
                for role, handle in sub.items():
                    handle_sha = _sha_from_item(handle, lookup)
                    if handle_sha:
                        hashes.setdefault(str(role), handle_sha)
        result_artifact = item.get("result_artifact")
        if result_artifact is not None:
            artifact_sha = _sha_from_item(result_artifact, lookup)
            if artifact_sha:
                result_sha = artifact_sha
                hashes.setdefault("result", artifact_sha)
        result_artifact_sha = item.get("result_sha256")
        if isinstance(result_artifact_sha, str):
            result_sha = result_artifact_sha
            hashes.setdefault("result", result_artifact_sha)
        for child in item.values():
            visit(child)
        identifier = item.get("id")
        if isinstance(identifier, str) and (
            identifier.startswith("art_") or "kind" in item or "sha256" in item
        ):
            add_artifact(identifier)

    visit(value)
    return artifact_ids, hashes, primary, result_sha


def _extract_cost(value: Any) -> float:
    if not isinstance(value, Mapping):
        return 0.0
    for key in ("cost_usd", "spend_usd", "_cost_usd"):
        amount = value.get(key)
        if isinstance(amount, (int, float)) and not isinstance(amount, bool):
            return float(amount)
    meta = value.get("meta")
    if isinstance(meta, Mapping):
        for key in ("cost_usd", "spend_usd"):
            amount = meta.get(key)
            if isinstance(amount, (int, float)) and not isinstance(amount, bool):
                return float(amount)
    return 0.0


def _compare(actual: Any, op: str, expected: Any) -> bool:
    if op == "exists":
        return actual is not None
    if op == "not_exists":
        return actual is None
    if actual is None:
        return False
    try:
        if op == "<":
            return bool(actual < expected)
        if op == "<=":
            return bool(actual <= expected)
        if op == ">":
            return bool(actual > expected)
        if op == ">=":
            return bool(actual >= expected)
        if op == "==":
            return bool(actual == expected)
        if op == "!=":
            return bool(actual != expected)
        if op == "in":
            return bool(actual in expected)
        if op == "not_in":
            return bool(actual not in expected)
    except TypeError:
        return False
    return False


def _metric_lookup(metrics: Mapping[str, Any], path: str, fallback: Any = None) -> Any:
    try:
        return _lookup_path(metrics, path)
    except KeyError:
        pass
    if fallback is not None:
        try:
            return _lookup_path(fallback, path)
        except KeyError:
            pass
    return None


def _evaluate_assert(
    assertion: Mapping[str, Any],
    result: NodeResult,
) -> tuple[bool, dict[str, Any]]:
    if "assert" in assertion and isinstance(assertion["assert"], Mapping):
        assertion = assertion["assert"]
    elif "when" in assertion and isinstance(assertion["when"], Mapping):
        assertion = assertion["when"]
    if "schema" in assertion:
        expected = assertion["schema"]
        actual = None
        for candidate in (result.value, result.outputs):
            if isinstance(candidate, Mapping):
                if "schema" in candidate:
                    actual = candidate["schema"]
                    break
                nested = candidate.get("result")
                if isinstance(nested, Mapping) and "schema" in nested:
                    actual = nested["schema"]
                    break
        passed = actual == expected
        return passed, {"schema": expected, "actual": actual, "passed": passed}
    metric = str(assertion.get("metric", ""))
    op = str(assertion.get("op", "=="))
    expected = assertion.get("value")
    actual = _metric_lookup(result.metrics, metric, result.outputs or result.value)
    passed = _compare(actual, op, expected)
    return passed, {
        "metric": metric,
        "op": op,
        "value": actual,
        "expected": expected,
        "passed": passed,
    }


def _port_aliases(port: str) -> set[str]:
    if port in {"pass", "true", "ok"}:
        return {"pass", "true", "ok"}
    if port in {"fail", "false"}:
        return {"fail", "false"}
    return {port}


def _selected_port(result: NodeResult) -> str | None:
    port = result.outputs.get("port")
    return str(port) if port is not None else None


class FlowEngine:
    """Execute validated flow graphs with injected tools and runners."""

    def __init__(
        self,
        *,
        tools: Any = None,
        config: Any = None,
        run_context: Mapping[str, Any] | None = None,
        clock: Clock | None = None,
        timer: Callable[[], float] | None = None,
        flows: Mapping[str, Any] | None = None,
        flows_root: str | Path | None = None,
        agent_runner: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
        panel_runner: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
        approval_handler: Callable[[str, dict[str, Any]], Any] | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        artifact_hashes: Callable[[str], str | None] | None = None,
        enabled_tools: Iterable[str] | None = None,
        available_skills: Iterable[str] | None = None,
        max_workers: int | None = None,
        scheduled: bool = False,
        depth: int = 0,
    ) -> None:
        self.tools = tools
        self.config = config
        self.run_context = dict(run_context or {})
        self.clock = clock or SystemClock()
        self.timer = timer or time.monotonic
        self.flows = dict(flows or {})
        self.flows_root = Path(flows_root) if flows_root is not None else Path(".")
        self.agent_runner = agent_runner
        self.panel_runner = panel_runner
        self.approval_handler = approval_handler
        self.event_sink = event_sink
        self.artifact_hashes = artifact_hashes or self._toolbox_hash_lookup(tools)
        self.enabled_tools = enabled_tools
        self.available_skills = available_skills
        self.max_workers = max_workers
        self.scheduled = scheduled
        self.depth = depth
        self._paused: dict[str, _PausedRun] = {}

    # -- public API --------------------------------------------------------

    def run(
        self,
        graph: FlowGraph | Mapping[str, Any] | str | Path,
        *,
        run_id: str | None = None,
        run_context: Mapping[str, Any] | None = None,
        approvals: Mapping[str, bool] | None = None,
        scheduled: bool | None = None,
    ) -> FlowRun:
        flow = self._coerce_graph(graph)
        identifier = run_id or new_run_id()
        base_context = {**self.run_context, **dict(run_context or {})}
        context = {
            **base_context,
            "run_id": identifier,
            "seed": base_context.get("seed", flow.seed),
            "flow": flow.name,
            "flow_version": flow.version,
            "graph_hash": flow.graph_hash,
        }
        is_scheduled = self.scheduled if scheduled is None else scheduled
        issues = flow.validate(
            enabled_tools=self._enabled_tools(),
            available_skills=self._available_skills(),
            config=self.config,
        )
        if issues:
            raise FlowValidationError(issues)
        if is_scheduled:
            for node in flow.nodes:
                if node.type == "tool" and node.get("tool") == "exec":
                    raise FlowExecutionError(
                        f"{node.id}: exec is blocked in scheduled runs unless explicitly allowed"
                    )
        now = to_iso(self.clock.now())
        state = _PausedRun(
            graph=flow,
            run_id=identifier,
            context=context,
            results={},
            order=flow.topological_order(),
            next_index=0,
            events=[],
            seq=0,
            started_at=now,
            spent_usd=0.0,
            warnings=[],
            scheduled=is_scheduled,
            approvals=dict(approvals or {}),
            depth=self.depth,
            timer_started=self.timer(),
        )
        return self._continue(state)

    def resume(self, run_id: str, *, approved: bool = True) -> FlowRun:
        """Resume a paused human node with the same run id."""
        paused = self._paused.pop(run_id, None)
        if paused is None:
            raise FlowExecutionError(f"no paused flow run with id {run_id}")
        # The paused state points at the human node; record the decision and continue.
        order = paused.order
        if paused.next_index >= len(order):
            raise FlowExecutionError(f"paused flow run {run_id} has no pending node")
        node_id = order[paused.next_index]
        if approved:
            result = NodeResult(
                node_id=node_id,
                type="human",
                status="ok",
                value={"approved": True},
                outputs={"value": {"approved": True}, "artifact": None},
            )
        else:
            result = NodeResult(
                node_id=node_id,
                type="human",
                status="failed",
                value={"approved": False},
                outputs={"value": {"approved": False}},
                error="approval denied",
            )
        paused.results[node_id] = result
        paused.next_index += 1
        return self._continue(paused)

    # -- execution loop ----------------------------------------------------

    def _continue(self, state: _PausedRun) -> FlowRun:
        flow = state.graph
        order = state.order
        budget = flow.budget

        def emit(
            kind: str,
            *,
            node_id: str | None = None,
            node_type: str | None = None,
            payload: dict[str, Any] | None = None,
            elapsed_ms: int | None = None,
        ) -> None:
            state.seq += 1
            event = {
                "run_id": state.run_id,
                "seq": state.seq,
                "ts": to_iso(self.clock.now()),
                "kind": kind,
                "agent_id": node_id,
                "name": node_type,
                "payload": dict(payload or {}),
                "elapsed_ms": elapsed_ms,
            }
            state.events.append(event)
            if self.event_sink is not None:
                self.event_sink(event)

        status: str | None = None
        error: str | None = None
        pending_node: str | None = None
        node_by_id = {node.id: node for node in flow.nodes}
        incoming: dict[str, list[tuple[str, str | None]]] = {node.id: [] for node in flow.nodes}
        for edge in flow.edges:
            if len(edge) >= 2:
                port = edge[2] if len(edge) == 3 else None
                incoming.setdefault(edge[1], []).append((edge[0], port))

        try:
            while state.next_index < len(order):
                node_id = order[state.next_index]
                node = node_by_id[node_id]
                elapsed_total = max(0.0, self.timer() - state.timer_started)
                cost_cap = budget.get("cost_usd")
                wall_cap = budget.get("wall_s")
                if (cost_cap is not None and state.spent_usd > float(cost_cap)) or (
                    wall_cap is not None and elapsed_total > float(wall_cap)
                ):
                    status = "budget_exceeded"
                    error = "flow budget exceeded at node boundary"
                    break

                if not self._is_active(node_id, incoming.get(node_id, []), state.results):
                    result = NodeResult(
                        node_id=node_id,
                        type=node.type,
                        status="skipped",
                        error="incoming branch not taken",
                    )
                    state.results[node_id] = result
                    state.next_index += 1
                    continue

                emit(
                    "node.start", node_id=node_id, node_type=node.type, payload={"node_id": node_id}
                )
                node_started = self.timer()
                bindings = _RunBindings(
                    run=state.context,
                    config=self.config,
                    nodes=state.results,
                    extras={},
                )
                result, await_node = self._execute_node(
                    node, bindings, state=state, emit_await=lambda: None
                )
                elapsed_ms = int(max(0.0, self.timer() - node_started) * 1000)
                result = replace(result, elapsed_ms=elapsed_ms)
                state.results[node_id] = result
                state.spent_usd += result.cost_usd
                state.warnings.extend(result.warnings)
                if result.branch_continue and result.status == "failed":
                    emit(
                        "node.end",
                        node_id=node_id,
                        node_type=node.type,
                        payload={
                            "status": result.status,
                            "error": result.error,
                            "port": _selected_port(result),
                        },
                        elapsed_ms=elapsed_ms,
                    )
                else:
                    emit(
                        "node.end",
                        node_id=node_id,
                        node_type=node.type,
                        payload={
                            "status": result.status,
                            "error": result.error,
                            "metrics": sorted(result.metrics),
                        },
                        elapsed_ms=elapsed_ms,
                    )
                if await_node:
                    emit(
                        "awaiting_input",
                        node_id=node_id,
                        node_type=node.type,
                        payload={"pending_node": node_id},
                    )
                    pending_node = node_id
                    status = "awaiting_input"
                    self._paused[state.run_id] = state
                    break
                if result.status == "failed" and not result.branch_continue:
                    status = "failed"
                    error = result.error or f"node {node_id} failed"
                    state.next_index += 1
                    break
                if self._node_budget_exceeded(node, flow, result.cost_usd, elapsed_ms):
                    status = "budget_exceeded"
                    error = f"node {node_id} exceeded its budget"
                    state.next_index += 1
                    break
                state.next_index += 1
                elapsed_total = max(0.0, self.timer() - state.timer_started)
                if (cost_cap is not None and state.spent_usd > float(cost_cap)) or (
                    wall_cap is not None and elapsed_total > float(wall_cap)
                ):
                    status = "budget_exceeded"
                    error = "flow budget exceeded at node boundary"
                    break
        except _BudgetExceeded as exc:
            status = "budget_exceeded"
            error = str(exc)
        except FlowError as exc:
            status = "failed"
            error = str(exc)
        except Exception as exc:  # an injected tool failure fails the run cleanly
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"

        if status is None:
            status = "failed" if error else "ok"
        finished_at = to_iso(self.clock.now())
        outputs = self._collect_outputs(flow, state.results)
        metrics = self._headline_metrics(state.order, state.results)
        artifacts = self._collect_artifacts(state.results)
        return FlowRun(
            run_id=state.run_id,
            flow_name=flow.name,
            flow_version=flow.version,
            graph_hash=flow.graph_hash,
            status=status,
            nodes=dict(state.results),
            outputs=outputs,
            metrics=metrics,
            artifacts=artifacts,
            events=tuple(state.events),
            warnings=list(state.warnings),
            started_at=state.started_at,
            finished_at=finished_at,
            error=error,
            pending_node=pending_node,
        )

    # -- node dispatch -----------------------------------------------------

    def _execute_node(
        self,
        node: FlowNode,
        bindings: _RunBindings,
        *,
        state: _PausedRun,
        emit_await: Callable[[], None],
    ) -> tuple[NodeResult, bool]:
        node_type = node.type
        if node_type == "tool":
            return self._exec_tool(node, bindings, state), False
        if node_type == "data":
            return self._exec_data(node, bindings, state), False
        if node_type in {"agent", "panel"}:
            return self._exec_model_node(node, bindings, state), False
        if node_type == "gate":
            return self._exec_gate(node, bindings, state), False
        if node_type == "branch":
            return self._exec_branch(node, bindings, state), False
        if node_type == "map":
            return self._exec_map(node, bindings, state), False
        if node_type == "reduce":
            return self._exec_reduce(node, bindings, state), False
        if node_type == "loop":
            return self._exec_loop(node, bindings, state), False
        if node_type == "subflow":
            return self._exec_subflow(node, bindings, state), False
        if node_type == "human":
            if node.id in state.approvals:
                approved = bool(state.approvals[node.id])
                if approved:
                    return (
                        NodeResult(
                            node_id=node.id,
                            type="human",
                            status="ok",
                            value={"approved": True},
                            outputs={"value": {"approved": True}},
                        ),
                        False,
                    )
                return (
                    NodeResult(
                        node_id=node.id,
                        type="human",
                        status="failed",
                        value={"approved": False},
                        outputs={"value": {"approved": False}},
                        error="approval denied",
                    ),
                    False,
                )
            if self.approval_handler is not None:
                decision = self.approval_handler(
                    node.id,
                    {
                        "run_id": state.run_id,
                        "node": node.to_dict(),
                        "run": dict(state.context),
                    },
                )
                if decision is not None:
                    approved = bool(decision)
                    status = "ok" if approved else "failed"
                    return (
                        NodeResult(
                            node_id=node.id,
                            type="human",
                            status=status,
                            value={"approved": approved},
                            outputs={"value": {"approved": approved}},
                            error=None if approved else "approval denied",
                        ),
                        False,
                    )
            awaiting = NodeResult(
                node_id=node.id,
                type="human",
                status="awaiting_input",
                value=None,
                outputs={},
                error="awaiting approval",
            )
            state.results[node.id] = awaiting
            return awaiting, True
        if node_type == "output":
            result = self._exec_output(node, bindings, state)
            return result, False
        raise FlowExecutionError(f"{node.id}: unknown node type {node_type!r}")

    def _base_result(
        self,
        node: FlowNode,
        value: Any,
        *,
        metrics: Mapping[str, Any] | None = None,
        hashes: Mapping[str, str] | None = None,
    ) -> NodeResult:
        artifact_ids, extracted_hashes, primary, result_sha = _extract_artifact_info(
            value, self.artifact_hashes
        )
        merged_hashes = {**extracted_hashes, **dict(hashes or {})}
        merged_metrics = _extract_metrics(value)
        if metrics:
            merged_metrics.update(metrics)
        outputs: dict[str, Any] = {}
        if isinstance(value, Mapping):
            for key, item in value.items():
                outputs[str(key)] = item
        outputs["value"] = value
        outputs["metrics"] = merged_metrics
        if artifact_ids:
            outputs["artifact"] = artifact_ids[0]
        elif isinstance(value, Mapping) and isinstance(value.get("id"), str):
            outputs["artifact"] = value["id"]
        if merged_hashes:
            outputs["hashes"] = merged_hashes
        if primary is not None:
            outputs["sha256"] = primary
        return NodeResult(
            node_id=node.id,
            type=node.type,
            status="ok",
            value=value,
            outputs=outputs,
            metrics=merged_metrics,
            hashes=merged_hashes,
            primary_sha256=primary,
            result_sha256=result_sha,
            artifacts=artifact_ids,
            cost_usd=_extract_cost(value),
        )

    def _exec_tool(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        tool_name = str(node.get("tool"))
        params = self._node_params(node)
        resolved = resolve_value(params, bindings)
        if not isinstance(resolved, Mapping):
            resolved = {"value": resolved}
        value = self._call_tool(tool_name, dict(resolved))
        return self._base_result(node, value)

    def _exec_data(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        call = str(node.get("call") or node.get("what") or node.get("kind") or "bars")
        params = self._node_params(node)
        resolved = resolve_value(params, bindings)
        if not isinstance(resolved, Mapping):
            resolved = {"value": resolved}
        value = self._call_tool(call, dict(resolved))
        return self._base_result(node, value)

    def _exec_model_node(
        self, node: FlowNode, bindings: _RunBindings, state: _PausedRun
    ) -> NodeResult:
        runner = self.agent_runner if node.type == "agent" else self.panel_runner
        if runner is None:
            raise FlowExecutionError(
                f"{node.id}: {node.type} node requires an injected "
                f"{'agent' if node.type == 'agent' else 'panel'}_runner"
            )
        resolved = resolve_value({key: value for key, value in node.config.items()}, bindings)
        context = {
            "run_id": state.run_id,
            "run": dict(state.context),
            "node_id": node.id,
            "nodes": {key: value.to_dict() for key, value in state.results.items()},
        }
        value = runner(dict(resolved), context)
        if inspect.isawaitable(value):
            raise FlowExecutionError(f"{node.id}: async runners are not supported in domain")
        return self._base_result(node, value)

    def _exec_gate(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        input_id = str(node.get("input"))
        source = state.results.get(input_id)
        if source is None:
            raise FlowExecutionError(f"{node.id}: gate input {input_id!r} has not run")
        raw_assert = resolve_value(node.get("assert"), bindings)
        assertions = raw_assert if isinstance(raw_assert, list) else [raw_assert]
        details: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for assertion in assertions:
            if not isinstance(assertion, Mapping):
                raise FlowExecutionError(f"{node.id}: gate assert must be an object")
            passed, detail = _evaluate_assert(assertion, source)
            details.append(detail)
            if not passed:
                failures.append(detail)
        passed = not failures
        on_fail = str(node.get("on_fail", "stop"))
        value = {
            "passed": passed,
            "assertions": details,
            "failures": failures,
        }
        outputs = {
            "value": value,
            "metrics": dict(source.metrics),
            "passed": passed,
            "port": "pass" if passed else "fail",
            "assertions": details,
        }
        warnings: list[str] = []
        status = "ok"
        error: str | None = None
        branch_continue = False
        if not passed:
            failed_text = ", ".join(
                f"{item.get('metric', item.get('schema'))}" for item in failures
            )
            message = f"{node.id}: gate failed on {failed_text}"
            if on_fail == "warn":
                status = "warned"
                warnings.append(message)
            elif on_fail == "branch":
                status = "failed"
                branch_continue = True
                error = message
            else:
                status = "failed"
                error = message
        return NodeResult(
            node_id=node.id,
            type=node.type,
            status=status,
            value=value,
            outputs=outputs,
            metrics=dict(source.metrics),
            artifacts=list(source.artifacts),
            hashes=dict(source.hashes),
            primary_sha256=source.primary_sha256,
            result_sha256=source.result_sha256,
            warnings=warnings,
            error=error,
            branch_continue=branch_continue,
        )

    def _exec_branch(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        input_id = str(node.get("input"))
        source = state.results.get(input_id)
        if source is None:
            raise FlowExecutionError(f"{node.id}: branch input {input_id!r} has not run")
        resolved_config = resolve_value(node.config, bindings)
        selected: str | None = None
        detail: dict[str, Any] = {}
        branches = resolved_config.get("branches")
        if isinstance(branches, list):
            for index, branch in enumerate(branches):
                if not isinstance(branch, Mapping):
                    continue
                when = branch.get("when") or branch.get("assert") or branch
                if not isinstance(when, Mapping):
                    continue
                passed, item_detail = _evaluate_assert(when, source)
                if passed:
                    selected = str(
                        branch.get("port")
                        or branch.get("to")
                        or branch.get("name")
                        or f"branch_{index + 1}"
                    )
                    detail = item_detail
                    break
            if selected is None:
                selected = str(resolved_config.get("default") or "default")
        else:
            condition = resolved_config.get("when") or resolved_config.get("condition")
            assertion: Mapping[str, Any]
            if isinstance(condition, Mapping):
                assertion = condition
            else:
                assertion = {
                    "metric": resolved_config.get("metric"),
                    "op": resolved_config.get("op", "=="),
                    "value": resolved_config.get("value"),
                }
            passed, detail = _evaluate_assert(assertion, source)
            ports = resolved_config.get("ports")
            if isinstance(ports, Mapping):
                selected = str(
                    ports.get("true" if passed else "false")
                    or ports.get("pass" if passed else "fail")
                    or ("true" if passed else "false")
                )
            else:
                selected = str(
                    resolved_config.get("true_port" if passed else "false_port")
                    or ("true" if passed else "false")
                )
        value = {"port": selected, "assertion": detail, "passed": bool(detail.get("passed"))}
        outputs = {
            "value": value,
            "metrics": dict(source.metrics),
            "port": selected,
            "assertion": detail,
        }
        return NodeResult(
            node_id=node.id,
            type=node.type,
            status="ok",
            value=value,
            outputs=outputs,
            metrics=dict(source.metrics),
            artifacts=list(source.artifacts),
            hashes=dict(source.hashes),
            primary_sha256=source.primary_sha256,
        )

    def _exec_map(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        spec = node.get("over", node.get("items", node.get("input")))
        if isinstance(spec, str):
            if spec.startswith("$"):
                over = resolve_binding(spec, bindings, allow_iteration_vars=False)
            elif spec in state.results:
                over = state.results[spec].value
            else:
                over = resolve_value(spec, bindings)
        else:
            over = resolve_value(spec, bindings)
        if isinstance(over, Mapping):
            over_list: list[Any] = list(over.values())
        elif isinstance(over, (list, tuple)):
            over_list = list(over)
        else:
            raise FlowExecutionError(f"{node.id}: map 'over' must resolve to a list")
        max_parallel = node.get("max_parallel")
        parallel = int(max_parallel) if isinstance(max_parallel, int) else 4
        if self.max_workers is not None:
            parallel = min(parallel, max(1, self.max_workers))
        parallel = max(1, parallel)

        def run_one(index: int, item: Any) -> Any:
            extra_bindings = _RunBindings(
                run=bindings.run,
                config=bindings.config,
                nodes=bindings.nodes,
                extras={"item": item, "index": index, "map": {"item": item, "index": index}},
            )
            tool_name = node.get("tool")
            if tool_name:
                params = self._node_params(node)
                resolved = resolve_value(params, extra_bindings, allow_iteration_vars=True)
                if not isinstance(resolved, Mapping):
                    resolved = {"value": resolved}
                return self._call_tool(str(tool_name), dict(resolved))
            flow_name = node.get("subflow") or node.get("flow")
            if flow_name:
                nested = self._load_subflow(str(flow_name), node)
                context = {**state.context}
                with_raw = node.get("with")
                if isinstance(with_raw, Mapping):
                    context.update(
                        resolve_value(with_raw, extra_bindings, allow_iteration_vars=True)
                    )
                child = self._child_engine()
                return child.run(nested, run_context=context, scheduled=state.scheduled).to_dict()
            body = node.get("body")
            if isinstance(body, Mapping):
                body_node = FlowNode(
                    id=f"{node.id}[{index}]",
                    type=str(body.get("type", "tool")),
                    config={key: val for key, val in body.items() if key not in {"id", "type"}},
                )
                body_bindings = extra_bindings
                if body_node.type == "tool":
                    params = self._node_params(body_node)
                    resolved = resolve_value(params, body_bindings, allow_iteration_vars=True)
                    if not isinstance(resolved, Mapping):
                        resolved = {"value": resolved}
                    return self._call_tool(str(body_node.get("tool")), dict(resolved))
                raise FlowExecutionError(f"{node.id}: unsupported map body type {body_node.type!r}")
            raise FlowExecutionError(f"{node.id}: map node requires tool, body or subflow")

        if parallel > 1 and len(over_list) > 1:
            with ThreadPoolExecutor(max_workers=parallel) as executor:
                futures = [
                    executor.submit(run_one, index, item) for index, item in enumerate(over_list)
                ]
                values = [future.result() for future in futures]
        else:
            values = [run_one(index, item) for index, item in enumerate(over_list)]
        artifact_ids: list[str] = []
        hashes: dict[str, str] = {}
        primary: str | None = None
        result_sha: str | None = None
        cost = 0.0
        for index, item_value in enumerate(values):
            ids, item_hashes, item_primary, item_result = _extract_artifact_info(
                item_value, self.artifact_hashes
            )
            artifact_ids.extend(identifier for identifier in ids if identifier not in artifact_ids)
            for role, sha in item_hashes.items():
                hashes.setdefault(f"{index}.{role}", sha)
            primary = primary or item_primary
            result_sha = result_sha or item_result
            cost += _extract_cost(item_value)
        outputs = {
            "value": values,
            "items": values,
            "metrics": {},
            "count": len(values),
            "hashes": hashes,
        }
        return NodeResult(
            node_id=node.id,
            type=node.type,
            status="ok",
            value=values,
            outputs=outputs,
            metrics={},
            hashes=hashes,
            primary_sha256=primary,
            result_sha256=result_sha,
            artifacts=artifact_ids,
            cost_usd=cost,
        )

    def _exec_reduce(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        raw_inputs = node.get("inputs", node.get("input"))
        if isinstance(raw_inputs, str) and raw_inputs.startswith("$"):
            resolved_inputs = resolve_binding(raw_inputs, bindings, allow_iteration_vars=True)
        elif isinstance(raw_inputs, str):
            resolved_inputs = (
                state.results[raw_inputs].value if raw_inputs in state.results else raw_inputs
            )
        elif isinstance(raw_inputs, (list, tuple)):
            resolved_values: list[Any] = []
            for item in raw_inputs:
                if isinstance(item, str) and item.startswith("$"):
                    resolved_values.append(
                        resolve_binding(item, bindings, allow_iteration_vars=True)
                    )
                elif isinstance(item, str) and item in state.results:
                    resolved_values.append(state.results[item].value)
                else:
                    resolved_values.append(resolve_value(item, bindings))
            resolved_inputs = resolved_values
        else:
            resolved_inputs = raw_inputs
        inputs = (
            list(resolved_inputs)
            if isinstance(resolved_inputs, (list, tuple))
            else [resolved_inputs]
        )
        mode = str(node.get("mode", "concat"))
        merged_metrics: dict[str, Any] = {}
        if isinstance(raw_inputs, str) and raw_inputs in state.results:
            merged_metrics.update(state.results[raw_inputs].metrics)
        elif isinstance(raw_inputs, (list, tuple)):
            for item in raw_inputs:
                if isinstance(item, str) and item in state.results:
                    merged_metrics.update(state.results[item].metrics)
        if mode == "merge":
            merged: dict[str, Any] = {}
            for item in inputs:
                if isinstance(item, Mapping):
                    merged.update(item)
            value: Any = merged
        elif mode == "top_k":
            items = inputs[0] if len(inputs) == 1 and isinstance(inputs[0], list) else inputs
            k = int(node.get("k", len(items)))
            key = node.get("key")
            reverse = str(node.get("order", "desc")).lower() != "asc"

            def sort_key(item: Any) -> Any:
                if key is None:
                    return item
                if isinstance(item, Mapping):
                    try:
                        return _lookup_path(item, str(key))
                    except KeyError:
                        return item.get(key)
                return getattr(item, str(key), item)

            try:
                ordered = sorted(items, key=sort_key, reverse=reverse)
            except TypeError:
                ordered = sorted(items, key=lambda item: str(sort_key(item)), reverse=reverse)
            value = ordered[: max(0, k)]
        elif mode == "vote":
            items = inputs[0] if len(inputs) == 1 and isinstance(inputs[0], list) else inputs
            key = node.get("key")
            ballots: list[Any] = []
            for item in items:
                if key is not None and isinstance(item, Mapping) and key in item:
                    ballots.append(item[key])
                else:
                    ballots.append(item)
            counter = Counter(repr(ballot) for ballot in ballots)
            winner_repr = (
                min(counter, key=lambda token: (-counter[token], token)) if counter else None
            )
            winner: Any = None
            for ballot in ballots:
                if repr(ballot) == winner_repr:
                    winner = ballot
                    break
            value = {
                "winner": winner,
                "counts": dict(counter),
                "votes": len(ballots),
            }
        else:
            concatenated: list[Any] = []
            for item in inputs:
                if isinstance(item, (list, tuple)):
                    concatenated.extend(item)
                else:
                    concatenated.append(item)
            value = concatenated
        return self._base_result(node, value, metrics=merged_metrics)

    def _exec_loop(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        max_iter = int(node.get("max_iter", 1))
        raw_init = node.get("init")
        prev: Any = (
            resolve_value(raw_init, bindings, allow_iteration_vars=True)
            if raw_init is not None
            else None
        )
        history: list[Any] = []
        artifact_ids: list[str] = []
        metrics: dict[str, Any] = {}
        cost = 0.0
        until = node.get("until")
        for index in range(max_iter):
            extra = _RunBindings(
                run=bindings.run,
                config=bindings.config,
                nodes=bindings.nodes,
                extras={
                    "item": prev,
                    "index": index,
                    "loop": {
                        "index": index,
                        "prev": prev,
                        "value": prev,
                        "results": list(history),
                    },
                    "map": {"item": prev, "index": index},
                },
            )
            tool_name = node.get("tool")
            if tool_name:
                params = self._node_params(node)
                resolved = resolve_value(params, extra, allow_iteration_vars=True)
                if not isinstance(resolved, Mapping):
                    resolved = {"value": resolved}
                value = self._call_tool(str(tool_name), dict(resolved))
            else:
                flow_name = node.get("subflow") or node.get("flow")
                if flow_name:
                    nested = self._load_subflow(str(flow_name), node)
                    context = {**state.context, "loop_index": index, "loop_prev": prev}
                    with_raw = node.get("with")
                    if isinstance(with_raw, Mapping):
                        context.update(resolve_value(with_raw, extra, allow_iteration_vars=True))
                    value = (
                        self._child_engine()
                        .run(nested, run_context=context, scheduled=state.scheduled)
                        .to_dict()
                    )
                else:
                    body = node.get("body")
                    if isinstance(body, Mapping):
                        body_node = FlowNode(
                            id=f"{node.id}[{index}]",
                            type=str(body.get("type", "tool")),
                            config={
                                key: val for key, val in body.items() if key not in {"id", "type"}
                            },
                        )
                        if body_node.type != "tool":
                            raise FlowExecutionError(
                                f"{node.id}: unsupported loop body type {body_node.type!r}"
                            )
                        resolved = resolve_value(
                            self._node_params(body_node), extra, allow_iteration_vars=True
                        )
                        if not isinstance(resolved, Mapping):
                            resolved = {"value": resolved}
                        value = self._call_tool(str(body_node.get("tool")), dict(resolved))
                    else:
                        raise FlowExecutionError(
                            f"{node.id}: loop node requires tool, body or subflow"
                        )
            history.append(value)
            prev = value
            ids, _, _, _ = _extract_artifact_info(value, self.artifact_hashes)
            artifact_ids.extend(identifier for identifier in ids if identifier not in artifact_ids)
            metrics = _extract_metrics(value)
            cost += _extract_cost(value)
            if isinstance(until, Mapping):
                probe = NodeResult(
                    node_id=f"{node.id}[{index}]",
                    type=node.type,
                    value=value,
                    outputs={"value": value, "metrics": metrics},
                    metrics=metrics,
                )
                passed, _ = _evaluate_assert(until, probe)
                if passed:
                    break
        result = self._base_result(node, prev, metrics=metrics)
        outputs = dict(result.outputs)
        outputs["history"] = history
        outputs["iterations"] = len(history)
        outputs["value"] = prev
        return replace(
            result,
            value=prev,
            outputs=outputs,
            artifacts=list(dict.fromkeys([*result.artifacts, *artifact_ids])),
            cost_usd=cost,
        )

    def _exec_subflow(
        self, node: FlowNode, bindings: _RunBindings, state: _PausedRun
    ) -> NodeResult:
        if state.depth + 1 > 2:
            raise FlowExecutionError(f"{node.id}: subflow depth exceeds the limit of 2")
        graph_raw = node.get("graph")
        if isinstance(graph_raw, Mapping):
            nested = FlowGraph.from_dict(graph_raw)
        else:
            flow_ref = node.get("flow") or node.get("subflow") or graph_raw
            if not isinstance(flow_ref, str):
                raise FlowExecutionError(f"{node.id}: subflow requires a flow name or graph")
            nested = self._load_subflow(flow_ref, node)
        context = {**state.context}
        with_raw = node.get("with")
        if isinstance(with_raw, Mapping):
            resolved_with = resolve_value(with_raw, bindings, allow_iteration_vars=True)
            if isinstance(resolved_with, Mapping):
                context.update(resolved_with)
        child = self._child_engine(depth=state.depth + 1)
        child_run = child.run(nested, run_context=context, scheduled=state.scheduled)
        value = {
            "run_id": child_run.run_id,
            "status": child_run.status,
            "outputs": child_run.outputs,
            "metrics": child_run.metrics,
            "artifacts": child_run.artifacts,
            "graph_hash": child_run.graph_hash,
        }
        result = self._base_result(node, value, metrics=child_run.metrics)
        if child_run.status != "ok":
            return replace(
                result,
                status="failed",
                error=child_run.error or f"subflow {nested.name} status {child_run.status}",
            )
        return replace(result, artifacts=list(dict.fromkeys(child_run.artifacts)))

    def _exec_output(self, node: FlowNode, bindings: _RunBindings, state: _PausedRun) -> NodeResult:
        exports = node.get("exports") or []
        exported: dict[str, Any] = {}
        artifact_ids: list[str] = []
        if isinstance(exports, (list, tuple)):
            for item in exports:
                name = str(item)
                if name.startswith("$"):
                    resolved = resolve_value(name, bindings)
                    exported[name] = resolved
                    continue
                result = state.results.get(name)
                if result is None:
                    raise FlowExecutionError(f"{node.id}: export {name!r} is not a known node")
                if result.outputs.get("artifact") is not None:
                    exported[name] = result.outputs["artifact"]
                else:
                    exported[name] = result.value
                artifact_ids.extend(
                    identifier for identifier in result.artifacts if identifier not in artifact_ids
                )
        outputs = {"value": exported, "exports": exported, "metrics": {}}
        return NodeResult(
            node_id=node.id,
            type=node.type,
            status="ok",
            value=exported,
            outputs=outputs,
            artifacts=artifact_ids,
        )

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _toolbox_hash_lookup(tools: Any) -> Callable[[str], str | None] | None:
        """Use a toolbox-like object's ``artifact`` method to resolve artifact hashes."""
        if tools is None or isinstance(tools, Mapping):
            return None
        method = getattr(tools, "artifact", None)
        if not callable(method):
            return None

        def lookup(artifact_id: str) -> str | None:
            try:
                meta = method(artifact_id, as_="meta")
            except TypeError:
                try:
                    meta = method(artifact_id)
                except Exception:
                    return None
            except Exception:
                return None
            if isinstance(meta, Mapping):
                sha = meta.get("sha256")
                if isinstance(sha, str):
                    return sha
            return None

        return lookup

    def _available_skills(self) -> Iterable[str] | None:
        skills = self.available_skills
        if skills is None:
            return None
        if hasattr(skills, "names") and callable(skills.names):
            names = skills.names()
            if isinstance(names, Iterable):
                return [str(name) for name in names]
        return skills

    def _coerce_graph(self, graph: FlowGraph | Mapping[str, Any] | str | Path) -> FlowGraph:
        if isinstance(graph, FlowGraph):
            return graph
        if isinstance(graph, Mapping):
            return FlowGraph.from_dict(graph)
        path = Path(graph)
        if path.exists():
            return load_flow(path)
        return load_flow(str(graph), self.flows_root)

    def _load_subflow(self, name: str, node: FlowNode) -> FlowGraph:
        candidate = self.flows.get(name)
        if isinstance(candidate, FlowGraph):
            return candidate
        if isinstance(candidate, Mapping):
            return FlowGraph.from_dict(candidate)
        try:
            return load_flow(name, self.flows_root)
        except FlowError as exc:
            raise FlowExecutionError(f"{node.id}: subflow {name!r} not found") from exc

    def _child_engine(self, *, depth: int | None = None) -> FlowEngine:
        return FlowEngine(
            tools=self.tools,
            config=self.config,
            run_context=self.run_context,
            clock=self.clock,
            timer=self.timer,
            flows=self.flows,
            flows_root=self.flows_root,
            agent_runner=self.agent_runner,
            panel_runner=self.panel_runner,
            approval_handler=self.approval_handler,
            event_sink=self.event_sink,
            artifact_hashes=self.artifact_hashes,
            enabled_tools=self.enabled_tools,
            available_skills=self.available_skills,
            max_workers=self.max_workers,
            scheduled=self.scheduled,
            depth=self.depth if depth is None else depth,
        )

    def _enabled_tools(self) -> Iterable[str] | None:
        if self.enabled_tools is not None:
            return self.enabled_tools
        config = self.config
        if config is None:
            return None
        try:
            if hasattr(config, "get"):
                tools = config.get("tools.enabled")
            elif isinstance(config, Mapping):
                tools = config.get("tools.enabled")
                if tools is None and isinstance(config.get("tools"), Mapping):
                    tools = config["tools"].get("enabled")
            else:
                return None
        except Exception:
            return None
        if isinstance(tools, (list, tuple, set, frozenset)):
            return [str(item) for item in tools]
        return None

    def _node_params(self, node: FlowNode) -> dict[str, Any]:
        params = node.get("params")
        if isinstance(params, Mapping):
            return dict(params)
        return {key: value for key, value in node.config.items() if key not in _RESERVED_NODE_KEYS}

    def _call_tool(self, name: str, params: dict[str, Any]) -> Any:
        if self.tools is None:
            raise FlowExecutionError(f"no tools injected for tool call {name!r}")
        entry: Any = None
        if isinstance(self.tools, Mapping):
            entry = self.tools.get(name)
        else:
            entry = getattr(self.tools, name, None)
        if entry is None:
            raise FlowExecutionError(f"tool {name!r} is not available")
        if callable(entry):
            result = entry(**params)
        elif hasattr(entry, "run") and callable(entry.run):
            result = entry.run(**params)
        elif hasattr(entry, "invoke") and callable(entry.invoke):
            result = entry.invoke(params)
        else:
            raise FlowExecutionError(f"tool {name!r} is not callable")
        if inspect.isawaitable(result):
            raise FlowExecutionError(f"tool {name!r} returned a coroutine; async is unsupported")
        return result

    def _is_active(
        self,
        node_id: str,
        incoming: Sequence[tuple[str, str | None]],
        results: Mapping[str, NodeResult],
    ) -> bool:
        if not incoming:
            return True
        for source_id, port in incoming:
            source = results.get(source_id)
            if source is None or source.status == "skipped":
                continue
            if source.status == "failed" and not source.branch_continue:
                continue
            selected = _selected_port(source)
            if port is None:
                if source.type in {"branch"} and selected is not None:
                    continue
                if (
                    source.type == "gate"
                    and source.status == "failed"
                    and not source.branch_continue
                ):
                    continue
                return True
            if selected is not None and port not in _port_aliases(selected):
                continue
            if source.type in {"gate", "branch"} and selected is None:
                continue
            return True
        return False

    def _node_budget_exceeded(
        self, node: FlowNode, flow: FlowGraph, cost: float, elapsed_ms: int
    ) -> bool:
        budget = node.get("budget")
        node_budget: dict[str, Any] = dict(budget) if isinstance(budget, Mapping) else {}
        for key in ("cost_usd", "wall_s"):
            if key in node.config:
                node_budget.setdefault(key, node.config[key])
        if (
            "cost_usd" in node_budget
            and isinstance(node_budget["cost_usd"], (int, float))
            and cost > float(node_budget["cost_usd"])
        ):
            return True
        if (
            "wall_s" in node_budget
            and isinstance(node_budget["wall_s"], (int, float))
            and elapsed_ms / 1000.0 > float(node_budget["wall_s"])
        ):
            return True
        # The flow-level budget is checked in _continue at every node boundary.
        return (
            node.type in {"agent", "panel"}
            and flow.budget.get("cost_usd") is not None
            and cost > float(flow.budget["cost_usd"])
        )

    def _collect_outputs(
        self, flow: FlowGraph, results: Mapping[str, NodeResult]
    ) -> dict[str, Any]:
        outputs: dict[str, Any] = {}
        output_nodes = [node for node in flow.nodes if node.type == "output"]
        for node in output_nodes:
            result = results.get(node.id)
            if result is not None and result.status == "ok" and isinstance(result.value, Mapping):
                outputs.update(result.value)
        if output_nodes:
            return outputs
        for node in flow.nodes:
            result = results.get(node.id)
            if result is None or result.status != "ok":
                continue
            exports = node.get("exports")
            if isinstance(exports, (list, tuple)):
                for name in exports:
                    if isinstance(name, str) and name in results:
                        target = results[name]
                        outputs[name] = (
                            target.outputs.get("artifact")
                            if target.outputs.get("artifact") is not None
                            else target.value
                        )
            elif result.status == "ok" and node.type in {
                "tool",
                "data",
                "agent",
                "panel",
                "map",
                "reduce",
                "loop",
                "subflow",
            }:
                outputs[node.id] = (
                    result.outputs.get("artifact")
                    if result.outputs.get("artifact") is not None
                    else result.value
                )
        return outputs

    def _headline_metrics(
        self, order: Sequence[str], results: Mapping[str, NodeResult]
    ) -> dict[str, Any]:
        for node_id in reversed(order):
            result = results.get(node_id)
            if result is not None and result.metrics:
                return dict(result.metrics)
        return {}

    def _collect_artifacts(self, results: Mapping[str, NodeResult]) -> list[str]:
        collected: list[str] = []
        for result in results.values():
            for identifier in result.artifacts:
                if identifier not in collected:
                    collected.append(identifier)
        return collected


def run_flow(
    graph: FlowGraph | Mapping[str, Any] | str | Path,
    *,
    tools: Any = None,
    config: Any = None,
    run_context: Mapping[str, Any] | None = None,
    **engine_kwargs: Any,
) -> FlowRun:
    """Convenience wrapper: construct a default engine and run one flow."""
    engine = FlowEngine(tools=tools, config=config, run_context=run_context, **engine_kwargs)
    return engine.run(graph, run_context=run_context)
