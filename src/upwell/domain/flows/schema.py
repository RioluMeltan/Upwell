"""Flow graph schema, validation, hashing and the on-disk flow file format."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from upwell.domain.core.errors import UpwellError
from upwell.domain.core.fs import atomic_write_text
from upwell.domain.core.hashing import hash_value

FLOW_SCHEMA = "upwell.flow.v1"
FLOW_FILE_SCHEMA = "upwell.flow.v1"

NODE_TYPES: tuple[str, ...] = (
    "tool",
    "data",
    "agent",
    "panel",
    "gate",
    "branch",
    "map",
    "reduce",
    "loop",
    "subflow",
    "human",
    "output",
)

GATE_OPS: tuple[str, ...] = (
    "<",
    "<=",
    ">",
    ">=",
    "==",
    "!=",
    "in",
    "not_in",
    "exists",
    "not_exists",
)
GATE_ON_FAIL: tuple[str, ...] = ("stop", "branch", "warn")
REDUCE_MODES: tuple[str, ...] = ("concat", "merge", "top_k", "vote")
DATA_CALLS: tuple[str, ...] = ("bars", "universe", "calendar")

NODE_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
MAX_SUBFLOW_DEPTH = 2


class FlowError(UpwellError):
    """Base class for deliberate flow failures."""


class FlowValidationError(FlowError):
    """A flow graph failed static validation; carries every issue found."""

    def __init__(self, issues: Iterable[str]) -> None:
        self.issues = list(issues)
        message = "invalid flow: " + "; ".join(self.issues)
        super().__init__(message)


class FlowExecutionError(FlowError):
    """A flow could not be executed."""


class FlowBindingError(FlowError):
    """A ``$run`` / ``$config`` / ``$nodes`` binding could not be resolved."""


class FlowNotFound(FlowError):
    """No flow file with that name exists."""


@dataclass(frozen=True, slots=True)
class FlowNode:
    id: str
    type: str
    config: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.id, "type": self.type}
        for key, value in self.config.items():
            if key not in {"id", "type"}:
                payload[key] = value
        return payload


def _normalise_edge(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, Mapping):
        source = raw.get("from") or raw.get("source") or raw.get("src")
        target = raw.get("to") or raw.get("target") or raw.get("dst")
        port = raw.get("port")
        if not isinstance(source, str) or not isinstance(target, str):
            raise FlowError(f"invalid edge: {raw!r}")
        edge = (source, target)
        return edge + (str(port),) if port is not None else edge
    if isinstance(raw, (list, tuple)) and len(raw) in {2, 3}:
        if not all(isinstance(item, str) for item in raw):
            raise FlowError(f"invalid edge: {raw!r}")
        return tuple(str(item) for item in raw)
    raise FlowError(f"invalid edge: {raw!r}")


@dataclass(frozen=True, slots=True)
class FlowGraph:
    name: str
    nodes: tuple[FlowNode, ...] = ()
    edges: tuple[tuple[str, ...], ...] = ()
    version: str = "0.1.0"
    schema: str = FLOW_SCHEMA
    seed: int | None = None
    budget: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FlowGraph:
        if not isinstance(data, Mapping):
            raise FlowError(
                "flow definition is not a JSON object; pass a mapping with schema and nodes"
            )
        schema = str(data.get("schema", FLOW_SCHEMA))
        if schema != FLOW_SCHEMA:
            raise FlowError(f"unsupported flow schema {schema!r}; expected {FLOW_SCHEMA!r}")
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise FlowError("flow is missing a name; set 'name' to a non-empty flow name")
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise FlowError("flow has no nodes; add at least one node to 'nodes'")
        nodes: list[FlowNode] = []
        for raw_node in raw_nodes:
            if not isinstance(raw_node, Mapping):
                raise FlowError(f"node must be an object: {raw_node!r}")
            node_id = raw_node.get("id")
            node_type = raw_node.get("type")
            if not isinstance(node_id, str) or not isinstance(node_type, str):
                raise FlowError(f"node requires string 'id' and 'type': {raw_node!r}")
            config = {
                str(key): value for key, value in raw_node.items() if key not in {"id", "type"}
            }
            nodes.append(FlowNode(id=node_id, type=node_type, config=config))
        raw_edges = data.get("edges") or []
        if not isinstance(raw_edges, list):
            raise FlowError("flow edges is not a list; pass a list of edge mappings")
        edges = tuple(_normalise_edge(raw) for raw in raw_edges)
        raw_budget = data.get("budget") or {}
        if not isinstance(raw_budget, Mapping):
            raise FlowError("flow budget is not an object; use a mapping of budget limits")
        raw_seed = data.get("seed")
        seed = int(raw_seed) if raw_seed is not None else None
        raw_metadata = data.get("metadata") or {}
        if not isinstance(raw_metadata, Mapping):
            raise FlowError("flow metadata is not an object; pass a mapping of metadata fields")
        return cls(
            name=name.strip(),
            version=str(data.get("version", "0.1.0")),
            schema=schema,
            seed=seed,
            budget={str(key): value for key, value in raw_budget.items()},
            nodes=tuple(nodes),
            edges=edges,
            metadata={str(key): value for key, value in raw_metadata.items()},
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "seed": self.seed,
            "budget": dict(self.budget),
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [list(edge) for edge in self.edges],
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    def _hash_payload(self) -> dict[str, Any]:
        """Graph identity: semantics only, independent of order, whitespace and metadata."""
        nodes = sorted(
            (node.to_dict() for node in self.nodes),
            key=lambda item: (str(item.get("id", "")), hash_value(item)),
        )
        edges = sorted(
            (list(edge) for edge in self.edges),
            key=lambda edge: tuple(edge) + ("",) * (3 - len(edge)),
        )
        return {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "seed": self.seed,
            "budget": dict(self.budget),
            "nodes": nodes,
            "edges": edges,
        }

    @property
    def graph_hash(self) -> str:
        return hash_value(self._hash_payload())

    def node(self, node_id: str) -> FlowNode | None:
        for candidate in self.nodes:
            if candidate.id == node_id:
                return candidate
        return None

    def node_ids(self) -> list[str]:
        return [node.id for node in self.nodes]

    def validate(
        self,
        *,
        enabled_tools: Iterable[str] | None = None,
        available_skills: Iterable[str] | None = None,
        config: Any = None,
    ) -> list[str]:
        return validate_flow(
            self,
            enabled_tools=enabled_tools,
            available_skills=available_skills,
            config=config,
        )

    def topological_order(self) -> list[str]:
        order, error = _topological_order(self.nodes, self.edges)
        if order is None:
            raise FlowValidationError([error or "flow contains a cycle"])
        return order


def _topological_order(
    nodes: tuple[FlowNode, ...], edges: tuple[tuple[str, ...], ...]
) -> tuple[list[str] | None, str | None]:
    index = {node.id: position for position, node in enumerate(nodes)}
    adjacency: dict[str, list[str]] = defaultdict(list)
    indegree: dict[str, int] = {node.id: 0 for node in nodes}
    for edge in edges:
        source, target = edge[0], edge[1]
        if source not in indegree or target not in indegree:
            continue
        adjacency[source].append(target)
        indegree[target] += 1
    ready = sorted(
        (node_id for node_id, degree in indegree.items() if degree == 0),
        key=lambda node_id: index[node_id],
    )
    order: list[str] = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for target in adjacency[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
        ready.sort(key=lambda node_id: index[node_id])
    if len(order) != len(nodes):
        cyclic = sorted(node_id for node_id, degree in indegree.items() if degree > 0)
        return None, f"cycle detected among nodes: {', '.join(cyclic)}"
    return order, None


def _config_lookup(config: Any, path: str) -> tuple[bool, Any]:
    """Resolve a dotted config path against a Config object or nested/flat mapping."""
    if config is None:
        return True, None
    if hasattr(config, "as_dict") and callable(config.as_dict):
        flat: dict[str, Any] = dict(config.as_dict())
        if path in flat:
            return True, flat[path]
        prefix = path + "."
        nested = {
            key[len(prefix) :]: value for key, value in flat.items() if key.startswith(prefix)
        }
        if nested:
            return True, nested
        return False, None
    if isinstance(config, Mapping):
        if path in config:
            return True, config[path]
        current: Any = config
        for part in path.split("."):
            if isinstance(current, Mapping) and part in current:
                current = current[part]
            else:
                prefix = path + "."
                if any(isinstance(key, str) and key.startswith(prefix) for key in config):
                    return True, {
                        str(key)[len(prefix) :]: value
                        for key, value in config.items()
                        if isinstance(key, str) and key.startswith(prefix)
                    }
                return False, None
        return True, current
    return True, None


def _config_has_path(config: Any, path: str) -> bool:
    if config is None:
        return True
    if hasattr(config, "as_dict") and callable(config.as_dict):
        return _config_lookup(config, path)[0]
    if isinstance(config, Mapping):
        return _config_lookup(config, path)[0]
    if hasattr(config, "explain"):
        return True
    return True


def _iter_bindings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        if value.startswith("$"):
            yield value
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _iter_bindings(key)
            yield from _iter_bindings(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_bindings(item)


def _validate_binding(
    binding: str,
    *,
    node: FlowNode,
    known_nodes: set[str],
    config: Any,
    allow_iteration_vars: bool,
) -> str | None:
    if binding == "$":
        return f"{node.id}: empty binding '$'"
    if binding.startswith("$nodes."):
        parts = binding.split(".")
        if len(parts) < 3 or not parts[1]:
            return f"{node.id}: malformed binding {binding!r}"
        target = parts[1]
        if target not in known_nodes:
            return f"{node.id}: binding {binding!r} references unknown node {target!r}"
        return None
    if binding.startswith("$run."):
        if not binding[len("$run.") :].strip("."):
            return f"{node.id}: malformed binding {binding!r}"
        return None
    if binding.startswith("$config."):
        path = binding[len("$config.") :]
        if not path.strip("."):
            return f"{node.id}: malformed binding {binding!r}"
        if not _config_has_path(config, path):
            return f"{node.id}: binding {binding!r} references unknown config key {path!r}"
        return None
    root = binding[1:].split(".", 1)[0]
    if root in {"item", "index", "loop", "map"}:
        if not allow_iteration_vars:
            return f"{node.id}: binding {binding!r} is only valid inside map/loop nodes"
        return None
    if root in known_nodes:
        return None
    return f"{node.id}: unknown binding {binding!r}"


def _validate_assert(node: FlowNode, assertion: Any, *, where: str, config: Any) -> list[str]:
    issues: list[str] = []
    if not isinstance(assertion, Mapping):
        return [f"{node.id}: {where} must be an object"]
    if "schema" in assertion and (
        not isinstance(assertion["schema"], str) or not assertion["schema"]
    ):
        issues.append(f"{node.id}: {where}.schema must be a non-empty string")
    if "metric" in assertion:
        metric = assertion.get("metric")
        if not isinstance(metric, str) or not metric.strip():
            issues.append(f"{node.id}: {where}.metric must be a non-empty string")
        op = assertion.get("op")
        if op not in GATE_OPS:
            issues.append(f"{node.id}: {where}.op {op!r} is not one of {GATE_OPS}")
        elif op not in {"exists", "not_exists"} and "value" not in assertion:
            issues.append(f"{node.id}: {where}.value is required for op {op!r}")
    if "assert" in assertion and isinstance(assertion["assert"], Mapping):
        issues.extend(_validate_assert(node, assertion["assert"], where=where, config=config))
    if "when" in assertion and isinstance(assertion["when"], Mapping):
        issues.extend(_validate_assert(node, assertion["when"], where=where, config=config))
    if (
        "metric" not in assertion
        and "schema" not in assertion
        and "assert" not in assertion
        and "when" not in assertion
    ):
        issues.append(f"{node.id}: {where} needs a 'metric' or 'schema'")
    return issues


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_budget(node: FlowNode, graph: FlowGraph) -> list[str]:
    issues: list[str] = []
    budget = node.get("budget")
    if budget is not None and not isinstance(budget, Mapping):
        issues.append(f"{node.id}: 'budget' must be an object")
        budget = None
    node_budget: dict[str, Any] = dict(budget) if isinstance(budget, Mapping) else {}
    for key in ("cost_usd", "wall_s"):
        if key in node.config:
            node_budget.setdefault(key, node.config[key])

    def present(payload: Mapping[str, Any], key: str) -> bool:
        value = payload.get(key)
        return value is None or _number(value)

    for key in ("cost_usd", "wall_s"):
        if key in node_budget and not present(node_budget, key):
            issues.append(f"{node.id}: budget {key!r} must be a number")
    effective_cost = node_budget.get("cost_usd", graph.budget.get("cost_usd"))
    effective_wall = node_budget.get("wall_s", graph.budget.get("wall_s"))
    if node.type in {"agent", "panel"}:
        if effective_cost is None or effective_wall is None:
            issues.append(
                f"{node.id}: {node.type} node requires cost_usd and wall_s caps "
                "(on the node or the flow budget)"
            )
        elif not _number(effective_cost) or not _number(effective_wall):
            issues.append(f"{node.id}: {node.type} budget caps must be numbers")
        elif float(effective_cost) < 0 or float(effective_wall) <= 0:
            issues.append(f"{node.id}: {node.type} budget caps must be positive")
    return issues


def validate_flow(
    graph: FlowGraph,
    *,
    enabled_tools: Iterable[str] | None = None,
    available_skills: Iterable[str] | None = None,
    config: Any = None,
) -> list[str]:
    """Static checks from docs/17-flows.md: cycles, bindings, tools, skills, gates, budgets."""
    issues: list[str] = []
    if graph.schema != FLOW_SCHEMA:
        issues.append(f"unsupported schema {graph.schema!r}; expected {FLOW_SCHEMA!r}")
    if not graph.name.strip():
        issues.append("flow name must not be empty")
    if not graph.version.strip():
        issues.append("flow version must not be empty")
    if graph.seed is not None and (not isinstance(graph.seed, int) or isinstance(graph.seed, bool)):
        issues.append("flow seed must be an integer or null")
    if not isinstance(graph.budget, Mapping):
        issues.append("flow budget must be an object")
    else:
        for key in ("cost_usd", "wall_s"):
            if key in graph.budget and not _number(graph.budget[key]):
                issues.append(f"flow budget {key!r} must be a number")
            elif key in graph.budget and float(graph.budget[key]) < 0:
                issues.append(f"flow budget {key!r} must not be negative")
    if not graph.nodes:
        issues.append("flow requires at least one node")

    tool_set = set(enabled_tools) if enabled_tools is not None else None
    if available_skills is not None and hasattr(available_skills, "names"):
        available_skills = available_skills.names()
    skill_set = set(available_skills) if available_skills is not None else None
    known_nodes = {node.id for node in graph.nodes}
    seen: set[str] = set()
    for node in graph.nodes:
        if not node.id:
            issues.append("node id must not be empty")
            continue
        if not NODE_ID_RE.fullmatch(node.id):
            issues.append(f"{node.id}: invalid node id (use letters, digits, _ and -)")
        if node.id in seen:
            issues.append(f"{node.id}: duplicate node id")
        seen.add(node.id)

    for edge in graph.edges:
        if len(edge) not in {2, 3}:
            issues.append(f"malformed edge {edge!r}")
            continue
        source, target = edge[0], edge[1]
        if source not in known_nodes:
            issues.append(f"edge {source!r} -> {target!r}: unknown source node {source!r}")
        if target not in known_nodes:
            issues.append(f"edge {source!r} -> {target!r}: unknown target node {target!r}")

    _, cycle_error = _topological_order(graph.nodes, graph.edges)
    if cycle_error:
        issues.append(cycle_error)

    for node in graph.nodes:
        if node.type not in NODE_TYPES:
            issues.append(
                f"{node.id}: unknown node type {node.type!r}; expected one of {NODE_TYPES}"
            )
            continue
        issues.extend(_validate_budget(node, graph))
        if node.type == "tool":
            tool_name = node.get("tool")
            if not isinstance(tool_name, str) or not tool_name.strip():
                issues.append(f"{node.id}: tool node requires a 'tool' name")
            else:
                if tool_set is not None and tool_name not in tool_set:
                    issues.append(f"{node.id}: tool {tool_name!r} is not in tools.enabled")
                if tool_name == "exec" and node.get("unsafe") is not True:
                    issues.append(f"{node.id}: exec is unsafe and must be marked unsafe: true")
        elif node.type == "data":
            call = node.get("call") or node.get("what") or node.get("kind") or "bars"
            if call not in DATA_CALLS:
                issues.append(f"{node.id}: data node call {call!r} must be one of {DATA_CALLS}")
            if tool_set is not None and str(call) not in tool_set:
                issues.append(f"{node.id}: tool {call!r} is not in tools.enabled")
        elif node.type in {"agent", "panel"}:
            if node.type == "agent":
                goal = node.get("goal")
                if not isinstance(goal, str) or not goal.strip():
                    issues.append(f"{node.id}: agent node requires a non-empty 'goal'")
            if node.type == "panel":
                mode = node.get("mode")
                if not isinstance(mode, str) or not mode.strip():
                    issues.append(f"{node.id}: panel node requires a non-empty 'mode'")
            if skill_set is not None:
                skill_names: list[str] = []
                raw_skill = node.get("skill")
                if isinstance(raw_skill, str):
                    skill_names.append(raw_skill)
                raw_skills = node.get("skills")
                if isinstance(raw_skills, (list, tuple)):
                    skill_names.extend(str(item) for item in raw_skills)
                for skill_name in skill_names:
                    if skill_name not in skill_set:
                        issues.append(f"{node.id}: skill {skill_name!r} is not available")
            allowlist = node.get("tools") or node.get("tool_allowlist")
            if isinstance(allowlist, (list, tuple)) and tool_set is not None:
                for tool_name in allowlist:
                    if str(tool_name) not in tool_set:
                        issues.append(
                            f"{node.id}: allowed tool {tool_name!r} is not in tools.enabled"
                        )
        elif node.type == "gate":
            input_id = node.get("input")
            if not isinstance(input_id, str) or input_id not in known_nodes:
                issues.append(f"{node.id}: gate input {input_id!r} is not a known node")
            raw_assert = node.get("assert")
            if raw_assert is None:
                issues.append(f"{node.id}: gate requires an 'assert'")
            elif isinstance(raw_assert, list):
                if not raw_assert:
                    issues.append(f"{node.id}: gate 'assert' list must not be empty")
                for index, item in enumerate(raw_assert):
                    issues.extend(
                        _validate_assert(node, item, where=f"assert[{index}]", config=config)
                    )
            else:
                issues.extend(_validate_assert(node, raw_assert, where="assert", config=config))
            on_fail = node.get("on_fail", "stop")
            if on_fail not in GATE_ON_FAIL:
                issues.append(f"{node.id}: gate on_fail {on_fail!r} must be one of {GATE_ON_FAIL}")
        elif node.type == "branch":
            input_id = node.get("input")
            if not isinstance(input_id, str) or input_id not in known_nodes:
                issues.append(f"{node.id}: branch input {input_id!r} is not a known node")
            branches = node.get("branches")
            if branches is not None:
                if not isinstance(branches, list) or not branches:
                    issues.append(f"{node.id}: branch 'branches' must be a non-empty list")
                else:
                    for index, branch in enumerate(branches):
                        if not isinstance(branch, Mapping):
                            issues.append(f"{node.id}: branch[{index}] must be an object")
                            continue
                        when = branch.get("when") or branch.get("assert") or branch
                        issues.extend(
                            _validate_assert(node, when, where=f"branches[{index}]", config=config)
                        )
            elif node.get("when") or node.get("condition"):
                condition = node.get("when") or node.get("condition")
                issues.extend(_validate_assert(node, condition, where="condition", config=config))
            elif "metric" in node.config or "schema" in node.config:
                issues.extend(_validate_assert(node, node.config, where="branch", config=config))
            else:
                issues.append(
                    f"{node.id}: branch requires 'branches', 'when'/'condition' or metric/op/value"
                )
        elif node.type == "map":
            if not any(key in node.config for key in ("over", "items", "input")):
                issues.append(f"{node.id}: map node requires 'over' (or 'items'/'input')")
            max_parallel = node.get("max_parallel")
            if max_parallel is not None and (
                not isinstance(max_parallel, int)
                or isinstance(max_parallel, bool)
                or max_parallel < 1
            ):
                issues.append(f"{node.id}: map max_parallel must be a positive integer")
            if not any(key in node.config for key in ("tool", "body", "subflow", "flow")):
                issues.append(f"{node.id}: map node requires a 'tool', 'body' or 'subflow'")
            over = node.get("over")
            if isinstance(over, str) and over in known_nodes:
                pass
        elif node.type == "reduce":
            if not any(key in node.config for key in ("input", "inputs")):
                issues.append(f"{node.id}: reduce node requires 'input' or 'inputs'")
            mode = node.get("mode", "concat")
            if mode not in REDUCE_MODES:
                issues.append(f"{node.id}: reduce mode {mode!r} must be one of {REDUCE_MODES}")
        elif node.type == "loop":
            max_iter = node.get("max_iter")
            if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
                issues.append(f"{node.id}: loop requires a positive integer 'max_iter'")
            if not any(key in node.config for key in ("tool", "body", "subflow", "flow")):
                issues.append(f"{node.id}: loop node requires a 'tool', 'body' or 'subflow'")
        elif node.type == "subflow":
            if not any(key in node.config for key in ("flow", "graph")):
                issues.append(f"{node.id}: subflow node requires 'flow' or 'graph'")
        elif node.type == "output":
            exports = node.get("exports")
            if not isinstance(exports, (list, tuple)):
                issues.append(f"{node.id}: output node requires an 'exports' list")
            else:
                for item in exports:
                    if not isinstance(item, str) or not item:
                        issues.append(f"{node.id}: output export must be a node id or binding")
        allow_iteration = node.type in {"map", "loop"}
        for binding in _iter_bindings(node.config):
            message = _validate_binding(
                binding,
                node=node,
                known_nodes=known_nodes,
                config=config,
                allow_iteration_vars=allow_iteration,
            )
            if message:
                issues.append(message)
    return issues


def load_flow(
    path_or_name: str | Path, root: str | Path = ".", *, flows_dir: str = "flows"
) -> FlowGraph:
    candidate = Path(path_or_name)
    if not candidate.exists():
        name = str(path_or_name)
        if not name.endswith(".json"):
            name += ".json"
        candidate = Path(root) / flows_dir / name
    if not candidate.exists():
        raise FlowNotFound(f"flow not found: {path_or_name}")
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FlowError(f"flow file {candidate} is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise FlowError(f"flow file {candidate} must contain a JSON object")
    return FlowGraph.from_dict(payload)


def save_flow(
    graph: FlowGraph | Mapping[str, Any],
    root: str | Path = ".",
    *,
    flows_dir: str = "flows",
    validate: bool = True,
    enabled_tools: Iterable[str] | None = None,
    available_skills: Iterable[str] | None = None,
    config: Any = None,
) -> Path:
    """Validate (unless disabled) and write ``flows/<name>.json`` as readable JSON."""
    flow = graph if isinstance(graph, FlowGraph) else FlowGraph.from_dict(graph)
    if validate:
        issues = flow.validate(
            enabled_tools=enabled_tools,
            available_skills=available_skills,
            config=config,
        )
        if issues:
            raise FlowValidationError(issues)
    directory = Path(root) / flows_dir
    target = directory / f"{flow.name}.json"
    text = json.dumps(flow.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_write_text(target, text)
    return target


def list_flows(root: str | Path = ".", *, flows_dir: str = "flows") -> list[dict[str, Any]]:
    """List saved flow files with their hash and static validity."""
    directory = Path(root) / flows_dir
    if not directory.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json"), key=lambda item: item.name.lower()):
        try:
            flow = load_flow(path)
            errors = flow.validate()
            rows.append(
                {
                    "name": flow.name,
                    "version": flow.version,
                    "graph_hash": flow.graph_hash,
                    "schema": flow.schema,
                    "nodes": len(flow.nodes),
                    "path": path.as_posix(),
                    "valid": not errors,
                    "errors": errors,
                }
            )
        except FlowError as exc:
            rows.append(
                {
                    "name": path.stem,
                    "version": None,
                    "graph_hash": None,
                    "schema": None,
                    "nodes": 0,
                    "path": path.as_posix(),
                    "valid": False,
                    "errors": [str(exc)],
                }
            )
    return rows
