"""The telemetry registry: every measured number lives here.

Eleven namespaces (``quant``, ``run``, ``agent``, ``model``, ``tool``, ``mcp``,
``data``, ``retrieval``, ``panel``, ``flow``, ``cache``) plus a ``custom``
extension namespace. Every metric is declared once with a fixed shape, and
every point carries ``run_id``, ``agent_id``, ``node_id`` and ``call_id`` so
spend and work roll up four ways without double counting.

The module is deliberately plain stdlib and framework-free. Plain functions
plus a small :class:`Recorder` are the surface a future ``stats`` tool and
CLI call; persistence is one JSONL file per run under
``runs/<run_id>/metrics.jsonl``. Ledger reconciliation compares recorded
``run.*`` spend/tokens with ``runs/ledger.jsonl`` to the cent.
"""

from __future__ import annotations

import csv
import inspect
import io
import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from upwell.domain.core.clock import Clock, SystemClock
from upwell.domain.core.errors import ConfigError
from upwell.domain.core.hashing import canonical_json, hash_value
from upwell.domain.core.ledger import Ledger, Run

SCHEMA = "upwell.metrics.v1"
NAMESPACES = (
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
)
CUSTOM_NAMESPACE = "custom"
KINDS = ("counter", "gauge", "histogram", "duration", "rate")
SCOPES = ("run", "agent", "tool", "model", "data", "cache", "panel", "flow", "retrieval")
RETENTIONS = ("run", "project", "lifetime")
ROLLUP_KEYS = ("run_id", "agent_id", "node_id", "call_id", "name")
AGGREGATIONS = ("sum", "mean", "last", "min", "max", "count")

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*(?:/[a-z0-9_]+)?)+$")

MetricValue = float | int | str | None
CustomMetricFunc = Callable[[Any, Any], Any]


@dataclass(frozen=True, slots=True)
class MetricSpec:
    name: str
    kind: str
    unit: str
    scope: str
    source: str
    retention: str
    description: str = ""
    custom: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "unit": self.unit,
            "scope": self.scope,
            "source": self.source,
            "retention": self.retention,
            "description": self.description,
            "custom": self.custom,
        }


@dataclass(frozen=True, slots=True)
class MetricPoint:
    run_id: str
    ts: str
    name: str
    value: MetricValue
    unit: str | None = None
    agent_id: str | None = None
    node_id: str | None = None
    call_id: str | None = None
    tags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "ts": self.ts,
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "agent_id": self.agent_id,
            "node_id": self.node_id,
            "call_id": self.call_id,
            "tags": dict(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetricPoint:
        return cls(
            run_id=str(data["run_id"]),
            ts=str(data["ts"]),
            name=str(data["name"]),
            value=data.get("value"),
            unit=data.get("unit"),
            agent_id=data.get("agent_id"),
            node_id=data.get("node_id"),
            call_id=data.get("call_id"),
            tags=dict(data.get("tags") or {}),
        )


@dataclass(frozen=True, slots=True)
class CustomMetric:
    name: str
    spec: MetricSpec
    fn: CustomMetricFunc
    sha256: str

    def to_manifest_row(self) -> dict[str, str]:
        return {"name": self.name, "sha256": self.sha256}


_SPECS: dict[str, MetricSpec] = {}
_CUSTOM: dict[str, CustomMetric] = {}


def _validate_spec(
    name: str,
    *,
    kind: str,
    unit: str,
    scope: str,
    source: str,
    retention: str,
) -> None:
    if not _NAME_RE.match(name):
        raise ConfigError(f"invalid metric name {name!r}; expected namespace.metric")
    namespace = name.split(".", 1)[0]
    if namespace not in NAMESPACES and namespace != CUSTOM_NAMESPACE:
        raise ConfigError(
            f"unknown metric namespace {namespace!r} for {name!r}; "
            f"expected one of {', '.join(NAMESPACES)} or {CUSTOM_NAMESPACE}"
        )
    if kind not in KINDS:
        raise ConfigError(f"unknown metric kind {kind!r}; expected one of {KINDS}")
    if scope not in SCOPES:
        raise ConfigError(f"unknown metric scope {scope!r}; expected one of {SCOPES}")
    if retention not in RETENTIONS:
        raise ConfigError(f"unknown metric retention {retention!r}; expected one of {RETENTIONS}")
    if not unit:
        raise ConfigError(f"metric {name!r} needs a unit")
    if not source:
        raise ConfigError(f"metric {name!r} needs a source")


def declare(
    name: str,
    *,
    kind: str,
    unit: str,
    scope: str,
    source: str = "upwell",
    retention: str = "run",
    description: str = "",
    custom: bool = False,
) -> MetricSpec:
    """Declare a metric once. Re-declaring the same shape is idempotent."""
    _validate_spec(
        name,
        kind=kind,
        unit=unit,
        scope=scope,
        source=source,
        retention=retention,
    )
    spec = MetricSpec(
        name=name,
        kind=kind,
        unit=unit,
        scope=scope,
        source=source,
        retention=retention,
        description=description,
        custom=custom,
    )
    existing = _SPECS.get(name)
    if existing is not None:
        if (
            existing.kind,
            existing.unit,
            existing.scope,
            existing.source,
            existing.retention,
            existing.custom,
        ) != (kind, unit, scope, source, retention, custom):
            raise ConfigError(f"metric {name!r} is already declared with a different shape")
        return existing
    _SPECS[name] = spec
    return spec


def get_spec(name: str) -> MetricSpec:
    spec = _SPECS.get(name)
    if spec is None:
        raise ConfigError(f"metric {name!r} is not in the registry; declare it first")
    return spec


def declared_metrics(namespace: str | None = None) -> dict[str, dict[str, Any]]:
    """The registry as plain dicts, optionally filtered to one namespace."""
    return {
        name: spec.to_dict()
        for name, spec in sorted(_SPECS.items())
        if namespace is None or name.split(".", 1)[0] == namespace
    }


def _function_hash(name: str, fn: CustomMetricFunc) -> str:
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        source = ""
    return hash_value(
        {
            "name": name,
            "module": getattr(fn, "__module__", ""),
            "qualname": getattr(fn, "__qualname__", ""),
            "source": source,
        }
    )


def register(
    name: str,
    *,
    kind: str,
    unit: str,
    scope: str,
    source: str = "custom",
    retention: str = "run",
    description: str = "",
) -> Callable[[CustomMetricFunc], CustomMetricFunc]:
    """Decorator registering a custom metric evaluated at result assembly."""
    if name in _SPECS and name not in _CUSTOM:
        spec = _SPECS[name]
        if not spec.custom:
            raise ConfigError(f"metric {name!r} is a built-in; choose a custom.* name")
    spec = declare(
        name,
        kind=kind,
        unit=unit,
        scope=scope,
        source=source,
        retention=retention,
        description=description,
        custom=True,
    )

    def decorator(fn: CustomMetricFunc) -> CustomMetricFunc:
        if not callable(fn):
            raise ConfigError(f"custom metric {name!r} must be callable")
        if name in _CUSTOM:
            raise ConfigError(f"custom metric {name!r} is already registered")
        _CUSTOM[name] = CustomMetric(
            name=name,
            spec=spec,
            fn=fn,
            sha256=_function_hash(name, fn),
        )
        return fn

    return decorator


def unregister(name: str) -> None:
    """Remove a custom metric registration (useful for tests and plugins)."""
    if name in _CUSTOM:
        del _CUSTOM[name]
        existing = _SPECS.get(name)
        if existing is not None and existing.custom:
            del _SPECS[name]


def clear_custom() -> None:
    """Clear all custom registrations."""
    for name in list(_CUSTOM):
        unregister(name)


def custom_manifest() -> list[dict[str, str]]:
    return [_CUSTOM[name].to_manifest_row() for name in sorted(_CUSTOM)]


def evaluate_custom(
    result: Any,
    run: Any,
    *,
    recorder: Recorder | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate every custom metric; failures become null plus an error count."""
    values: dict[str, Any] = {}
    errors: list[dict[str, str]] = []
    for name in sorted(_CUSTOM):
        metric = _CUSTOM[name]
        value: Any = None
        try:
            raw = metric.fn(result, run)
            if raw is None:
                value = None
            elif isinstance(raw, bool):
                value = int(raw)
            elif isinstance(raw, (int, float)):
                if not math.isfinite(float(raw)):
                    raise ValueError(
                        "custom metric returned NaN or infinity; return a finite number or None"
                    )
                value = raw
            elif isinstance(raw, str):
                value = raw
            else:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError(
                        "custom metric returned NaN or infinity; return a finite number or None"
                    )
        except Exception as exc:  # isolated: one bad metric never kills a run
            errors.append(
                {
                    "name": name,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            value = None
        values[name] = value
        if recorder is not None:
            resolved_run = (
                run_id
                or getattr(run, "run_id", None)
                or getattr(result, "run_id", None)
                or recorder.run_id
            )
            recorder.record(
                name,
                value,
                run_id=str(resolved_run) if resolved_run is not None else None,
                tags={"custom": True},
            )
    if recorder is not None and errors:
        resolved_run = (
            run_id
            or getattr(run, "run_id", None)
            or getattr(result, "run_id", None)
            or recorder.run_id
        )
        recorder.record(
            "custom.errors",
            len(errors),
            run_id=str(resolved_run) if resolved_run is not None else None,
        )
    return {
        "values": values,
        "errors": errors,
        "error_count": len(errors),
        "manifest": custom_manifest(),
    }


def _recordable_value(value: Any) -> MetricValue:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ConfigError("metric contains NaN or infinity; record only finite values")
        return value
    if isinstance(value, str):
        return value
    raise ConfigError(f"unsupported metric value type: {type(value).__name__}")


class Recorder:
    """Append metric points to a run's JSONL file and query them back."""

    def __init__(
        self,
        root: str | Path = ".",
        *,
        run_id: str | None = None,
        path: str | Path | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.root = Path(root)
        self.run_id = run_id
        self.clock = clock or SystemClock()
        if path is not None:
            self.path = Path(path)
        elif run_id is not None:
            self.path = self.root / "runs" / run_id / "metrics.jsonl"
        else:
            self.path = self.root / "runs" / "metrics.jsonl"

    def record(
        self,
        name: str,
        value: Any,
        *,
        run_id: str | None = None,
        agent_id: str | None = None,
        node_id: str | None = None,
        call_id: str | None = None,
        ts: str | None = None,
        tags: Mapping[str, Any] | None = None,
        unit: str | None = None,
        kind: str | None = None,
    ) -> MetricPoint:
        spec = get_spec(name)
        if kind is not None and kind != spec.kind:
            raise ConfigError(f"metric {name!r} is declared as {spec.kind!r}, not {kind!r}")
        resolved_run = run_id or self.run_id
        if not resolved_run:
            raise ConfigError("metric point has no run_id; pass the run that produced it")
        point = MetricPoint(
            run_id=str(resolved_run),
            ts=ts or self.clock.iso(),
            name=name,
            value=_recordable_value(value),
            unit=unit or spec.unit,
            agent_id=agent_id,
            node_id=node_id,
            call_id=call_id,
            tags=dict(tags or {}),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as handle:
            handle.write(canonical_json(point.to_dict()) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        return point

    def query(
        self,
        *,
        name: str | None = None,
        namespace: str | None = None,
        run_id: str | None = None,
        agent_id: str | None = None,
        node_id: str | None = None,
        call_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[MetricPoint]:
        records = _load_file(self.path)
        return query(
            records,
            name=name,
            namespace=namespace,
            run_id=run_id,
            agent_id=agent_id,
            node_id=node_id,
            call_id=call_id,
            since=since,
            until=until,
        )

    def rollup(
        self,
        *,
        by: str | Sequence[str] = "run_id",
        metric: str | None = None,
        agg: str | None = None,
        namespace: str | None = None,
        run_id: str | None = None,
    ) -> dict[Any, dict[str, Any]]:
        records = self.query(run_id=run_id, namespace=namespace)
        return rollup(records, by=by, metric=metric, agg=agg)

    def export(self, fmt: str = "jsonl", *, path: str | Path | None = None) -> str:
        return export(self.query(), fmt=fmt, path=path)


def _load_file(path: Path) -> list[MetricPoint]:
    if not path.exists():
        return []
    points: list[MetricPoint] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            points.append(MetricPoint.from_dict(json.loads(line)))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return points


def _metric_paths(root_or_path: str | Path) -> list[Path]:
    target = Path(root_or_path)
    if target.is_file():
        return [target]
    paths: list[Path] = []
    runs_dir = target / "runs"
    if runs_dir.is_dir():
        paths.append(runs_dir / "metrics.jsonl")
        paths.append(runs_dir / "ledger_metrics.jsonl")
        for child in sorted(runs_dir.iterdir()):
            if child.is_dir():
                candidate = child / "metrics.jsonl"
                if candidate.exists():
                    paths.append(candidate)
    elif target.suffix == ".jsonl":
        return [target] if target.exists() else []
    return [candidate for candidate in paths if candidate.exists()]


def load_metrics(root_or_path: str | Path = ".") -> list[MetricPoint]:
    """Load points from one file or every metrics file under ``runs/``."""
    records: list[MetricPoint] = []
    for path in _metric_paths(root_or_path):
        records.extend(_load_file(path))
    return records


def _matches(
    point: MetricPoint,
    *,
    name: str | None,
    namespace: str | None,
    run_id: str | None,
    agent_id: str | None,
    node_id: str | None,
    call_id: str | None,
    since: str | None,
    until: str | None,
) -> bool:
    if name is not None and point.name != name:
        return False
    if namespace is not None and not point.name.startswith(f"{namespace}."):
        return False
    if run_id is not None and point.run_id != run_id:
        return False
    if agent_id is not None and point.agent_id != agent_id:
        return False
    if node_id is not None and point.node_id != node_id:
        return False
    if call_id is not None and point.call_id != call_id:
        return False
    if since is not None and point.ts < since:
        return False
    return not (until is not None and point.ts > until)


def query(
    records: Sequence[MetricPoint] | str | Path,
    *,
    name: str | None = None,
    namespace: str | None = None,
    run_id: str | None = None,
    agent_id: str | None = None,
    node_id: str | None = None,
    call_id: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> list[MetricPoint]:
    """Filter points by namespace, metric and the four attribution ids."""
    points = load_metrics(records) if isinstance(records, (str, Path)) else list(records)
    return [
        point
        for point in points
        if _matches(
            point,
            name=name,
            namespace=namespace,
            run_id=run_id,
            agent_id=agent_id,
            node_id=node_id,
            call_id=call_id,
            since=since,
            until=until,
        )
    ]


def _numeric(value: MetricValue) -> float | int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return value
    return None


def _aggregate(
    points: Sequence[MetricPoint],
    *,
    agg: str,
    default_kind: str | None,
) -> Any:
    if not points:
        return None
    ordered = sorted(points, key=lambda point: point.ts)
    if agg == "count":
        return len(ordered)
    if agg == "last":
        return ordered[-1].value
    values = [numeric for point in ordered if (numeric := _numeric(point.value)) is not None]
    if not values:
        return None
    if agg == "sum":
        return sum(values)
    if agg == "mean":
        return sum(values) / len(values)
    if agg == "min":
        return min(values)
    if agg == "max":
        return max(values)
    raise ConfigError(f"unknown rollup aggregation {agg!r}; expected one of {AGGREGATIONS}")


def rollup(
    records: Sequence[MetricPoint] | str | Path,
    *,
    by: str | Sequence[str] = "run_id",
    metric: str | None = None,
    agg: str | None = None,
    namespace: str | None = None,
) -> dict[Any, dict[str, Any]]:
    """Roll points up by run/agent/node/call/name into per-group metric totals.

    Counters, durations, rates and histograms sum by default; gauges keep the
    latest value unless ``agg`` is given explicitly.
    """
    keys = [by] if isinstance(by, str) else list(by)
    if not keys:
        raise ConfigError("metric rollup has no grouping key; pass at least one key to group by")
    unknown = [key for key in keys if key not in ROLLUP_KEYS]
    if unknown:
        raise ConfigError(f"unknown rollup key(s) {unknown}; expected one of {ROLLUP_KEYS}")
    if agg is not None and agg not in AGGREGATIONS:
        raise ConfigError(f"unknown rollup aggregation {agg!r}; expected one of {AGGREGATIONS}")
    points = query(records, namespace=namespace, name=metric)
    grouped: dict[Any, dict[str, list[MetricPoint]]] = {}
    for point in points:
        key_tuple = tuple(str(getattr(point, key)) for key in keys)
        key: Any = key_tuple[0] if len(key_tuple) == 1 else key_tuple
        grouped.setdefault(key, {}).setdefault(point.name, []).append(point)
    result: dict[Any, dict[str, Any]] = {}
    for key, metrics in grouped.items():
        rolled: dict[str, Any] = {}
        for name, metric_points in sorted(metrics.items()):
            spec = _SPECS.get(name)
            default_kind = spec.kind if spec is not None else None
            resolved_agg = agg or ("last" if default_kind == "gauge" else "sum")
            rolled[name] = _aggregate(
                metric_points,
                agg=resolved_agg,
                default_kind=default_kind,
            )
        result[key] = rolled
    return result


def wide_rows(records: Sequence[MetricPoint] | str | Path) -> list[dict[str, Any]]:
    """One flattened row per run: run_id, ts and latest/aggregated metric values."""
    points = load_metrics(records) if isinstance(records, (str, Path)) else list(records)
    by_run: dict[str, list[MetricPoint]] = {}
    for point in points:
        by_run.setdefault(point.run_id, []).append(point)
    rows: list[dict[str, Any]] = []
    for run_id in sorted(by_run):
        run_points = by_run[run_id]
        flat: dict[str, Any] = {
            "run_id": run_id,
            "ts": max(point.ts for point in run_points),
        }
        grouped: dict[str, list[MetricPoint]] = {}
        for point in run_points:
            grouped.setdefault(point.name, []).append(point)
        for name in sorted(grouped):
            spec = _SPECS.get(name)
            default_agg = "last" if spec is not None and spec.kind == "gauge" else "sum"
            flat[name] = _aggregate(
                grouped[name],
                agg=default_agg,
                default_kind=spec.kind if spec is not None else None,
            )
        rows.append(flat)
    return rows


def _prometheus_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_:]", "_", name)
    if cleaned and cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


def _prometheus_labels(point: MetricPoint) -> str:
    labels: list[tuple[str, str]] = []
    for key in ("run_id", "agent_id", "node_id", "call_id"):
        value = getattr(point, key)
        if value is not None:
            labels.append((key, str(value)))
    for key, value in sorted(point.tags.items()):
        labels.append((str(key), str(value)))
    if not labels:
        return ""
    escaped = [
        f'{key}="{value.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
        for key, value in labels
    ]
    return "{" + ",".join(escaped) + "}"


def export(
    records: Sequence[MetricPoint] | str | Path,
    fmt: str = "jsonl",
    *,
    path: str | Path | None = None,
) -> str:
    """Export points as JSONL, CSV, JSON or a Prometheus text block."""
    points = load_metrics(records) if isinstance(records, (str, Path)) else list(records)
    normalized = fmt.strip().lower()
    if normalized in {"jsonl", "ndjson"}:
        text = "\n".join(canonical_json(point.to_dict()).decode("utf-8") for point in points)
        if text:
            text += "\n"
    elif normalized == "json":
        text = json.dumps([point.to_dict() for point in points], indent=2, sort_keys=True) + "\n"
    elif normalized == "csv":
        buffer = io.StringIO(newline="")
        fieldnames = [
            "run_id",
            "ts",
            "name",
            "value",
            "unit",
            "agent_id",
            "node_id",
            "call_id",
            "tags",
        ]
        writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for point in points:
            row = point.to_dict()
            row["tags"] = json.dumps(point.tags, sort_keys=True, separators=(",", ":"))
            writer.writerow({key: row.get(key) for key in fieldnames})
        text = buffer.getvalue()
    elif normalized in {"prometheus", "prom"}:
        lines: list[str] = []
        grouped: dict[str, list[MetricPoint]] = {}
        for point in points:
            grouped.setdefault(point.name, []).append(point)
        for name in sorted(grouped):
            spec = _SPECS.get(name)
            unit = spec.unit if spec is not None else "unknown"
            kind = spec.kind if spec is not None else "gauge"
            prom_name = _prometheus_name(name)
            prom_type = "counter" if kind == "counter" else "gauge"
            lines.append(f"# HELP {prom_name} {name} ({unit})")
            lines.append(f"# TYPE {prom_name} {prom_type}")
            for point in sorted(grouped[name], key=lambda item: (item.ts, item.run_id)):
                number = _numeric(point.value)
                if number is None:
                    continue
                formatted = format(float(number), ".12g")
                lines.append(f"{prom_name}{_prometheus_labels(point)} {formatted}")
        text = "\n".join(lines)
        if text:
            text += "\n"
    else:
        raise ConfigError(f"unknown export format {fmt!r}; expected jsonl, csv, json or prometheus")
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")
    return text


def to_payload(
    records: Sequence[MetricPoint] | str | Path,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build the ``upwell.metrics.v1`` metrics artifact payload."""
    points = load_metrics(records) if isinstance(records, (str, Path)) else list(records)
    if run_id is not None:
        points = [point for point in points if point.run_id == run_id]
    return {
        "schema": SCHEMA,
        "kind": "metrics",
        "run_id": run_id,
        "wide": wide_rows(points),
        "long": [point.to_dict() for point in points],
        "custom_metrics": custom_manifest(),
    }


def payload_sha256(payload: Mapping[str, Any]) -> str:
    return hash_value(dict(payload))


def _to_cents(value: float) -> int:
    return int(round(float(value) * 100.0))


def _metric_sum(points: Sequence[MetricPoint], name: str) -> float:
    total = 0.0
    for point in points:
        if point.name != name:
            continue
        number = _numeric(point.value)
        if number is not None:
            total += float(number)
    return total


def _prefer_metric(
    points: Sequence[MetricPoint],
    primary: Sequence[str],
    fallback: Sequence[str],
) -> float:
    if any(point.name in primary for point in points):
        return sum(_metric_sum(points, name) for name in primary)
    return sum(_metric_sum(points, name) for name in fallback)


def _ledger_totals(runs: Sequence[Run]) -> dict[str, Any]:
    spend = sum(float(run.spend_usd or 0.0) for run in runs)
    tokens_in = sum(int((run.tokens or {}).get("in", 0) or 0) for run in runs)
    tokens_out = sum(int((run.tokens or {}).get("out", 0) or 0) for run in runs)
    return {
        "runs": len(runs),
        "artifacts": sum(len(run.artifacts) for run in runs),
        "calls": sum(int(run.calls or 0) for run in runs),
        "spend_usd": spend,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens": tokens_in + tokens_out,
    }


def _telemetry_totals(points: Sequence[MetricPoint]) -> dict[str, Any]:
    spend = _prefer_metric(points, ["run.cost_usd"], ["agent.cost_usd", "model.cost"])
    tokens_in = _prefer_metric(points, ["run.tokens_in"], ["agent.tokens_in"])
    tokens_out = _prefer_metric(points, ["run.tokens_out"], ["agent.tokens_out"])
    tokens_fallback = _prefer_metric(
        points,
        ["run.tokens"],
        ["agent.tokens", "model.tokens"],
    )
    tokens = tokens_in + tokens_out if (tokens_in or tokens_out) else tokens_fallback
    return {
        "runs": len({point.run_id for point in points}),
        "artifacts": _metric_sum(points, "run.artifacts"),
        "calls": _metric_sum(points, "run.tool_calls"),
        "spend_usd": spend,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens": tokens,
    }


def reconcile_ledger(
    root: str | Path = ".",
    *,
    records: Sequence[MetricPoint] | None = None,
    runs: Sequence[Run] | None = None,
) -> dict[str, Any]:
    """Reconcile telemetry spend and tokens with ``runs/ledger.jsonl``.

    Spend is reconciled to the cent; tokens are exact. ``run.*`` records are
    authoritative when present (the ledger samples them); agent/model totals
    are only a fallback for projects that recorded those namespaces alone.
    """
    points = list(records) if records is not None else load_metrics(root)
    ledger_runs = list(runs) if runs is not None else Ledger(root).list()
    ledger = _ledger_totals(ledger_runs)
    telemetry = _telemetry_totals(points)

    telemetry_cents = _to_cents(telemetry["spend_usd"])
    ledger_cents = _to_cents(ledger["spend_usd"])
    spend_delta = (telemetry_cents - ledger_cents) / 100.0
    spend_ok = telemetry_cents == ledger_cents

    telemetry_tokens = int(round(telemetry["tokens"]))
    ledger_tokens = int(round(ledger["tokens"]))
    tokens_ok = telemetry_tokens == ledger_tokens

    return {
        "schema": SCHEMA,
        "reconciled": bool(spend_ok and tokens_ok),
        "spend_usd": {
            "telemetry": round(telemetry["spend_usd"], 6),
            "ledger": round(ledger["spend_usd"], 6),
            "delta": spend_delta,
            "reconciled_to_cent": spend_ok,
        },
        "tokens": {
            "telemetry": telemetry_tokens,
            "ledger": ledger_tokens,
            "delta": telemetry_tokens - ledger_tokens,
            "in": {"telemetry": int(round(telemetry["tokens_in"])), "ledger": ledger["tokens_in"]},
            "out": {
                "telemetry": int(round(telemetry["tokens_out"])),
                "ledger": ledger["tokens_out"],
            },
        },
        "ledger": ledger,
        "telemetry": telemetry,
    }


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def ledger_metrics(root: str | Path = ".", *, ledger: Ledger | None = None) -> list[MetricPoint]:
    """Derive ``run.*`` metric points from every latest ledger run."""
    book = ledger or Ledger(root)
    points: list[MetricPoint] = []
    for run in book.list():
        ts = run.finished_at or run.started_at
        base_tags = {"status": run.status, "task": run.task}
        started = _parse_iso(run.started_at)
        finished = _parse_iso(run.finished_at)
        if started is not None and finished is not None:
            wall_ms = max(0.0, (finished - started).total_seconds() * 1000.0)
            points.append(
                MetricPoint(
                    run_id=run.run_id,
                    ts=ts,
                    name="run.wall_ms",
                    value=round(wall_ms, 3),
                    unit=_SPECS["run.wall_ms"].unit,
                    tags=base_tags,
                )
            )
        values: list[tuple[str, MetricValue]] = [
            ("run.artifacts", len(run.artifacts)),
            ("run.tool_calls", int(run.calls)),
            ("run.errors", 1 if run.status == "error" else 0),
            ("run.aborted", 1 if run.status == "aborted" else 0),
            ("run.cost_usd", round(float(run.spend_usd or 0.0), 6)),
            ("run.tokens_in", int((run.tokens or {}).get("in", 0) or 0)),
            ("run.tokens_out", int((run.tokens or {}).get("out", 0) or 0)),
        ]
        tokens_cached = int((run.tokens or {}).get("cached", 0) or 0)
        if tokens_cached:
            values.append(("run.tokens_cached", tokens_cached))
        for name, value in values:
            points.append(
                MetricPoint(
                    run_id=run.run_id,
                    ts=ts,
                    name=name,
                    value=value,
                    unit=_SPECS[name].unit,
                    tags=base_tags,
                )
            )
    return points


def sync_ledger(root: str | Path = ".", *, ledger: Ledger | None = None) -> list[MetricPoint]:
    """Write ledger-derived ``run.*`` metrics to ``runs/ledger_metrics.jsonl``.

    The file is rewritten atomically so calling this repeatedly is idempotent.
    """
    points = ledger_metrics(root, ledger=ledger)
    target = Path(root) / "runs" / "ledger_metrics.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(canonical_json(point.to_dict()) + b"\n" for point in points)
    temporary = target.with_suffix(".jsonl.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, target)
    return points


record_from_ledger = sync_ledger


def record_result(
    result: Any,
    run: Any,
    recorder: Recorder,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Record declared ``quant.*`` result metrics and custom metrics."""
    resolved = (
        run_id or getattr(run, "run_id", None) or getattr(result, "run_id", None) or recorder.run_id
    )
    if not resolved:
        raise ConfigError("result metrics have no run_id; pass the run that produced the result")
    recorded: list[str] = []
    metrics = getattr(result, "metrics", None) or {}
    if isinstance(metrics, Mapping):
        for key in sorted(metrics):
            name = str(key) if str(key).startswith("quant.") else f"quant.{key}"
            if name not in _SPECS:
                continue
            value = metrics[key]
            if value is None or isinstance(value, (int, float)) and not isinstance(value, bool):
                if isinstance(value, float) and not math.isfinite(value):
                    continue
                recorder.record(name, value, run_id=str(resolved))
                recorded.append(name)
    custom = evaluate_custom(result, run, recorder=recorder, run_id=str(resolved))
    return {"recorded": recorded, "custom": custom}


def stats_report(
    root: str | Path = ".",
    *,
    run_id: str | None = None,
    by: str | Sequence[str] = "run_id",
) -> dict[str, Any]:
    """One-call stats summary for the future ``stats`` tool and CLI."""
    points = load_metrics(root)
    runs = Ledger(root).list()
    if run_id is not None:
        points = [point for point in points if point.run_id == run_id]
        runs = [run for run in runs if run.run_id == run_id]
    totals = _ledger_totals(runs)
    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "summary": {
            "runs": totals["runs"],
            "artifacts": totals["artifacts"],
            "calls": totals["calls"],
            "spend_usd": totals["spend_usd"],
            "tokens": totals["tokens"],
        },
        "ledger": totals,
        "reconciliation": reconcile_ledger(root, records=points, runs=runs),
        "rollup": rollup(points, by=by),
        "wide": wide_rows(points),
        "registry": declared_metrics(),
    }


def _declare_builtins() -> None:
    specs: list[tuple[str, str, str, str, str, str, str]] = [
        # quant.* — sampled at result assembly
        ("quant.sharpe", "gauge", "ratio", "run", "upwell.quant", "project", "Sharpe ratio"),
        ("quant.sortino", "gauge", "ratio", "run", "upwell.quant", "project", "Sortino ratio"),
        ("quant.calmar", "gauge", "ratio", "run", "upwell.quant", "project", "Calmar ratio"),
        ("quant.max_dd", "gauge", "ratio", "run", "upwell.quant", "project", "Maximum drawdown"),
        (
            "quant.cost_drag_ann",
            "gauge",
            "ratio",
            "run",
            "upwell.quant",
            "project",
            "Annualised cost drag",
        ),
        (
            "quant.turnover_ann",
            "gauge",
            "ratio",
            "run",
            "upwell.quant",
            "project",
            "Annualised turnover",
        ),
        (
            "quant.psr",
            "gauge",
            "probability",
            "run",
            "upwell.quant",
            "project",
            "Probabilistic Sharpe Ratio",
        ),
        (
            "quant.dsr",
            "gauge",
            "probability",
            "run",
            "upwell.quant",
            "project",
            "Deflated Sharpe Ratio",
        ),
        (
            "quant.pbo",
            "gauge",
            "probability",
            "run",
            "upwell.quant",
            "project",
            "Probability of backtest overfitting",
        ),
        (
            "quant.n_trials",
            "gauge",
            "count",
            "run",
            "upwell.quant",
            "project",
            "Configurations tried",
        ),
        ("quant.n_trades", "gauge", "count", "run", "upwell.quant", "project", "Trades executed"),
        ("quant.hit_rate", "gauge", "ratio", "run", "upwell.quant", "project", "Hit rate"),
        ("quant.exposure", "gauge", "ratio", "run", "upwell.quant", "project", "Average exposure"),
        (
            "quant.capacity_bps",
            "gauge",
            "bps",
            "run",
            "upwell.quant",
            "project",
            "Capacity bound in bps",
        ),
        # run.* — sampled at the ledger
        ("run.wall_ms", "duration", "ms", "run", "ledger", "project", "Wall-clock runtime"),
        ("run.cpu_ms", "duration", "ms", "run", "ledger", "project", "CPU time"),
        ("run.peak_rss_mb", "gauge", "MB", "run", "ledger", "project", "Peak resident memory"),
        ("run.artifacts", "gauge", "count", "run", "ledger", "project", "Artifacts written"),
        ("run.tool_calls", "counter", "count", "run", "ledger", "project", "Tool calls made"),
        ("run.errors", "counter", "count", "run", "ledger", "project", "Run errors"),
        ("run.retries", "counter", "count", "run", "ledger", "project", "Run retries"),
        ("run.aborted", "gauge", "count", "run", "ledger", "project", "Run aborted flag"),
        ("run.cost_usd", "counter", "usd", "run", "ledger", "project", "Spend in USD"),
        ("run.tokens_in", "counter", "tokens", "run", "ledger", "project", "Input tokens"),
        ("run.tokens_out", "counter", "tokens", "run", "ledger", "project", "Output tokens"),
        ("run.tokens_cached", "counter", "tokens", "run", "ledger", "project", "Cached tokens"),
        # agent.* — sampled at LangGraph callbacks
        ("agent.turns", "counter", "count", "agent", "langgraph", "run", "Agent turns"),
        ("agent.tool_calls", "counter", "count", "agent", "langgraph", "run", "Agent tool calls"),
        ("agent.tokens_in", "counter", "tokens", "agent", "langgraph", "run", "Input tokens"),
        ("agent.tokens_out", "counter", "tokens", "agent", "langgraph", "run", "Output tokens"),
        ("agent.tokens_cached", "counter", "tokens", "agent", "langgraph", "run", "Cached tokens"),
        ("agent.cost_usd", "counter", "usd", "agent", "langgraph", "run", "Agent spend in USD"),
        (
            "agent.context_used",
            "gauge",
            "tokens",
            "agent",
            "langgraph",
            "run",
            "Context tokens used",
        ),
        (
            "agent.context_max",
            "gauge",
            "tokens",
            "agent",
            "langgraph",
            "run",
            "Context token limit",
        ),
        ("agent.evictions", "counter", "count", "agent", "langgraph", "run", "Context evictions"),
        ("agent.delegations", "counter", "count", "agent", "langgraph", "run", "Delegations made"),
        ("agent.depth", "gauge", "count", "agent", "langgraph", "run", "Delegation depth"),
        ("agent.skill_loads", "counter", "count", "agent", "langgraph", "run", "Skills loaded"),
        ("agent.memory_recalls", "counter", "count", "agent", "langgraph", "run", "Memory recalls"),
        ("agent.refusals", "counter", "count", "agent", "langgraph", "run", "Agent refusals"),
        # model.* — sampled at the provider client
        ("model.requests", "counter", "count", "model", "provider", "project", "Model requests"),
        ("model.tokens", "counter", "tokens", "model", "provider", "project", "Model tokens"),
        ("model.cost", "counter", "usd", "model", "provider", "project", "Model cost"),
        ("model.latency_p50", "duration", "ms", "model", "provider", "project", "Median latency"),
        ("model.latency_p95", "duration", "ms", "model", "provider", "project", "p95 latency"),
        ("model.errors", "counter", "count", "model", "provider", "project", "Model errors"),
        (
            "model.rate_limit_wait_ms",
            "duration",
            "ms",
            "model",
            "provider",
            "project",
            "Rate-limit wait",
        ),
        # tool.* — sampled at FastMCP middleware
        ("tool.calls", "counter", "count", "tool", "fastmcp", "project", "Tool calls"),
        ("tool.latency_p50", "duration", "ms", "tool", "fastmcp", "project", "Median tool latency"),
        ("tool.latency_p95", "duration", "ms", "tool", "fastmcp", "project", "p95 tool latency"),
        ("tool.payload_bytes", "counter", "bytes", "tool", "fastmcp", "project", "Payload bytes"),
        ("tool.failures", "counter", "count", "tool", "fastmcp", "project", "Tool failures"),
        ("tool.cache_hits", "counter", "count", "tool", "fastmcp", "project", "Tool cache hits"),
        # mcp.* — sampled at server bootstrap
        ("mcp.schema_tokens", "gauge", "tokens", "tool", "mcp", "run", "Schema tokens"),
        ("mcp.roundtrip_ms", "duration", "ms", "tool", "mcp", "project", "MCP roundtrip"),
        ("mcp.servers_enabled", "gauge", "count", "tool", "mcp", "run", "MCP servers enabled"),
        # data.* — sampled at source adapters
        ("data.fetches", "counter", "count", "data", "sources", "project", "Data fetches"),
        ("data.cache_hits", "counter", "count", "data", "sources", "project", "Data cache hits"),
        ("data.rows", "counter", "rows", "data", "sources", "project", "Rows fetched"),
        ("data.gaps", "counter", "count", "data", "sources", "project", "Data gaps"),
        ("data.freshness_s", "gauge", "s", "data", "sources", "project", "Freshness lag"),
        (
            "data.licence_flags",
            "counter",
            "count",
            "data",
            "sources",
            "project",
            "Licence flags raised",
        ),
        ("data.psi", "gauge", "index", "data", "sources", "project", "Train/live PSI drift"),
        # retrieval.* — sampled at the knowledge tool
        (
            "retrieval.queries",
            "counter",
            "count",
            "retrieval",
            "knowledge",
            "project",
            "Retrieval queries",
        ),
        (
            "retrieval.chunks_returned",
            "counter",
            "count",
            "retrieval",
            "knowledge",
            "project",
            "Chunks returned",
        ),
        (
            "retrieval.tokens",
            "counter",
            "tokens",
            "retrieval",
            "knowledge",
            "project",
            "Retrieval tokens",
        ),
        (
            "retrieval.citations",
            "counter",
            "count",
            "retrieval",
            "knowledge",
            "project",
            "Citations returned",
        ),
        (
            "retrieval.recall_at_6",
            "gauge",
            "ratio",
            "retrieval",
            "knowledge",
            "project",
            "Recall at 6",
        ),
        # panel.* — sampled at debate
        ("panel.rounds", "counter", "count", "panel", "debate", "run", "Debate rounds"),
        ("panel.args_per_side", "gauge", "count", "panel", "debate", "run", "Arguments per side"),
        ("panel.conceded", "counter", "count", "panel", "debate", "run", "Conceded points"),
        ("panel.contested", "counter", "count", "panel", "debate", "run", "Contested points"),
        ("panel.unresolved", "counter", "count", "panel", "debate", "run", "Unresolved points"),
        ("panel.cost_usd", "counter", "usd", "panel", "debate", "run", "Panel spend in USD"),
        # flow.* — sampled at the flow engine
        ("flow.nodes_executed", "counter", "count", "flow", "flow", "project", "Nodes executed"),
        ("flow.branch_path", "gauge", "index", "flow", "flow", "run", "Branch path index"),
        ("flow.retries", "counter", "count", "flow", "flow", "project", "Flow retries"),
        ("flow.graph_hash", "gauge", "hash", "flow", "flow", "project", "Flow graph hash"),
        ("flow.determinism_ok", "gauge", "bool", "flow", "flow", "project", "Determinism check"),
        # cache.* — sampled at artifact and data stores
        ("cache.hits", "counter", "count", "cache", "cache", "project", "Cache hits"),
        ("cache.misses", "counter", "count", "cache", "cache", "project", "Cache misses"),
        ("cache.bytes", "gauge", "bytes", "cache", "cache", "project", "Cache bytes"),
        ("cache.evictions", "counter", "count", "cache", "cache", "project", "Cache evictions"),
        # custom.error counter is written by evaluate_custom when a metric raises
        (
            "custom.errors",
            "counter",
            "errors",
            "run",
            "upwell.telemetry",
            "run",
            "Custom metric failures",
        ),
    ]
    for name, kind, unit, scope, source, retention, description in specs:
        declare(
            name,
            kind=kind,
            unit=unit,
            scope=scope,
            source=source,
            retention=retention,
            description=description,
        )


_declare_builtins()

__all__ = [
    "AGGREGATIONS",
    "CUSTOM_NAMESPACE",
    "KINDS",
    "NAMESPACES",
    "RETENTIONS",
    "ROLLUP_KEYS",
    "SCHEMA",
    "SCOPES",
    "CustomMetric",
    "MetricPoint",
    "MetricSpec",
    "Recorder",
    "clear_custom",
    "custom_manifest",
    "declare",
    "declared_metrics",
    "evaluate_custom",
    "export",
    "get_spec",
    "ledger_metrics",
    "load_metrics",
    "payload_sha256",
    "query",
    "record_from_ledger",
    "record_result",
    "reconcile_ledger",
    "register",
    "rollup",
    "stats_report",
    "sync_ledger",
    "to_payload",
    "unregister",
    "wide_rows",
]
