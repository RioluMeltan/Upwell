"""Factor layer: a restricted expression DSL over a cross-sectional panel.

Expressions are parsed with :mod:`ast`, validated against a small whitelist of
nodes and functions, and compiled into an immutable, hashable representation.
There is no ``eval``/``exec`` path: anything outside the grammar is rejected
before it can touch data.

The panel is a mapping of field name to a 2-D array (dates x instruments), or a
structured mapping ``{"fields": {...}, "dates": [...], "instruments": [...]}``.
numpy is imported lazily because it belongs to the optional ``[data]`` extra.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from upwell._optional import require
from upwell.domain.core.errors import ConfigError
from upwell.domain.core.hashing import hash_value
from upwell.domain.quant.kernels import rolling_mean_std as _rolling_kernel

NameNode = tuple[Any, ...]

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FACTOR_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

# function name -> (min_args, max_args)
_FUNCTIONS: dict[str, tuple[int, int]] = {
    "abs": (1, 1),
    "log": (1, 1),
    "sqrt": (1, 1),
    "sign": (1, 1),
    "rank": (1, 1),
    "zscore": (1, 1),
    "clip": (3, 3),
    "min": (2, 2),
    "max": (2, 2),
    "delay": (2, 2),
    "ts_mean": (2, 2),
    "ts_std": (2, 2),
    "ts_sum": (2, 2),
    "ts_delta": (2, 2),
    "ts_min": (2, 2),
    "ts_max": (2, 2),
    "ts_rank": (2, 2),
    "ts_zscore": (2, 2),
}
_TIME_SERIES = {
    "delay",
    "ts_mean",
    "ts_std",
    "ts_sum",
    "ts_delta",
    "ts_min",
    "ts_max",
    "ts_rank",
    "ts_zscore",
}

_MAX_EXPR_LENGTH = 2000
_MAX_NODES = 512
_MAX_DEPTH = 48


def _numpy() -> Any:
    return require("numpy", extra="data")


@dataclass(frozen=True, slots=True)
class Factor:
    """A compiled factor: restricted AST, deterministic id and content hash."""

    name: str
    expr: str
    ir: NameNode
    fields: tuple[str, ...]
    factor_id: str
    hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expr": self.expr,
            "fields": list(self.fields),
            "factor_id": self.factor_id,
            "hash": self.hash,
        }


_REGISTRY: dict[str, Factor] = {}
_BY_ID: dict[str, Factor] = {}


def clear_registry() -> None:
    """Clear the module registry (used by tests and isolated sessions)."""
    _REGISTRY.clear()
    _BY_ID.clear()


def _compile_node(
    node: ast.AST,
    *,
    depth: int,
    counter: list[int],
    known_fields: set[str] | None,
    found_fields: set[str],
) -> NameNode:
    counter[0] += 1
    if counter[0] > _MAX_NODES:
        raise ConfigError("factor expression has too many nodes; simplify it into smaller factors")
    if depth > _MAX_DEPTH:
        raise ConfigError(
            "factor expression is nested too deeply; simplify it or split it into smaller factors"
        )

    if isinstance(node, ast.Expression):
        return _compile_node(
            node.body,
            depth=depth + 1,
            counter=counter,
            known_fields=known_fields,
            found_fields=found_fields,
        )

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(
                "factor expression contains a non-numeric literal; use only numbers and field names"
            )
        number = float(value)
        if not math.isfinite(number):
            raise ConfigError(
                "factor expression contains NaN or infinity; use only finite numeric literals"
            )
        return ("num", number)

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise ConfigError(
                "factor expression tries to assign or mutate a name; "
                "remove the assignment and use read-only math"
            )
        name = node.id
        if not _NAME_RE.fullmatch(name) or name.startswith("_") or "__" in name:
            raise ConfigError(f"invalid field name in factor expression: {name!r}")
        if name in _FUNCTIONS:
            raise ConfigError(f"reserved function name used as a field: {name!r}")
        if known_fields is not None and name not in known_fields:
            raise ConfigError(f"unknown field in factor expression: {name!r}")
        found_fields.add(name)
        return ("field", name)

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            operand = _compile_node(
                node.operand,
                depth=depth + 1,
                counter=counter,
                known_fields=known_fields,
                found_fields=found_fields,
            )
            return ("neg", operand)
        if isinstance(node.op, ast.UAdd):
            return _compile_node(
                node.operand,
                depth=depth + 1,
                counter=counter,
                known_fields=known_fields,
                found_fields=found_fields,
            )
        raise ConfigError(
            "factor expression uses an unsupported unary operator; use unary minus only"
        )

    if isinstance(node, ast.BinOp):
        operators: dict[type[ast.operator], str] = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
        }
        op = operators.get(type(node.op))
        if op is None:
            raise ConfigError("factor expression uses an unsupported operator; use +, -, * or /")
        left = _compile_node(
            node.left,
            depth=depth + 1,
            counter=counter,
            known_fields=known_fields,
            found_fields=found_fields,
        )
        right = _compile_node(
            node.right,
            depth=depth + 1,
            counter=counter,
            known_fields=known_fields,
            found_fields=found_fields,
        )
        return ("bin", op, left, right)

    if isinstance(node, ast.Call):
        if node.keywords:
            raise ConfigError(
                "factor function got keyword arguments; pass arguments positionally instead"
            )
        if not isinstance(node.func, ast.Name):
            raise ConfigError(
                "factor expression calls a function outside the whitelist; "
                "use the documented factor functions"
            )
        fname = node.func.id
        spec = _FUNCTIONS.get(fname)
        if spec is None:
            raise ConfigError(f"unknown function in factor expression: {fname!r}")
        if not spec[0] <= len(node.args) <= spec[1]:
            raise ConfigError(f"{fname} expects {spec[0]} argument(s)")
        args = tuple(
            _compile_node(
                arg,
                depth=depth + 1,
                counter=counter,
                known_fields=known_fields,
                found_fields=found_fields,
            )
            for arg in node.args
        )
        if fname in _TIME_SERIES:
            lag = args[1]
            if lag[0] != "num" or float(lag[1]) < 1 or float(lag[1]) != int(float(lag[1])):
                raise ConfigError(f"{fname} requires a positive integer lookback")
        return ("call", fname, args)

    raise ConfigError(f"unsupported syntax in factor expression: {type(node).__name__}")


def _render(node: NameNode) -> str:
    tag = node[0]
    if tag == "num":
        return repr(float(node[1]))
    if tag == "field":
        return str(node[1])
    if tag == "neg":
        return f"-({_render(node[1])})"
    if tag == "bin":
        return f"({_render(node[2])} {node[1]} {_render(node[3])})"
    if tag == "call":
        args = node[2]
        assert isinstance(args, tuple)
        return f"{node[1]}({', '.join(_render(arg) for arg in args)})"
    raise ConfigError(
        "compiled factor definition is malformed; recompile the factor from its expression"
    )


def compile_factor(
    expr: str, *, name: str | None = None, fields: Sequence[str] | None = None
) -> Factor:
    """Validate and compile an expression without registering it."""
    if not isinstance(expr, str) or not expr.strip():
        raise ConfigError("factor expression is empty; pass a non-empty factor expression string")
    if len(expr) > _MAX_EXPR_LENGTH:
        raise ConfigError(
            "factor expression exceeds the length limit; shorten it into smaller factors"
        )
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ConfigError(f"invalid factor expression: {exc.msg}") from exc

    known = None if fields is None else {str(field) for field in fields}
    found: set[str] = set()
    ir = _compile_node(
        tree,
        depth=0,
        counter=[0],
        known_fields=known,
        found_fields=found,
    )
    digest = hash_value({"schema": "upwell.factor.v1", "ir": ir})
    factor = Factor(
        name=name or "",
        expr=expr.strip(),
        ir=ir,
        fields=tuple(sorted(found)),
        factor_id=f"fac_{digest[:12]}",
        hash=digest,
    )
    return factor


def define_factor(
    name: str,
    expr: str,
    *,
    fields: Sequence[str] | None = None,
) -> Factor:
    """Define (and register) a named factor. Idempotent for identical definitions."""
    if not isinstance(name, str) or not _FACTOR_NAME_RE.fullmatch(name):
        raise ConfigError(
            "factor name is invalid; use a letter followed by letters, digits or underscores"
        )
    compiled = compile_factor(expr, name=name, fields=fields)
    existing = _REGISTRY.get(name)
    if existing is not None:
        if existing.hash == compiled.hash:
            return existing
        raise ConfigError(f"factor {name!r} is already defined with a different expression")
    _REGISTRY[name] = compiled
    _BY_ID[compiled.factor_id] = compiled
    return compiled


def resolve_factor(factor: Factor | str) -> Factor:
    if isinstance(factor, Factor):
        return factor
    if factor in _REGISTRY:
        return _REGISTRY[factor]
    if factor in _BY_ID:
        return _BY_ID[factor]
    return compile_factor(factor)


def list_factors() -> list[dict[str, Any]]:
    return [factor.to_dict() for _, factor in sorted(_REGISTRY.items())]


def show_factor(name_or_id: str) -> dict[str, Any]:
    factor = _REGISTRY.get(name_or_id) or _BY_ID.get(name_or_id)
    if factor is None:
        raise ConfigError(f"unknown factor: {name_or_id!r}")
    return factor.to_dict()


def _parse_ts(value: Any) -> datetime:
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ConfigError(f"cannot parse timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _looks_like_dates(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and bool(value)
        and all(isinstance(item, (str, datetime)) for item in value)
    )


def _normalise_panel(
    panel: Mapping[str, Any],
    *,
    dates: Sequence[Any] | None = None,
) -> tuple[dict[str, Any], list[Any] | None]:
    numpy = _numpy()
    if not isinstance(panel, Mapping):
        raise ConfigError("panel is not a mapping; pass {field_name: 2-D array}")
    panel_dates: Any = dates
    if "fields" in panel and isinstance(panel["fields"], Mapping):
        raw_fields = dict(panel["fields"])
        if panel_dates is None:
            panel_dates = panel.get("dates")
    else:
        raw_fields = {}
        for key, value in panel.items():
            if key == "dates":
                if panel_dates is None:
                    panel_dates = value
                continue
            if key == "instruments" and _looks_like_dates(value):
                continue
            raw_fields[key] = value
    if not raw_fields:
        raise ConfigError("panel contains no fields; pass at least one field array")
    arrays: dict[str, Any] = {}
    shape: tuple[int, int] | None = None
    for field, values in raw_fields.items():
        if not isinstance(field, str) or not _NAME_RE.fullmatch(field):
            raise ConfigError(f"invalid panel field name: {field!r}")
        arr = numpy.asarray(values, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ConfigError(f"panel field {field!r} must be a 2-D array (dates x instruments)")
        if shape is None:
            shape = (int(arr.shape[0]), int(arr.shape[1]))
        elif (int(arr.shape[0]), int(arr.shape[1])) != shape:
            raise ConfigError(
                "panel fields have different shapes; "
                "make every field the same dates x instruments grid"
            )
        arrays[field] = arr
    if shape is not None and (shape[0] < 1 or shape[1] < 1):
        raise ConfigError("panel is empty; provide at least one date and one instrument")
    date_list: list[Any] | None = None
    if panel_dates is not None:
        date_list = list(panel_dates)
        if shape is not None and len(date_list) != shape[0]:
            raise ConfigError("panel dates length does not match rows; provide one date per row")
    return arrays, date_list


def _row_rank(row: Any, numpy: Any) -> Any:
    out = numpy.full(row.shape, numpy.nan, dtype=float)
    mask = numpy.isfinite(row)
    idx = numpy.flatnonzero(mask)
    if idx.size == 0:
        return out
    vals = row[idx]
    order = numpy.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    ranks = numpy.empty(idx.size, dtype=float)
    i = 0
    n = idx.size
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        average = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = average / n
        i = j
    out[idx] = ranks
    return out


def _rows_rank(x: Any, numpy: Any) -> Any:
    return numpy.vstack([_row_rank(x[t], numpy) for t in range(x.shape[0])])


def _rows_zscore(x: Any, numpy: Any) -> Any:
    out = numpy.full(x.shape, numpy.nan, dtype=float)
    for t in range(x.shape[0]):
        row = x[t]
        mask = numpy.isfinite(row)
        if not bool(numpy.any(mask)):
            continue
        values = row[mask]
        mean = float(numpy.mean(values))
        std = float(numpy.std(values))
        if std > 0.0:
            out[t, mask] = (values - mean) / std
        else:
            out[t, mask] = 0.0
    return out


def _shift(x: Any, n: int, numpy: Any) -> Any:
    out = numpy.full(x.shape, numpy.nan, dtype=float)
    if n < x.shape[0]:
        out[n:] = x[: x.shape[0] - n]
    return out


def _rolling_mean_std_2d(x: Any, n: int, numpy: Any) -> tuple[Any, Any]:
    means = numpy.full(x.shape, numpy.nan, dtype=float)
    stds = numpy.full(x.shape, numpy.nan, dtype=float)
    t_count = int(x.shape[0])
    if n > t_count:
        return means, stds
    for column in range(int(x.shape[1])):
        series = numpy.ascontiguousarray(x[:, column], dtype=numpy.float64)
        column_mean, column_std = _rolling_kernel(series, n)
        means[:, column] = column_mean
        stds[:, column] = column_std
    return means, stds


def _rolling(x: Any, n: int, kind: str, numpy: Any) -> Any:
    out = numpy.full(x.shape, numpy.nan, dtype=float)
    t_count = int(x.shape[0])
    if n > t_count:
        return out
    if kind in {"mean", "std"}:
        means, stds = _rolling_mean_std_2d(x, n, numpy)
        return means if kind == "mean" else stds
    for t in range(n - 1, t_count):
        window = x[t - n + 1 : t + 1]
        valid = numpy.all(numpy.isfinite(window), axis=0)
        if kind == "sum":
            values = numpy.sum(window, axis=0)
        elif kind == "min":
            values = numpy.min(window, axis=0)
        elif kind == "max":
            values = numpy.max(window, axis=0)
        elif kind == "rank":
            last = window[-1]
            less = numpy.sum(window < last, axis=0)
            equal = numpy.sum(window == last, axis=0)
            values = (less + 0.5 * (equal + 1.0)) / float(n)
        else:  # pragma: no cover - guarded by the compiler
            raise ConfigError(f"unknown rolling operator: {kind}")
        out[t] = numpy.where(valid, values, numpy.nan)
    return out


def _eval_ir(node: NameNode, env: Mapping[str, Any], numpy: Any) -> Any:
    tag = node[0]
    if tag == "num":
        return float(node[1])
    if tag == "field":
        return env[str(node[1])]
    if tag == "neg":
        return -_eval_ir(node[1], env, numpy)
    if tag == "bin":
        left = _eval_ir(node[2], env, numpy)
        right = _eval_ir(node[3], env, numpy)
        op = node[1]
        with numpy.errstate(all="ignore"):
            if op == "+":
                return left + right
            if op == "-":
                return left - right
            if op == "*":
                return left * right
            if op == "/":
                return left / right
        raise ConfigError(f"unsupported operator: {op!r}")
    if tag == "call":
        fname = str(node[1])
        args = node[2]
        assert isinstance(args, tuple)
        if fname in _TIME_SERIES:
            assert args[1][0] == "num"
            lag = int(float(args[1][1]))
            x = _eval_ir(args[0], env, numpy)
            if fname == "delay":
                return _shift(x, lag, numpy)
            if fname == "ts_delta":
                shifted = _shift(x, lag, numpy)
                return numpy.where(
                    numpy.isfinite(x) & numpy.isfinite(shifted),
                    x - shifted,
                    numpy.nan,
                )
            kinds = {
                "ts_mean": "mean",
                "ts_std": "std",
                "ts_sum": "sum",
                "ts_min": "min",
                "ts_max": "max",
                "ts_rank": "rank",
            }
            if fname == "ts_zscore":
                mean, std = _rolling_mean_std_2d(x, lag, numpy)
                with numpy.errstate(all="ignore"):
                    return numpy.where(std > 0.0, (x - mean) / std, numpy.nan)
            return _rolling(x, lag, kinds[fname], numpy)
        values = [_eval_ir(arg, env, numpy) for arg in args]
        with numpy.errstate(all="ignore"):
            if fname == "abs":
                return numpy.abs(values[0])
            if fname == "log":
                return numpy.where(values[0] > 0.0, numpy.log(values[0]), numpy.nan)
            if fname == "sqrt":
                return numpy.where(values[0] >= 0.0, numpy.sqrt(values[0]), numpy.nan)
            if fname == "sign":
                return numpy.sign(values[0])
            if fname == "rank":
                return _rows_rank(values[0], numpy)
            if fname == "zscore":
                return _rows_zscore(values[0], numpy)
            if fname == "clip":
                return numpy.clip(values[0], values[1], values[2])
            if fname == "min":
                return numpy.minimum(values[0], values[1])
            if fname == "max":
                return numpy.maximum(values[0], values[1])
        raise ConfigError(f"unknown function in factor expression: {fname!r}")
    raise ConfigError(
        "compiled factor definition is malformed; recompile the factor from its expression"
    )


def _evaluate_array(
    factor: Factor,
    panel: Mapping[str, Any],
    *,
    dates: Sequence[Any] | None = None,
) -> tuple[Any, Any, list[str] | None, Any]:
    numpy = _numpy()
    arrays, date_list = _normalise_panel(panel, dates=dates)
    missing = [field for field in factor.fields if field not in arrays]
    if missing:
        raise ConfigError(
            f"unknown field(s) for factor {factor.name or factor.factor_id}: {missing}"
        )
    with numpy.errstate(all="ignore"):
        result = _eval_ir(factor.ir, arrays, numpy)
    result = numpy.asarray(result, dtype=float)
    if result.shape != next(iter(arrays.values())).shape:
        result = numpy.broadcast_to(result, next(iter(arrays.values())).shape).astype(float)
    result = numpy.where(numpy.isfinite(result), result, numpy.nan)
    return result, arrays, date_list, numpy


def evaluate_factor(
    factor: Factor | str,
    panel: Mapping[str, Any],
    *,
    dates: Sequence[Any] | None = None,
) -> list[list[float | None]]:
    """Evaluate a factor cross-sectionally; returns dates x instruments rows."""
    resolved = resolve_factor(factor)
    result, _, _, numpy = _evaluate_array(resolved, panel, dates=dates)
    return [
        [None if not bool(numpy.isfinite(value)) else float(value) for value in row]
        for row in result
    ]


def _filter_as_of(
    arrays: dict[str, Any],
    dates: list[Any] | None,
    as_of: str | None,
    numpy: Any,
) -> tuple[dict[str, Any], list[Any] | None]:
    if as_of is None:
        return arrays, dates
    if dates is None:
        raise ConfigError(
            "as_of filtering needs panel dates; pass dates alongside the panel or omit as_of"
        )
    cutoff = _parse_ts(as_of)
    keep = [index for index, value in enumerate(dates) if _parse_ts(value) <= cutoff]
    if not keep:
        raise ConfigError(f"panel has no rows on or before as_of={as_of!r}")
    if len(keep) == len(dates):
        return arrays, dates
    filtered = {name: arr[keep] for name, arr in arrays.items()}
    filtered_dates = [dates[index] for index in keep]
    return filtered, filtered_dates


def _forward_returns_from_fields(fields: Mapping[str, Any], horizon: int, numpy: Any) -> Any | None:
    if horizon < 1:
        raise ConfigError("horizon is below 1; pass an integer of at least 1")
    if "close" in fields:
        close = numpy.asarray(fields["close"], dtype=float)
        out = numpy.full(close.shape, numpy.nan, dtype=float)
        if horizon < close.shape[0]:
            base = close[: close.shape[0] - horizon]
            future = close[horizon:]
            with numpy.errstate(all="ignore"):
                out[: close.shape[0] - horizon] = numpy.where(
                    (base > 0.0) & (future > 0.0) & numpy.isfinite(base) & numpy.isfinite(future),
                    future / base - 1.0,
                    numpy.nan,
                )
        return out
    if "returns" in fields:
        returns = numpy.asarray(fields["returns"], dtype=float)
        t_count = int(returns.shape[0])
        out = numpy.full(returns.shape, numpy.nan, dtype=float)
        if horizon < t_count:
            growth = numpy.ones((t_count - horizon, returns.shape[1]), dtype=float)
            valid = numpy.ones((t_count - horizon, returns.shape[1]), dtype=bool)
            with numpy.errstate(all="ignore"):
                for step in range(horizon):
                    window = returns[step : step + t_count - horizon]
                    valid &= numpy.isfinite(window)
                    growth *= 1.0 + numpy.where(numpy.isfinite(window), window, 0.0)
            out[: t_count - horizon] = numpy.where(valid, growth - 1.0, numpy.nan)
        return out
    return None


def _rank_1d(values: Any, numpy: Any) -> Any:
    order = numpy.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = numpy.empty(values.size, dtype=float)
    i = 0
    n = int(values.size)
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        average = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = average
        i = j
    return ranks


def _pearson(a: Any, b: Any) -> float | None:
    if a.size < 2:
        return None
    am = a - a.mean()
    bm = b - b.mean()
    denom = math.sqrt(float(am @ am) * float(bm @ bm))
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    value = float(am @ bm) / denom
    if not math.isfinite(value):
        return None
    return max(-1.0, min(1.0, value))


def _rank_corr(a: Any, b: Any, numpy: Any) -> float | None:
    if a.size < 2:
        return None
    return _pearson(_rank_1d(a, numpy), _rank_1d(b, numpy))


def _ic_series(factor_values: Any, forward: Any, numpy: Any) -> dict[str, list[float]]:
    rank_ics: list[float] = []
    ics: list[float] = []
    for t in range(factor_values.shape[0]):
        row_f = factor_values[t]
        row_r = forward[t]
        mask = numpy.isfinite(row_f) & numpy.isfinite(row_r)
        if int(numpy.sum(mask)) < 2:
            continue
        x = row_f[mask]
        y = row_r[mask]
        rank = _rank_corr(x, y, numpy)
        linear = _pearson(x, y)
        if rank is not None:
            rank_ics.append(rank)
        if linear is not None:
            ics.append(linear)
    return {"rank_ic": rank_ics, "ic": ics}


def _mean_rank_ic(factor_values: Any, forward: Any, numpy: Any) -> float | None:
    values: list[float] = []
    for t in range(factor_values.shape[0]):
        row_f = factor_values[t]
        row_r = forward[t]
        mask = numpy.isfinite(row_f) & numpy.isfinite(row_r)
        if int(numpy.sum(mask)) < 2:
            continue
        rank = _rank_corr(row_f[mask], row_r[mask], numpy)
        if rank is not None:
            values.append(rank)
    if not values:
        return None
    return float(numpy.mean(numpy.asarray(values, dtype=float)))


def _newey_west_t(
    series: Sequence[float],
    lags: int | None,
    periods_per_year: int,
) -> tuple[float | None, float | None, int, float | None, float | None]:
    numpy = _numpy()
    if not series:
        return None, None, 0, None, None
    values = numpy.asarray(series, dtype=float)
    n = int(values.size)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else None
    if lags is None:
        default_lags = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if n > 0 else 0
        lag_count = max(0, min(default_lags, n - 1))
    else:
        if lags < 0:
            raise ConfigError("hac_lags is negative; pass 0 or a positive lag count")
        lag_count = min(int(lags), max(0, n - 1))
    if n < 2:
        return None, None, lag_count, None, None
    errors = values - mean
    gamma0 = float(errors @ errors) / n
    long_run = gamma0
    for lag in range(1, lag_count + 1):
        gamma = float(errors[lag:] @ errors[:-lag]) / n
        weight = 1.0 - lag / (lag_count + 1.0)
        long_run += 2.0 * weight * gamma
    long_run = max(long_run, 0.0)
    se = math.sqrt(long_run / n)
    hac_t = mean / se if se > 0.0 and math.isfinite(se) else None
    icir = mean / std if std is not None and std > 0.0 else None
    icir_ann = icir * math.sqrt(periods_per_year) if icir is not None else None
    hac_se = se if math.isfinite(se) else None
    return hac_t, hac_se, lag_count, icir, icir_ann


def _group_labels(row: Any, groups: int, numpy: Any) -> Any:
    labels = numpy.full(row.shape, -1, dtype=int)
    mask = numpy.isfinite(row)
    idx = numpy.flatnonzero(mask)
    count = int(idx.size)
    if count == 0:
        return labels
    ranks = _rank_1d(row[idx], numpy)
    bucket = numpy.minimum(groups - 1, numpy.floor((ranks - 1.0) / count * groups)).astype(int)
    labels[idx] = bucket
    return labels


def _turnover(
    factor_values: Any,
    groups: int,
    numpy: Any,
) -> tuple[float | None, dict[str, float | None]]:
    t_count = int(factor_values.shape[0])
    label_rows = [_group_labels(factor_values[t], groups, numpy) for t in range(t_count)]
    changed: list[float] = []
    per_group: list[list[float]] = [[] for _ in range(groups)]
    for t in range(1, t_count):
        previous = label_rows[t - 1]
        current = label_rows[t]
        common = (previous >= 0) & (current >= 0)
        if bool(numpy.any(common)):
            changed.append(float(numpy.mean(previous[common] != current[common])))
        for group in range(groups):
            prev_set = set(int(i) for i in numpy.flatnonzero(previous == group))
            cur_set = set(int(i) for i in numpy.flatnonzero(current == group))
            union = prev_set | cur_set
            if not union:
                continue
            per_group[group].append(len(prev_set ^ cur_set) / len(union))
    overall = float(numpy.mean(changed)) if changed else None
    group_turnover = {
        str(group): (float(numpy.mean(values)) if values else None)
        for group, values in enumerate(per_group)
    }
    return overall, group_turnover


def factor_correlation(
    factor_a: Factor | str,
    factor_b: Factor | str,
    panel: Mapping[str, Any],
    *,
    dates: Sequence[Any] | None = None,
) -> float | None:
    """Mean cross-sectional rank correlation between two factors."""
    resolved_a = resolve_factor(factor_a)
    resolved_b = resolve_factor(factor_b)
    values_a, arrays, date_list, numpy = _evaluate_array(resolved_a, panel, dates=dates)
    values_b, _, _, _ = _evaluate_array(resolved_b, panel, dates=date_list)
    if values_a.shape != values_b.shape or arrays is None:
        raise ConfigError(
            "factors evaluate on different panel shapes; pass panels with identical dimensions"
        )
    correlations: list[float] = []
    for t in range(values_a.shape[0]):
        mask = numpy.isfinite(values_a[t]) & numpy.isfinite(values_b[t])
        if int(numpy.sum(mask)) < 2:
            continue
        value = _rank_corr(values_a[t][mask], values_b[t][mask], numpy)
        if value is not None:
            correlations.append(value)
    if not correlations:
        return None
    return float(numpy.mean(numpy.asarray(correlations, dtype=float)))


def _clean_float(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def factor_eval(
    factor: Factor | str,
    panel: Mapping[str, Any],
    horizon: int = 1,
    groups: int = 5,
    as_of: str | None = None,
    *,
    forward_returns: Any | None = None,
    dates: Sequence[Any] | None = None,
    periods_per_year: int = 252,
    hac_lags: int | None = None,
    decay_horizons: Sequence[int] | None = None,
    other_factors: Mapping[str, Factor | str] | None = None,
) -> dict[str, Any]:
    """Evaluate a factor cross-sectionally: IC, RankIC, ICIR, HAC t, decay, turnover."""
    if horizon < 1:
        raise ConfigError("horizon is below 1; pass an integer of at least 1")
    if groups < 2:
        raise ConfigError("groups is below 2; use at least two quantile groups")
    if periods_per_year <= 0:
        raise ConfigError(
            "periods_per_year is not positive; pass 252, 365 or another positive count"
        )
    resolved = resolve_factor(factor)
    arrays, date_list = _normalise_panel(panel, dates=dates)
    missing = [field for field in resolved.fields if field not in arrays]
    if missing:
        raise ConfigError(
            f"unknown field(s) for factor {resolved.name or resolved.factor_id}: {missing}"
        )
    numpy = _numpy()
    arrays, date_list = _filter_as_of(arrays, date_list, as_of, numpy)
    with numpy.errstate(all="ignore"):
        values = _eval_ir(resolved.ir, arrays, numpy)
    values = numpy.asarray(values, dtype=float)
    shape = next(iter(arrays.values())).shape
    if values.shape != shape:
        values = numpy.broadcast_to(values, shape).astype(float)
    values = numpy.where(numpy.isfinite(values), values, numpy.nan)

    if forward_returns is not None:
        forward = numpy.asarray(forward_returns, dtype=float)
        if forward.shape != shape:
            raise ConfigError(
                "forward_returns shape does not match the panel; pass a dates x instruments array"
            )
    else:
        forward = _forward_returns_from_fields(arrays, horizon, numpy)
        if forward is None:
            raise ConfigError(
                "factor_eval has no forward returns; "
                "pass forward_returns or include 'close' or 'returns' in the panel"
            )

    series = _ic_series(values, forward, numpy)
    rank_values = numpy.asarray(series["rank_ic"], dtype=float)
    ic_values = numpy.asarray(series["ic"], dtype=float)
    rank_ic = float(rank_values.mean()) if rank_values.size else None
    ic_mean = float(ic_values.mean()) if ic_values.size else None
    rank_ic_std = float(rank_values.std(ddof=1)) if rank_values.size > 1 else None
    ic_std = float(ic_values.std(ddof=1)) if ic_values.size > 1 else None
    hac_t, hac_se, lag_count, icir, icir_ann = _newey_west_t(
        series["rank_ic"], hac_lags, periods_per_year
    )

    close_forward_base = _forward_returns_from_fields(arrays, 1, numpy)
    can_decay = forward_returns is None and close_forward_base is not None
    horizons = list(decay_horizons) if decay_horizons is not None else [1, 2, 3, 5]
    decay: dict[str, float | None] = {}
    if can_decay:
        for h in sorted({int(item) for item in horizons if int(item) >= 1}):
            h_forward = _forward_returns_from_fields(arrays, h, numpy)
            if h_forward is None:
                continue
            decay[str(h)] = _clean_float(_mean_rank_ic(values, h_forward, numpy))
    elif forward_returns is not None:
        decay[str(horizon)] = _clean_float(_mean_rank_ic(values, forward, numpy))

    turnover, group_turnover = _turnover(values, groups, numpy)

    correlations: dict[str, float | None] = {}
    if other_factors:
        for other_name, other in other_factors.items():
            other_resolved = resolve_factor(other)
            other_values = _eval_ir(other_resolved.ir, arrays, numpy)
            other_arr = numpy.asarray(other_values, dtype=float)
            if other_arr.shape != shape:
                other_arr = numpy.broadcast_to(other_arr, shape).astype(float)
            other_arr = numpy.where(numpy.isfinite(other_arr), other_arr, numpy.nan)
            correlations[str(other_name)] = _clean_float(_mean_rank_ic(values, other_arr, numpy))

    return {
        "factor": resolved.to_dict(),
        "horizon": horizon,
        "as_of": as_of,
        "n_periods": int(rank_values.size),
        "rank_ic": _clean_float(rank_ic),
        "ic": _clean_float(ic_mean),
        "rank_ic_std": _clean_float(rank_ic_std),
        "ic_std": _clean_float(ic_std),
        "icir": _clean_float(icir),
        "icir_ann": _clean_float(icir_ann),
        "hac_t": _clean_float(hac_t),
        "hac_se": _clean_float(hac_se),
        "hac_lags": lag_count,
        "decay": decay,
        "groups": groups,
        "turnover": _clean_float(turnover),
        "turnover_by_group": {key: _clean_float(value) for key, value in group_turnover.items()},
        "cross_correlation": correlations,
        "periods_per_year": periods_per_year,
    }
