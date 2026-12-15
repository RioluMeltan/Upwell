"""Plugin discovery through ``importlib.metadata`` entry points.

Three public groups, each a small Protocol:

* ``upwell.sources`` -- bars / universe / calendar (``MarketDataSource``)
* ``upwell.engines`` -- ``run(spec) -> Result``
* ``upwell.estimators`` -- scikit-style ``fit`` / ``predict``

An entry point may resolve to an instance, a zero-argument factory returning
one, or a zero-argument class. Every load is validated against its Protocol
before it is returned, and failures name the plugin, group and entry-point
target so a bad third-party package is diagnosable without a traceback hunt.
"""

from __future__ import annotations

import importlib.metadata as metadata
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from upwell.domain.core.errors import ConfigError
from upwell.domain.data.view import MarketDataSource

SOURCE_GROUP = "upwell.sources"
ENGINE_GROUP = "upwell.engines"
ESTIMATOR_GROUP = "upwell.estimators"
GROUPS = (SOURCE_GROUP, ENGINE_GROUP, ESTIMATOR_GROUP)


@runtime_checkable
class EnginePlugin(Protocol):
    """A backtest engine plugin: one resolved spec in, one canonical Result out."""

    def run(self, spec: Mapping[str, Any]) -> Any: ...


@runtime_checkable
class EstimatorPlugin(Protocol):
    """A scikit-style estimator plugin."""

    def fit(self, *args: Any, **kwargs: Any) -> Any: ...

    def predict(self, *args: Any, **kwargs: Any) -> Any: ...


_REQUIRED_METHODS: dict[str, tuple[str, tuple[str, ...]]] = {
    SOURCE_GROUP: ("MarketDataSource", ("bars", "universe", "calendar")),
    ENGINE_GROUP: ("EnginePlugin", ("run",)),
    ESTIMATOR_GROUP: ("EstimatorPlugin", ("fit", "predict")),
}

_PROTOCOLS: dict[str, type[Any]] = {
    SOURCE_GROUP: MarketDataSource,
    ENGINE_GROUP: EnginePlugin,
    ESTIMATOR_GROUP: EstimatorPlugin,
}


@dataclass(frozen=True, slots=True)
class Plugin:
    name: str
    group: str
    value: str
    distribution: str | None = None
    version: str | None = None
    loaded: bool = False
    obj: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "value": self.value,
            "distribution": self.distribution,
            "version": self.version,
            "loaded": self.loaded,
        }


def _validate_group(group: str) -> str:
    if group not in GROUPS:
        raise ConfigError(f"unknown plugin group {group!r}; expected one of {', '.join(GROUPS)}")
    return group


def _select(raw: Any, group: str) -> list[Any]:
    if hasattr(raw, "select"):
        try:
            selected = raw.select(group=group)
        except TypeError:
            selected = [item for item in raw if getattr(item, "group", None) == group]
        return list(selected)
    if isinstance(raw, Mapping):
        return list(raw.get(group, []))
    return [item for item in raw if getattr(item, "group", None) == group]


def entry_points_for(group: str) -> list[Any]:
    """Return the installed entry points for one group, sorted by name."""
    _validate_group(group)
    raw: Any
    try:
        raw = metadata.entry_points(group=group)
    except TypeError:
        raw = metadata.entry_points()
        selected = _select(raw, group)
        return sorted(selected, key=lambda item: str(getattr(item, "name", "")))
    if hasattr(raw, "select"):
        try:
            selected = list(raw.select(group=group))
        except TypeError:
            selected = _select(raw, group)
    elif isinstance(raw, Mapping):
        selected = list(raw.get(group, []))
    else:
        selected = [item for item in raw if getattr(item, "group", None) in (group, None)]
    return sorted(selected, key=lambda item: str(getattr(item, "name", "")))


def _entry_point_info(ep: Any, group: str) -> tuple[str, str, str, str | None, str | None]:
    name = str(getattr(ep, "name", "?"))
    value = str(getattr(ep, "value", "?"))
    ep_group = str(getattr(ep, "group", group))
    distribution = None
    version = None
    dist = getattr(ep, "dist", None)
    if dist is not None:
        distribution = getattr(dist, "name", None)
        version = getattr(dist, "version", None)
    return name, ep_group, value, distribution, version


def _check_protocol(group: str, obj: Any, *, name: str, value: str) -> None:
    protocol_name, methods = _REQUIRED_METHODS[group]
    missing = [method for method in methods if not callable(getattr(obj, method, None))]
    protocol = _PROTOCOLS[group]
    if missing or not isinstance(obj, protocol):
        detail = ", ".join(missing) if missing else "protocol shape mismatch"
        raise ConfigError(
            f"plugin {name!r} from {value!r} does not satisfy {protocol_name} for {group}: {detail}"
        )


def load_plugin(ep: Any, *, group: str | None = None) -> Any:
    """Load one entry point, instantiate a class/factory, and validate its Protocol."""
    ep_group = group or str(getattr(ep, "group", ""))
    _validate_group(ep_group)
    name, _, value, _, _ = _entry_point_info(ep, ep_group)
    try:
        candidate = ep.load()
    except Exception as exc:
        raise ConfigError(
            f"plugin {name!r} ({ep_group}) failed to load {value!r}: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        if inspect.isclass(candidate) or (
            callable(candidate) and not isinstance(candidate, _PROTOCOLS[ep_group])
        ):
            obj = candidate()
        else:
            obj = candidate
    except Exception as exc:
        raise ConfigError(
            f"plugin {name!r} ({ep_group}) factory {value!r} raised {type(exc).__name__}: {exc}"
        ) from exc

    _check_protocol(ep_group, obj, name=name, value=value)
    return obj


def discover(group: str, *, load: bool = True) -> list[Plugin]:
    """List installed plugins for a group, optionally loading and validating them."""
    _validate_group(group)
    plugins: list[Plugin] = []
    for ep in entry_points_for(group):
        name, ep_group, value, distribution, version = _entry_point_info(ep, group)
        obj = load_plugin(ep, group=group) if load else None
        plugins.append(
            Plugin(
                name=name,
                group=ep_group,
                value=value,
                distribution=distribution,
                version=version,
                loaded=load,
                obj=obj,
            )
        )
    return plugins


def list_plugins(group: str | None = None) -> list[dict[str, Any]]:
    """Metadata for installed plugins (no imports)."""
    groups = [group] if group is not None else list(GROUPS)
    rows: list[dict[str, Any]] = []
    for item_group in groups:
        for plugin in discover(_validate_group(item_group), load=False):
            rows.append(plugin.to_dict())
    return rows


def load_plugins(group: str) -> dict[str, Any]:
    """Load every plugin in a group as ``{entry_point_name: obj}``."""
    return {plugin.name: plugin.obj for plugin in discover(group, load=True)}


def discover_sources(*, load: bool = True) -> list[Plugin]:
    return discover(SOURCE_GROUP, load=load)


def discover_engines(*, load: bool = True) -> list[Plugin]:
    return discover(ENGINE_GROUP, load=load)


def discover_estimators(*, load: bool = True) -> list[Plugin]:
    return discover(ESTIMATOR_GROUP, load=load)


def load_sources() -> dict[str, Any]:
    return load_plugins(SOURCE_GROUP)


def load_engines() -> dict[str, Any]:
    return load_plugins(ENGINE_GROUP)


def load_estimators() -> dict[str, Any]:
    return load_plugins(ESTIMATOR_GROUP)


__all__ = [
    "ENGINE_GROUP",
    "ESTIMATOR_GROUP",
    "GROUPS",
    "SOURCE_GROUP",
    "EnginePlugin",
    "EstimatorPlugin",
    "Plugin",
    "discover",
    "discover_engines",
    "discover_estimators",
    "discover_sources",
    "entry_points_for",
    "list_plugins",
    "load_engines",
    "load_estimators",
    "load_plugin",
    "load_plugins",
    "load_sources",
]
