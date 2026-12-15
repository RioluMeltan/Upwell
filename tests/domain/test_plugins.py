"""Plugin discovery via entry points, Protocol checks and useful load errors."""

from __future__ import annotations

from typing import Any

import pytest

from upwell.domain import plugins
from upwell.domain.core.errors import ConfigError


class FakeEntryPoints(list):
    def select(self, *, group: str) -> FakeEntryPoints:
        return FakeEntryPoints(item for item in self if item.group == group)


class FakeEntryPoint:
    def __init__(self, name: str, group: str, value: str, loader: Any) -> None:
        self.name = name
        self.group = group
        self.value = value
        self._loader = loader
        self.loaded = 0

    def load(self) -> Any:
        self.loaded += 1
        return self._loader()


class FakeSource:
    def bars(self, **kwargs: Any) -> Any:
        return {"tool": "bars", "kwargs": kwargs}

    def universe(self, **kwargs: Any) -> Any:
        return {"tool": "universe"}

    def calendar(self, **kwargs: Any) -> Any:
        return {"tool": "calendar"}


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def run(self, spec: Any) -> Any:
        self.calls.append(spec)
        return {"spec": spec}


class FakeEstimator:
    def fit(self, *args: Any, **kwargs: Any) -> FakeEstimator:
        return self

    def predict(self, *args: Any, **kwargs: Any) -> list[float]:
        return [0.0]


def _install(monkeypatch: pytest.MonkeyPatch, entries: list[FakeEntryPoint]) -> None:
    def fake_entry_points(*, group: str | None = None) -> FakeEntryPoints:
        collection = FakeEntryPoints(entries)
        return collection.select(group=group) if group is not None else collection

    monkeypatch.setattr(plugins.metadata, "entry_points", fake_entry_points)


def test_discovers_sources_engines_and_estimators(monkeypatch: pytest.MonkeyPatch) -> None:
    source_instance = FakeSource()
    engine_entry = FakeEntryPoint(
        "fake_engine",
        plugins.ENGINE_GROUP,
        "fake_mod:FakeEngine",
        lambda: FakeEngine,
    )
    entries = [
        FakeEntryPoint(
            "fake_csv",
            plugins.SOURCE_GROUP,
            "fake_mod:source",
            lambda: source_instance,
        ),
        engine_entry,
        FakeEntryPoint(
            "fake_estimator",
            plugins.ESTIMATOR_GROUP,
            "fake_mod:estimator",
            lambda: FakeEstimator(),
        ),
    ]
    _install(monkeypatch, entries)

    sources = plugins.discover_sources()
    assert [plugin.name for plugin in sources] == ["fake_csv"]
    assert sources[0].obj is source_instance
    assert sources[0].to_dict()["loaded"] is True
    assert sources[0].to_dict()["group"] == plugins.SOURCE_GROUP

    engines = plugins.load_engines()
    assert set(engines) == {"fake_engine"}
    assert engines["fake_engine"].run({"params": {}}) == {"spec": {"params": {}}}

    estimators = plugins.load_estimators()
    assert set(estimators) == {"fake_estimator"}
    assert estimators["fake_estimator"].predict([]) == [0.0]

    # A factory function returning a source is accepted as well.
    entries.append(
        FakeEntryPoint(
            "factory_source",
            plugins.SOURCE_GROUP,
            "fake_mod:make_source",
            lambda: lambda: FakeSource(),
        )
    )
    loaded = plugins.load_sources()
    assert isinstance(loaded["factory_source"], FakeSource)


def test_load_false_lists_metadata_without_importing(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"load": 0}

    def loader() -> Any:
        called["load"] += 1
        return FakeSource()

    _install(
        monkeypatch,
        [FakeEntryPoint("fake_csv", plugins.SOURCE_GROUP, "fake_mod:source", loader)],
    )
    listed = plugins.list_plugins()
    assert called["load"] == 0
    assert listed == [
        {
            "name": "fake_csv",
            "group": plugins.SOURCE_GROUP,
            "value": "fake_mod:source",
            "distribution": None,
            "version": None,
            "loaded": False,
        }
    ]
    described = plugins.discover(plugins.SOURCE_GROUP, load=False)
    assert described[0].loaded is False
    assert described[0].obj is None
    assert called["load"] == 0


def test_protocol_mismatch_names_plugin_group_and_missing_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(
        monkeypatch,
        [
            FakeEntryPoint(
                "broken_source",
                plugins.SOURCE_GROUP,
                "fake_mod:Broken",
                lambda: object(),
            )
        ],
    )
    with pytest.raises(ConfigError, match="broken_source") as excinfo:
        plugins.discover_sources()
    message = str(excinfo.value)
    assert plugins.SOURCE_GROUP in message
    assert "MarketDataSource" in message
    assert "bars" in message

    _install(
        monkeypatch,
        [
            FakeEntryPoint(
                "broken_engine",
                plugins.ENGINE_GROUP,
                "fake_mod:BrokenEngine",
                lambda: type("BrokenEngine", (), {"simulate": lambda self: None}),
            )
        ],
    )
    with pytest.raises(ConfigError, match="EnginePlugin"):
        plugins.load_engines()

    _install(
        monkeypatch,
        [
            FakeEntryPoint(
                "broken_estimator",
                plugins.ESTIMATOR_GROUP,
                "fake_mod:BrokenEstimator",
                lambda: type("BrokenEstimator", (), {"fit": lambda self: self}),
            )
        ],
    )
    with pytest.raises(ConfigError, match="predict"):
        plugins.load_estimators()


def test_load_and_factory_errors_are_useful(monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_import() -> Any:
        raise ImportError("No module named 'missing_plugin_dependency'")

    _install(
        monkeypatch,
        [
            FakeEntryPoint(
                "missing_dep",
                plugins.SOURCE_GROUP,
                "missing_mod:Source",
                bad_import,
            )
        ],
    )
    with pytest.raises(ConfigError, match="missing_dep") as excinfo:
        plugins.discover_sources()
    text = str(excinfo.value)
    assert "failed to load" in text
    assert "missing_mod:Source" in text
    assert "ImportError" in text

    def bad_factory() -> Any:
        return lambda: (_ for _ in ()).throw(RuntimeError("factory exploded"))

    _install(
        monkeypatch,
        [FakeEntryPoint("bad_factory", plugins.ENGINE_GROUP, "fake:make", bad_factory)],
    )
    with pytest.raises(ConfigError, match="factory") as excinfo:
        plugins.load_engines()
    assert "RuntimeError" in str(excinfo.value)
    assert "factory exploded" in str(excinfo.value)

    _install(
        monkeypatch,
        [
            FakeEntryPoint(
                "bad_init",
                plugins.ESTIMATOR_GROUP,
                "fake:Estimator",
                lambda: type(
                    "Unconstructible",
                    (),
                    {
                        "__init__": lambda self: (_ for _ in ()).throw(ValueError("nope")),
                        "fit": lambda self: self,
                        "predict": lambda self: [],
                    },
                ),
            )
        ],
    )
    with pytest.raises(ConfigError, match="factory") as excinfo:
        plugins.load_estimators()
    assert "ValueError" in str(excinfo.value)


def test_empty_and_unknown_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, [])
    assert plugins.discover_sources() == []
    assert plugins.load_engines() == {}
    assert plugins.list_plugins() == []
    with pytest.raises(ConfigError, match="unknown plugin group"):
        plugins.discover("upwell.unknown")
    with pytest.raises(ConfigError, match="unknown plugin group"):
        plugins.discover("upwell.unknown", load=False)
