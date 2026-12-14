"""The in-process toolbox: one implementation behind the CLI, MCP servers and agent."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from upwell.assets.demo_data import install_demo, load_instruments
from upwell.config import Config
from upwell.domain.core.artifact import Artifact, ArtifactStore
from upwell.domain.core.clock import Clock, SystemClock
from upwell.domain.core.errors import (
    ArtifactNotFound,
    ConfigError,
    InstrumentNotFound,
)
from upwell.domain.core.hashing import sha256_file
from upwell.domain.core.ledger import Ledger, Run, RunStatus
from upwell.domain.core.tables import read_table_rows
from upwell.domain.data.calendar import VenueCalendar
from upwell.domain.data.instruments import AssetClass, Instrument, InstrumentMaster
from upwell.domain.data.sources.binance import BinanceSource
from upwell.domain.data.sources.fixture import FixtureSource
from upwell.domain.data.store import LakeStore
from upwell.domain.engines.sweep import sweep_grid
from upwell.domain.engines.vector import vector_backtest
from upwell.domain.quant.costs import CostModel


class Toolbox:
    def __init__(
        self,
        root: str | Path = ".",
        *,
        config: Config | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = config or Config.load(root)
        self.clock = clock or SystemClock()
        self.ledger = Ledger(self.root, clock=self.clock)
        self.lake = LakeStore(self.root / str(self.config.get("data.root")))
        self.instruments: InstrumentMaster = load_instruments()
        self.calendars: dict[str, VenueCalendar] = {
            "us": VenueCalendar.equity_us("us"),
            "coinbase": VenueCalendar.crypto("coinbase"),
            "binance": VenueCalendar.crypto("binance"),
        }
        install_demo(self.lake, self.instruments)
        self._run: Run | None = None
        self._store: ArtifactStore | None = None
        self._source: FixtureSource | None = None
        self._binance: BinanceSource | None = None
        self._stores: dict[str, ArtifactStore] = {}
        self.calls = 0
        self.artifact_ids: list[str] = []

    @property
    def run(self) -> Run:
        if self._run is None:
            raise ConfigError("no run is open; call open_run() first")
        return self._run

    @property
    def store(self) -> ArtifactStore:
        if self._store is None:
            raise ConfigError("no run is open; call open_run() first")
        return self._store

    @property
    def source(self) -> FixtureSource:
        if self._source is None:
            raise ConfigError("no run is open; call open_run() first")
        return self._source

    def open_run(self, task: str | None = None, *, run_id: str | None = None) -> Run:
        run = self.ledger.start(task=task, run_id=run_id)
        self._run = run
        self._store = ArtifactStore(run.run_id, self.root, clock=self.clock)
        self._source = FixtureSource(
            self.lake,
            self.instruments,
            self._store,
            self.calendars,
        )
        self._binance = BinanceSource(
            self.lake,
            self.instruments,
            self._store,
            base_url=str(self.config.get("data.binance_base_url")),
        )
        self.calls = 0
        self.artifact_ids = []
        return run

    def finish(self, status: RunStatus = "ok", **changes: Any) -> Run:
        run = self.ledger.finish(
            self.run,
            status=status,
            artifacts=list(self.artifact_ids),
            calls=self.calls,
            **changes,
        )
        self._run = run
        return run

    def _record(self, artifact: Artifact) -> Artifact:
        self.calls += 1
        self.artifact_ids.append(artifact.id)
        return artifact

    def _instrument(self, symbol: str, as_of: str) -> Instrument:
        try:
            return self.instruments.get(symbol)
        except InstrumentNotFound:
            return self.instruments.resolve(symbol, as_of=as_of)

    def bars(
        self,
        symbols: Sequence[str],
        start: str,
        end: str,
        as_of: str,
        freq: str = "1d",
        adjustment: str = "none",
        fields: Sequence[str] | None = None,
        feed: str | None = None,
    ) -> dict[str, Any]:
        selected = (feed or str(self.config.get("data.feed")) or "demo").strip().lower()
        if selected == "auto":
            selected = "binance" if _looks_like_binance(symbols) else "demo"
        if selected == "binance":
            live = self._binance or BinanceSource(
                self.lake,
                self.instruments,
                self.store,
                base_url=str(self.config.get("data.binance_base_url")),
            )
            self._binance = live
            instruments = [live.instrument(symbol) for symbol in symbols]
            artifact = live.bars(
                instrument_ids=[instrument.instrument_id for instrument in instruments],
                start=start,
                end=end,
                freq=freq,
                adjustment=adjustment,
                fields=fields,
                as_of=as_of,
            )
            self._record(artifact)
            return artifact.to_dict()
        if selected != "demo":
            raise ConfigError(f"unknown data feed {selected!r}; phase 1 ships demo and binance")
        instruments = [self._instrument(symbol, as_of) for symbol in symbols]
        artifact = self.source.bars(
            instrument_ids=[instrument.instrument_id for instrument in instruments],
            start=start,
            end=end,
            freq=freq,
            adjustment=adjustment,
            fields=fields,
            as_of=as_of,
        )
        self._record(artifact)
        return artifact.to_dict()

    def calendar(self, venue: str, start: str, end: str) -> dict[str, Any]:
        artifact = self.source.calendar(venue=venue, start=start, end=end)
        self._record(artifact)
        return artifact.to_dict()

    def universe(self, spec: str, as_of: str) -> dict[str, Any]:
        artifact = self.source.universe(spec=spec, as_of=as_of)
        self._record(artifact)
        return artifact.to_dict()

    def artifact(self, artifact_id: str, as_: str = "meta") -> Any:
        store, artifact = self._find(artifact_id)
        if as_ == "meta":
            return artifact.to_dict()
        if as_ == "path":
            return str(store.path_of(artifact))
        if as_ == "json":
            return store.read_json(artifact.id)
        if as_ == "text":
            return store.read_text(artifact.id)
        if as_ == "table":
            return read_table_rows(store, artifact)
        raise ValueError(f"unknown artifact view {as_!r}; use meta|json|table|text|path")

    def _find(self, artifact_id: str) -> tuple[ArtifactStore, Artifact]:
        candidates: list[ArtifactStore] = []
        if self._store is not None:
            candidates.append(self._store)
        runs_dir = self.root / "runs"
        if runs_dir.exists():
            for path in sorted(runs_dir.iterdir()):
                if path.is_dir() and path.name.startswith("run_"):
                    store = self._stores.get(path.name)
                    if store is None:
                        store = ArtifactStore(path.name, self.root, clock=self.clock)
                        self._stores[path.name] = store
                    candidates.append(store)
        for store in candidates:
            try:
                return store, store.get(artifact_id)
            except ArtifactNotFound:
                continue
        raise ArtifactNotFound(artifact_id)

    def _asset_class(self, instrument_id: str) -> AssetClass:
        try:
            return self.instruments.get(instrument_id).asset_class
        except InstrumentNotFound:
            return AssetClass.CRYPTO if instrument_id.startswith("cx_") else AssetClass.EQUITY

    def _annualisation_for(self, rows: Sequence[dict[str, Any]]) -> int:
        classes = {self._asset_class(str(row["instrument_id"])) for row in rows}
        if classes == {AssetClass.CRYPTO}:
            return 365
        if classes == {AssetClass.EQUITY}:
            return 252
        raise ValueError("a backtest cannot mix asset classes; split by class")

    def _cost_model(self, costs: dict[str, Any] | CostModel | None) -> CostModel:
        if isinstance(costs, CostModel):
            return costs
        if costs:
            return CostModel.from_dict(costs)
        return self._default_costs()

    def sources(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "demo",
                "live": False,
                "requires_key": False,
                "asset_classes": ["equity", "crypto"],
                "notes": "bundled fixture, offline",
            },
            {
                "name": "binance",
                "live": True,
                "requires_key": False,
                "asset_classes": ["crypto"],
                "notes": "public market data; BTCUSDT style pairs",
            },
        ]

    def _default_costs(self) -> CostModel:
        return CostModel(
            commission_bps=float(self.config.get("costs.commission_bps")),
            spread_bps=float(self.config.get("costs.spread_bps")),
            slippage=str(self.config.get("costs.slippage")),  # type: ignore[arg-type]
            impact_coef=float(self.config.get("costs.impact_coef")),
            borrow_bps_pa=float(self.config.get("costs.borrow_bps_pa")),
            financing_bps_pa=float(self.config.get("costs.financing_bps_pa")),
            min_ticket=float(self.config.get("costs.min_ticket")),
        )

    def backtest(
        self,
        data: str,
        strategy: str = "momentum",
        params: dict[str, Any] | None = None,
        costs: dict[str, Any] | CostModel | None = None,
        engine: str = "vector",
        seed: int | None = None,
    ) -> dict[str, Any]:
        if engine != "vector":
            raise ValueError("phase 1 ships engine='vector' only")
        source_store, bars_artifact = self._find(data)
        rows = read_table_rows(source_store, bars_artifact)
        if not rows:
            raise ValueError(f"artifact {data} contains no rows")
        annualisation = self._annualisation_for(rows)
        model = self._cost_model(costs)
        result = vector_backtest(
            rows,
            store=self.store,
            strategy=strategy,
            params=params,
            costs=model,
            annualisation=annualisation,
            seed=int(seed if seed is not None else self.config.get("demo.seed")),
            data_hash=bars_artifact.provenance.data_hash or bars_artifact.sha256,
        )
        report = self.store.write_json(result.to_dict(), kind="report", name="result")
        self.calls += 1
        self.artifact_ids.extend([result.equity, result.trades, result.positions, report.id])
        return {"result": result.to_dict(), "result_artifact": report.id}

    def sweep(
        self,
        data: str,
        param_space: dict[str, list[Any]],
        strategy: str = "momentum",
        costs: dict[str, Any] | CostModel | None = None,
        objective: str = "sharpe",
        seed: int | None = None,
    ) -> dict[str, Any]:
        source_store, bars_artifact = self._find(data)
        rows = read_table_rows(source_store, bars_artifact)
        if not rows:
            raise ValueError(f"artifact {data} contains no rows")
        annualisation = self._annualisation_for(rows)
        model = self._cost_model(costs)
        outcome = sweep_grid(
            rows,
            store=self.store,
            strategy=strategy,
            param_space=param_space,
            costs=model,
            annualisation=annualisation,
            seed=int(seed if seed is not None else self.config.get("demo.seed")),
            data_hash=bars_artifact.provenance.data_hash or bars_artifact.sha256,
            objective=objective,
        )
        report = self.store.write_json(
            outcome.result.to_dict(), kind="report", name="sweep_best_result"
        )
        self.calls += 1
        self.artifact_ids.extend(
            [
                outcome.trials_artifact.id,
                outcome.leaderboard_artifact.id,
                report.id,
                outcome.result.equity,
                outcome.result.trades,
                outcome.result.positions,
            ]
        )
        return {
            "best": outcome.result.to_dict(),
            "trials": outcome.trials_artifact.to_dict(),
            "leaderboard": outcome.leaderboard_artifact.to_dict(),
            "n_trials": outcome.n_trials,
            "objective": outcome.objective,
        }

    def execute(
        self,
        code: str,
        lang: str = "python",
        timeout_s: int = 60,
    ) -> dict[str, Any]:
        if lang not in {"python", "shell"}:
            raise ValueError("lang must be 'python' or 'shell'")
        scratch = self.root / "runs" / self.run.run_id / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        before = {path.name for path in scratch.iterdir()}
        script: Path | None = None
        if lang == "python":
            script = scratch / f"exec_{self.calls + 1}.py"
            script.write_text(code, encoding="utf-8")
            command: str | list[str] = [sys.executable, script.name]
        else:
            command = code
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=scratch,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                shell=lang == "shell",
                env=_clean_environment(),
            )
            stdout, stderr = completed.stdout, completed.stderr
            exit_code: int | None = completed.returncode
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr = exc.stderr if isinstance(exc.stderr, str) else ""
            exit_code = None
            timed_out = True
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        files = []
        for path in sorted(scratch.iterdir()):
            if not path.is_file() or path.name in before:
                continue
            if script is not None and path.name == script.name:
                continue
            files.append(
                {
                    "path": path.name,
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
        self.calls += 1
        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "elapsed_ms": elapsed_ms,
            "files": files,
        }


_SECRET_TOKENS = ("KEY", "SECRET", "TOKEN", "PASSWORD")


def _looks_like_binance(symbols: Sequence[str]) -> bool:
    from upwell.domain.data.sources.binance import _clean_pair

    try:
        for symbol in symbols:
            _clean_pair(symbol)
    except Exception:
        return False
    return True


def _clean_environment() -> dict[str, str]:
    cleaned = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper.startswith("UPWELL_"):
            continue
        if any(token in upper for token in _SECRET_TOKENS):
            continue
        cleaned[key] = value
    return cleaned
