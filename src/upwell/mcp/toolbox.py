"""The in-process toolbox: one implementation behind the CLI, MCP servers and agent."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from upwell.assets.demo_data import install_demo, load_instruments
from upwell.config import Config
from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.clock import Clock, SystemClock
from upwell.domain.core.errors import (
    ArtifactNotFound,
    ConfigError,
    InstrumentNotFound,
    LookAheadError,
)
from upwell.domain.core.hashing import hash_value, sha256_file
from upwell.domain.core.ids import new_model_id
from upwell.domain.core.ledger import Ledger, Run, RunStatus
from upwell.domain.core.result import Result
from upwell.domain.core.tables import read_table_rows, write_table_artifact
from upwell.domain.data.calendar import VenueCalendar
from upwell.domain.data.instruments import AssetClass, Instrument, InstrumentMaster
from upwell.domain.data.sources import text as text_sources
from upwell.domain.data.sources.binance import BinanceSource
from upwell.domain.data.sources.edgar import EdgarSource, RateLimiter
from upwell.domain.data.sources.fixture import FixtureSource
from upwell.domain.data.sources.fred import FredSource
from upwell.domain.data.store import LakeStore
from upwell.domain.engines.event import event_backtest
from upwell.domain.engines.news import news_backtest
from upwell.domain.engines.sweep import sweep_grid
from upwell.domain.engines.vector import prepare_portfolio, vector_backtest
from upwell.domain.engines.walkforward import walkforward_grid
from upwell.domain.knowledge import retrieve
from upwell.domain.models.contract import FeatureContract
from upwell.domain.models.forecast import forecast_series
from upwell.domain.models.linear import fit_ridge, predict_rows
from upwell.domain.models.registry import ESTIMATORS, ModelRecord
from upwell.domain.quant.costs import CostModel
from upwell.domain.quant.metrics import summarise
from upwell.domain.quant.sentiment import score_items
from upwell.limits import limits_report
from upwell.mcp.phase4_service import Phase4Mixin
from upwell.requirements import gate_tool, resolve_credential


class Toolbox(Phase4Mixin):
    def __init__(
        self,
        root: str | Path = ".",
        *,
        config: Config | None = None,
        clock: Clock | None = None,
        fred_fetch: Any | None = None,
        edgar_fetch: Any | None = None,
        edgar_rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = config or Config.load(root)
        self.clock = clock or SystemClock()
        self.fred_fetch = fred_fetch
        self.edgar_fetch = edgar_fetch
        self.edgar_rate_limiter = edgar_rate_limiter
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
        self.text_fetch: Any | None = None

    @property
    def run(self) -> Run:
        if self._run is None:
            raise ConfigError("no run is open; call open_run() before using the toolbox")
        return self._run

    @property
    def store(self) -> ArtifactStore:
        if self._store is None:
            raise ConfigError("no run is open; call open_run() before using the toolbox")
        return self._store

    @property
    def source(self) -> FixtureSource:
        if self._source is None:
            raise ConfigError("no run is open; call open_run() before using the toolbox")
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
        from upwell.domain.quant.kernels import build_hash, which

        changes.setdefault("kernel", which())
        changes.setdefault("kernel_build_hash", build_hash())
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

    def _data_root(self) -> Path:
        root = Path(str(self.config.get("data.root") or "data"))
        return root if root.is_absolute() else self.root / root

    @gate_tool("macro")
    def macro(
        self,
        series_ids: Sequence[str] | str,
        provider: str = "fred",
        vintage: str | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        if not as_of:
            raise ConfigError("macro is missing as_of; pass an ISO-8601 timestamp as as_of")
        ids = [series_ids] if isinstance(series_ids, str) else list(series_ids)
        values, _source = resolve_credential("fred", root=self.root, config=self.config)
        api_key = values.get("FRED_API_KEY") if values else None
        source = FredSource(
            self._data_root(),
            self.store,
            api_key=api_key,
            fetch=self.fred_fetch,
        )
        artifact = source.macro(
            ids,
            provider=provider,
            vintage=vintage,
            as_of=as_of,
        )
        self._record(artifact)
        return artifact.to_dict()

    @gate_tool("filings")
    def filings(
        self,
        identifier: str | None = None,
        forms: Sequence[str] | str | None = None,
        since: str | None = None,
        as_of: str | None = None,
        *,
        ticker: str | None = None,
        cik: str | None = None,
    ) -> dict[str, Any]:
        target = identifier or ticker or cik
        if not target:
            raise ConfigError(
                "filings is missing an identifier; pass a ticker such as AAPL or a numeric CIK"
            )
        if not as_of:
            raise ConfigError("filings is missing as_of; pass an ISO-8601 timestamp as as_of")
        values, _source = resolve_credential("sec-ua", root=self.root, config=self.config)
        user_agent = values.get("SEC_USER_AGENT", "") if values else ""
        source = EdgarSource(
            self._data_root(),
            self.store,
            user_agent=user_agent,
            config=self.config,
            fetch=self.edgar_fetch,
            rate_limiter=self.edgar_rate_limiter,
        )
        artifact = source.filings(target, forms=forms, since=since, as_of=as_of)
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
        raise ValueError(
            "backtest input mixes asset classes; run equities and crypto in separate backtests"
        )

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
            {
                "name": "fred",
                "live": True,
                "requires_key": True,
                "asset_classes": ["macro"],
                "notes": "FRED/ALFRED macro series; needs FRED_API_KEY",
            },
            {
                "name": "edgar",
                "live": True,
                "requires_key": False,
                "asset_classes": ["filings"],
                "notes": "needs SEC_USER_AGENT contact",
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

    def _with_nulls(
        self,
        result: Result,
        rows: Sequence[dict[str, Any]],
        strategy: str,
        params: dict[str, Any],
        model: CostModel,
        annualisation: int,
        seed: int,
        n_trials: int = 1,
    ) -> Result:
        if strategy not in {"momentum", "buy_and_hold"}:
            return result
        nulls: dict[str, Any] = {}
        for name in ("buy_and_hold", "lagged_signal", "shuffled_entry"):
            prepared = prepare_portfolio(rows, strategy=name, params=params, costs=model, seed=seed)
            metrics = summarise(
                prepared.returns,
                annualisation,
                turnover=prepared.turnover,
                cost_returns=prepared.costs,
                n_trials=n_trials,
            )
            nulls[name] = {
                key: metrics[key]
                for key in ("sharpe", "cagr", "max_dd", "total_return", "cost_drag_ann")
            }
            nulls[name]["n_trades"] = sum(len(item["trades"]) for item in prepared.per_instrument)
        return replace(result, nulls=nulls)

    def backtest(
        self,
        data: str,
        strategy: str = "momentum",
        params: dict[str, Any] | None = None,
        costs: dict[str, Any] | CostModel | None = None,
        engine: str = "vector",
        seed: int | None = None,
    ) -> dict[str, Any]:
        if engine not in {"vector", "event"}:
            raise ValueError("engine name is unknown; choose 'vector' or 'event'")
        source_store, bars_artifact = self._find(data)
        rows = read_table_rows(source_store, bars_artifact)
        if not rows:
            raise ValueError(f"artifact {data} contains no rows")
        annualisation = self._annualisation_for(rows)
        model = self._cost_model(costs)
        seed_value = int(seed if seed is not None else self.config.get("demo.seed"))
        data_hash = bars_artifact.provenance.data_hash or bars_artifact.sha256
        if strategy == "news_signal":
            scores_id = (params or {}).get("scores")
            if not scores_id:
                raise ValueError(
                    "news_signal is missing params['scores']; "
                    "pass a sentiment artifact id as params['scores']"
                )
            score_store, score_artifact = self._find(str(scores_id))
            scores = read_table_rows(score_store, score_artifact)
            options = dict(params or {})
            result = news_backtest(
                rows,
                scores,
                store=self.store,
                lag_sessions=int(options.get("lag_sessions", 1)),
                threshold=float(options.get("threshold", 0.0)),
                costs=model,
                annualisation=annualisation,
                seed=seed_value,
                data_hash=data_hash,
            )
            report = self.store.write_json(result.to_dict(), kind="report", name="result")
            self.calls += 1
            self.artifact_ids.extend([result.equity, result.trades, result.positions, report.id])
            return {"result": result.to_dict(), "result_artifact": report.id}
        if engine == "event":
            result = event_backtest(
                rows,
                store=self.store,
                strategy=strategy,
                params=params,
                costs=model,
                annualisation=annualisation,
                seed=seed_value,
                data_hash=data_hash,
            )
        else:
            result = vector_backtest(
                rows,
                store=self.store,
                strategy=strategy,
                params=params,
                costs=model,
                annualisation=annualisation,
                seed=seed_value,
                data_hash=data_hash,
            )
        result = self._with_nulls(
            result, rows, strategy, dict(params or {}), model, annualisation, seed_value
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
        seed_value = int(seed if seed is not None else self.config.get("demo.seed"))
        outcome = sweep_grid(
            rows,
            store=self.store,
            strategy=strategy,
            param_space=param_space,
            costs=model,
            annualisation=annualisation,
            seed=seed_value,
            data_hash=bars_artifact.provenance.data_hash or bars_artifact.sha256,
            objective=objective,
        )
        best_result = self._with_nulls(
            outcome.result,
            rows,
            strategy,
            dict(outcome.best["params"]),
            model,
            annualisation,
            seed_value,
            outcome.n_trials,
        )
        report = self.store.write_json(
            best_result.to_dict(), kind="report", name="sweep_best_result"
        )
        self.calls += 1
        self.artifact_ids.extend(
            [
                outcome.trials_artifact.id,
                outcome.leaderboard_artifact.id,
                report.id,
                best_result.equity,
                best_result.trades,
                best_result.positions,
            ]
        )
        return {
            "best": best_result.to_dict(),
            "trials": outcome.trials_artifact.to_dict(),
            "leaderboard": outcome.leaderboard_artifact.to_dict(),
            "n_trials": outcome.n_trials,
            "objective": outcome.objective,
        }

    def walkforward(
        self,
        data: str,
        param_space: dict[str, list[Any]],
        strategy: str = "momentum",
        windows: int = 4,
        costs: dict[str, Any] | CostModel | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        source_store, bars_artifact = self._find(data)
        rows = read_table_rows(source_store, bars_artifact)
        if not rows:
            raise ValueError(f"artifact {data} contains no rows")
        annualisation = self._annualisation_for(rows)
        model = self._cost_model(costs)
        seed_value = int(seed if seed is not None else self.config.get("demo.seed"))
        outcome = walkforward_grid(
            rows,
            store=self.store,
            strategy=strategy,
            param_space=param_space,
            windows=windows,
            costs=model,
            annualisation=annualisation,
            seed=seed_value,
            data_hash=bars_artifact.provenance.data_hash or bars_artifact.sha256,
        )
        result = self._with_nulls(
            outcome.result,
            rows,
            strategy,
            dict(outcome.result.strategy["params"]),
            model,
            annualisation,
            seed_value,
            outcome.n_trials,
        )
        report = self.store.write_json(result.to_dict(), kind="report", name="walkforward_result")
        self.calls += 1
        self.artifact_ids.extend([result.equity, result.trades, result.positions, report.id])
        return {
            "result": result.to_dict(),
            "windows": outcome.windows,
            "n_trials": outcome.n_trials,
            "result_artifact": report.id,
        }

    def leakage_check(
        self,
        data: str,
        strategy: str = "momentum",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source_store, bars_artifact = self._find(data)
        rows = read_table_rows(source_store, bars_artifact)
        if not rows:
            raise ValueError(f"artifact {data} contains no rows")
        annualisation = self._annualisation_for(rows)
        model = self._cost_model(None)
        seed_value = int(self.config.get("demo.seed"))
        options = dict(params or {"lookback": 20})
        checks: list[dict[str, Any]] = []

        try:
            event_backtest(
                rows,
                store=self.store,
                strategy="momentum_next_close",
                params=options,
                costs=model,
                annualisation=annualisation,
                seed=seed_value,
            )
            checks.append(
                {
                    "name": "future_read_blocked",
                    "passed": False,
                    "detail": "the leaky strategy ran; the guard failed",
                }
            )
        except LookAheadError as exc:
            checks.append({"name": "future_read_blocked", "passed": True, "detail": str(exc)})

        try:
            clean = event_backtest(
                rows,
                store=self.store,
                strategy=strategy,
                params=options,
                costs=model,
                annualisation=annualisation,
                seed=seed_value,
                data_hash=bars_artifact.provenance.data_hash or bars_artifact.sha256,
            )
            self.artifact_ids.extend([clean.equity, clean.trades, clean.positions])
            checks.append(
                {
                    "name": "clean_event_run",
                    "passed": True,
                    "detail": f"trades={clean.metrics['n_trades']}",
                }
            )
        except Exception as exc:  # a failed clean run is a finding, not a crash
            checks.append({"name": "clean_event_run", "passed": False, "detail": str(exc)})

        try:
            prepared = prepare_portfolio(
                rows, strategy="lagged_signal", params=options, costs=model, seed=seed_value
            )
            checks.append(
                {
                    "name": "null_models_computable",
                    "passed": bool(prepared.returns),
                    "detail": "lagged_signal produced returns",
                }
            )
        except Exception as exc:
            checks.append({"name": "null_models_computable", "passed": False, "detail": str(exc)})

        passed = all(check["passed"] for check in checks)
        report = self.store.write_json(
            {"strategy": strategy, "checks": checks, "passed": passed},
            kind="report",
            name="leakage_report",
        )
        self.calls += 1
        self.artifact_ids.append(report.id)
        return {
            "strategy": strategy,
            "checks": checks,
            "passed": passed,
            "report": report.to_dict(),
        }

    def limits(self) -> dict[str, Any]:
        return limits_report(self.root)

    def knowledge(
        self,
        query: str,
        k: int = 6,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rag_root = Path(str(self.config.get("rag.root")))
        if not rag_root.is_absolute():
            rag_root = self.root / rag_root
        result = retrieve(query, rag_root=rag_root, k=k, filters=filters)
        artifact = self.store.write_json(result, kind="report", name="knowledge")
        self.calls += 1
        self.artifact_ids.append(artifact.id)
        return {**result, "artifact": artifact.to_dict()}

    def news(
        self,
        query: str,
        since: str | None = None,
        until: str | None = None,
        sources: Sequence[str] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        rows = text_sources.news(
            query,
            since=since,
            until=until,
            limit=limit,
            fetch=self.text_fetch,
        )
        artifact = write_table_artifact(
            self.store,
            rows,
            name="news",
            provenance=Provenance(
                tool="news",
                args={
                    "query": query,
                    "since": since,
                    "until": until,
                    "sources": list(sources or ["google-news"]),
                    "limit": limit,
                },
            ),
        )
        self._record(artifact)
        return artifact.to_dict()

    def web_fetch(self, url: str, extract: str = "main") -> dict[str, Any]:
        result = text_sources.web_fetch(url, extract=extract, fetch=self.text_fetch)
        artifact = self.store.write_json(result, kind="report", name="web_fetch")
        self.calls += 1
        self.artifact_ids.append(artifact.id)
        return {**result, "artifact": artifact.to_dict()}

    def social(
        self,
        query: str,
        sites: Sequence[str] | None = None,
        since: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        result = text_sources.social(
            query,
            sites=sites,
            since=since,
            limit=limit,
            fetch=self.text_fetch,
        )
        artifact = write_table_artifact(
            self.store,
            result["items"],
            name="social",
            provenance=Provenance(
                tool="social",
                args={
                    "query": query,
                    "sites": list(sites or ["reddit"]),
                    "since": since,
                    "limit": limit,
                },
            ),
        )
        self._record(artifact)
        return {
            "artifact": artifact.to_dict(),
            "errors": result["errors"],
            "count": len(result["items"]),
        }

    def sentiment(
        self,
        items: str | Sequence[dict[str, Any]],
        model: str = "lexicon",
        relevance: str = "none",
        threshold: float = 0.0,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(items, str):
            source_store, source_artifact = self._find(items)
            rows = read_table_rows(source_store, source_artifact)
        else:
            rows = list(items)
        scored = score_items(
            rows,
            model=model,
            relevance=relevance,
            threshold=threshold,
            as_of=as_of,
        )
        artifact = write_table_artifact(
            self.store,
            scored,
            name="sentiment",
            provenance=Provenance(
                tool="sentiment",
                args={
                    "model": model,
                    "relevance": relevance,
                    "threshold": threshold,
                    "as_of": as_of,
                },
            ),
        )
        self._record(artifact)
        return {"artifact": artifact.to_dict(), "rows": len(scored)}

    def fit(
        self,
        data: str,
        features: Sequence[str],
        target: str = "close",
        estimator: str = "ridge",
        params: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if estimator not in ESTIMATORS:
            raise ConfigError(f"unknown estimator {estimator!r}; known: {sorted(ESTIMATORS)}")
        if estimator != "ridge":
            raise ConfigError(
                f"estimator {estimator!r} is not built in this cut; use ridge "
                "or install the [models] extra and extend the registry"
            )
        source_store, data_artifact = self._find(data)
        rows = read_table_rows(source_store, data_artifact)
        if not rows:
            raise ValueError(f"artifact {data} contains no rows")
        features = list(features)
        if not features:
            raise ConfigError("fit received no features; pass at least one feature column name")
        options = dict(params or {})
        seed_value = int(seed if seed is not None else self.config.get("demo.seed"))
        fitted = fit_ridge(
            rows,
            features=features,
            target=target,
            alpha=float(options.get("alpha", 1.0)),
            standardize=bool(options.get("standardize", True)),
            test_fraction=float(options.get("test_fraction", 0.2)),
        )
        model_id = new_model_id()
        weights = self.store.write_json(
            {key: fitted[key] for key in ("intercept", "coef", "means", "stds", "transform")},
            kind="report",
            name=f"model_weights_{model_id}",
        )
        contract = FeatureContract(
            names=tuple(features), dtypes={name: "float64" for name in features}
        )
        record = ModelRecord(
            model_id=model_id,
            estimator="ridge",
            artifact=weights.id,
            feature_contract=contract,
            target={"name": target},
            train={
                "start": fitted["train_start"],
                "end": fitted["train_end"],
                "n_obs": fitted["metrics"]["n_train"],
                "cv": "holdout",
            },
            params={"alpha": float(options.get("alpha", 1.0))},
            seed=seed_value,
            metrics=fitted["metrics"],
            provenance={
                "data_hash": data_artifact.provenance.data_hash or data_artifact.sha256,
                "code_hash": hash_value({"library": "upwell.domain.models.linear", "version": 1}),
            },
        )
        record_artifact = self.store.write_json(
            record.to_dict(), kind="report", name=f"model_{model_id}"
        )
        self.calls += 1
        self.artifact_ids.extend([weights.id, record_artifact.id])
        return {
            "model_id": model_id,
            "model": record.to_dict(),
            "model_artifact": record_artifact.to_dict(),
            "weights_artifact": weights.to_dict(),
        }

    def _find_model(self, model_id: str) -> tuple[ArtifactStore, ModelRecord, dict[str, Any]]:
        for run in reversed(self.ledger.list()):
            if self._store is not None and run.run_id == self.run.run_id:
                store = self._store
            else:
                store = self._stores.get(run.run_id)
                if store is None:
                    store = ArtifactStore(run.run_id, self.root, clock=self.clock)
                    self._stores[run.run_id] = store
            for artifact in reversed(store.list()):
                if not artifact.path.endswith(".json"):
                    continue
                payload = store.read_json(artifact.id)
                if isinstance(payload, dict) and payload.get("model_id") == model_id:
                    record = ModelRecord.from_dict(payload)
                    return store, record, store.read_json(record.artifact)
        raise ConfigError(f"model not found: {model_id}")

    def predict(self, model_id: str, data: str) -> dict[str, Any]:
        _, record, weights = self._find_model(model_id)
        source_store, data_artifact = self._find(data)
        rows = read_table_rows(source_store, data_artifact)
        if not rows:
            raise ValueError(f"artifact {data} contains no rows")
        columns = data_artifact.columns or list(rows[0])
        record.feature_contract.validate(columns)
        predictions = predict_rows(rows, contract=record.feature_contract, weights=weights)
        artifact = write_table_artifact(self.store, predictions, name="predictions")
        self.calls += 1
        self.artifact_ids.append(artifact.id)
        return {
            "model_id": model_id,
            "predictions": artifact.to_dict(),
            "rows": len(predictions),
            "features": list(record.feature_contract.names),
        }

    def forecast(
        self,
        data: str,
        column: str = "close",
        horizon: int = 20,
        model: str = "naive",
        mode: str = "rolling",
        quantiles: bool = True,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        source_store, data_artifact = self._find(data)
        rows = read_table_rows(source_store, data_artifact)
        if as_of:
            rows = [row for row in rows if str(row.get("ts", ""))[:10] <= as_of[:10]]
        result = forecast_series(
            rows,
            column=column,
            horizon=horizon,
            model=model,
            mode=mode,
            quantiles=quantiles,
        )
        artifact = self.store.write_json(result, kind="report", name="forecast")
        self.calls += 1
        self.artifact_ids.append(artifact.id)
        return {"forecast": result, "artifact": artifact.to_dict()}

    def execute(
        self,
        code: str,
        lang: str = "python",
        timeout_s: int = 60,
    ) -> dict[str, Any]:
        if lang not in {"python", "shell"}:
            raise ValueError("lang is unknown; choose 'python' or 'shell'")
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
