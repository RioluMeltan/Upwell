"""FastMCP servers generated around the same toolbox the CLI uses."""

from __future__ import annotations

from typing import Any, cast

from upwell.mcp.toolbox import Toolbox
from upwell.requirements import gated_toolbox


def build_quant_server(toolbox: Toolbox) -> Any:
    from fastmcp import FastMCP

    toolbox = cast(Any, gated_toolbox(toolbox))
    server = FastMCP("quant")

    @server.tool
    def backtest(
        data: str,
        strategy: str = "momentum",
        params: dict[str, Any] | None = None,
        costs: dict[str, Any] | None = None,
        engine: str = "vector",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run a strategy over a bars artifact; returns one canonical Result."""
        return toolbox.backtest(
            data,
            strategy=strategy,
            params=params,
            costs=costs,
            engine=engine,
            seed=seed,
        )

    @server.tool
    def artifact(artifact_id: str, as_format: str = "meta") -> Any:
        """Fetch an artifact by id as meta, json, table, text or path."""
        return toolbox.artifact(artifact_id, as_=as_format)

    @server.tool
    def sweep(
        data: str,
        param_space: dict[str, list[Any]],
        strategy: str = "momentum",
        costs: dict[str, Any] | None = None,
        objective: str = "sharpe",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run a parameter grid; every trial is recorded and the winner deflated."""
        return toolbox.sweep(
            data,
            param_space,
            strategy=strategy,
            costs=costs,
            objective=objective,
            seed=seed,
        )

    @server.tool
    def walkforward(
        data: str,
        param_space: dict[str, list[Any]],
        strategy: str = "momentum",
        windows: int = 4,
        costs: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Optimise in-sample, trade out-of-sample, stitch one OOS curve."""
        return toolbox.walkforward(
            data,
            param_space,
            strategy=strategy,
            windows=windows,
            costs=costs,
            seed=seed,
        )

    @server.tool
    def leakage_check(
        data: str,
        strategy: str = "momentum",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the point-in-time probes; future reads must be blocked."""
        return toolbox.leakage_check(data, strategy=strategy, params=params)

    @server.tool
    def sentiment(
        items: str,
        model: str = "lexicon",
        relevance: str = "none",
        threshold: float = 0.0,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Score a news artifact; only items published at or before as_of survive."""
        return toolbox.sentiment(
            items, model=model, relevance=relevance, threshold=threshold, as_of=as_of
        )

    @server.tool
    def fit(
        data: str,
        features: list[str],
        target: str = "close",
        estimator: str = "ridge",
        params: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Fit a model and record the feature contract."""
        return toolbox.fit(
            data, features, target=target, estimator=estimator, params=params, seed=seed
        )

    @server.tool
    def predict(model_id: str, data: str) -> dict[str, Any]:
        """Predict from a fitted model; feature order is enforced."""
        return toolbox.predict(model_id, data)

    @server.tool
    def forecast(
        data: str,
        column: str = "close",
        horizon: int = 20,
        model: str = "naive",
        mode: str = "rolling",
    ) -> dict[str, Any]:
        """Forecast with rolling-origin evaluation and quantiles."""
        return toolbox.forecast(data, column=column, horizon=horizon, model=model, mode=mode)

    @server.tool
    def factors(
        action: str = "list", name: str | None = None, expr: str | None = None
    ) -> dict[str, Any]:
        """Define, list or show restricted-DSL factors."""
        return toolbox.factors(action=action, name=name, expr=expr)

    @server.tool
    def factor_eval(
        factor: str,
        panel: dict[str, Any],
        horizon: int = 1,
        groups: int = 5,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate a factor cross-sectionally: RankIC, ICIR, HAC t, decay."""
        return toolbox.factor_eval(factor, panel, horizon=horizon, groups=groups, as_of=as_of)

    @server.tool
    def optimize(
        method: str = "min_var",
        returns: Any = None,
        constraints: dict[str, Any] | None = None,
        views: Any = None,
    ) -> dict[str, Any]:
        """Optimise portfolio weights and report ex-ante risk."""
        return toolbox.optimize(
            method=method, returns=returns, constraints=constraints, views=views
        )

    @server.tool
    def rebalance(
        weights: dict[str, float],
        positions: dict[str, Any],
        lots: Any = None,
        drift_band: float = 0.02,
        costs: dict[str, Any] | None = None,
        prices: dict[str, float] | None = None,
        equity: float | None = None,
    ) -> dict[str, Any]:
        """Turn target weights into lot-rounded trades with estimated cost."""
        return toolbox.rebalance(
            weights,
            positions,
            lots=lots,
            drift_band=drift_band,
            costs=costs,
            prices=prices,
            equity=equity,
        )

    @server.tool
    def risk(
        portfolio: dict[str, Any], as_of: str | None = None, what: str = "var"
    ) -> dict[str, Any]:
        """VaR/CVaR, Kelly fraction or stress scenarios."""
        return toolbox.risk(portfolio, as_of=as_of, what=what)

    @server.tool
    def monte_carlo(
        run_id: str | None = None,
        method: str = "block_bootstrap",
        n: int = 1000,
        seed: int = 8123,
    ) -> dict[str, Any]:
        """Block-bootstrap or iid Monte Carlo over a finished run's returns."""
        return toolbox.monte_carlo(run_id=run_id, method=method, n=n, seed=seed)

    @server.tool
    def order(
        action: str = "place",
        symbol: str | None = None,
        qty: float = 0.0,
        type: str = "market",
        tif: str = "day",
        limit: float | None = None,
        order_id: str | None = None,
        side: str = "buy",
    ) -> dict[str, Any]:
        """Paper-only order gate: place, cancel or flatten."""
        return toolbox.order(
            action=action,
            symbol=symbol,
            qty=qty,
            type=type,
            tif=tif,
            limit=limit,
            order_id=order_id,
            side=side,
        )

    @server.tool
    def account(what: str = "positions") -> dict[str, Any]:
        """Paper account snapshot: positions, pnl or orders."""
        return toolbox.account(what=what)

    @server.tool(name="exec")
    def execute(code: str, lang: str = "python", timeout_s: int = 60) -> dict[str, Any]:
        """Run code in the run's scratch directory with a timeout."""
        return toolbox.execute(code, lang=lang, timeout_s=timeout_s)

    return server


def build_data_server(toolbox: Toolbox) -> Any:
    from fastmcp import FastMCP

    toolbox = cast(Any, gated_toolbox(toolbox))
    server = FastMCP("data")

    @server.tool
    def bars(
        symbols: list[str],
        start: str,
        end: str,
        as_of: str,
        freq: str = "1d",
        adjustment: str = "none",
        feed: str = "demo",
    ) -> dict[str, Any]:
        """Point-in-time OHLCV; returns a table artifact handle and data hash."""
        return toolbox.bars(
            symbols,
            start,
            end,
            as_of,
            freq=freq,
            adjustment=adjustment,
            feed=feed,
        )

    @server.tool
    def calendar(venue: str, start: str, end: str) -> dict[str, Any]:
        """Sessions, half-days and the venue's annualisation count."""
        return toolbox.calendar(venue, start, end)

    @server.tool
    def universe(spec: str, as_of: str) -> dict[str, Any]:
        """Constituents valid at a date, including delisted names."""
        return toolbox.universe(spec, as_of)

    @server.tool
    def news(
        query: str,
        since: str | None = None,
        until: str | None = None,
        sources: list[str] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Timestamped, deduplicated news items; every item carries published_at."""
        return toolbox.news(query, since=since, until=until, sources=sources, limit=limit)

    @server.tool
    def web_fetch(url: str, extract: str = "main") -> dict[str, Any]:
        """Clean text out of a page, for following a trail."""
        return toolbox.web_fetch(url, extract=extract)

    @server.tool
    def social(
        query: str,
        sites: list[str] | None = None,
        since: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Timestamped public posts per site."""
        return toolbox.social(query, sites=sites, since=since, limit=limit)

    @server.tool
    def macro(
        series_ids: list[str],
        as_of: str,
        provider: str = "fred",
        vintage: str | None = None,
    ) -> dict[str, Any]:
        """Vintage-aware FRED/ALFRED macro series."""
        return toolbox.macro(
            series_ids,
            provider=provider,
            vintage=vintage,
            as_of=as_of,
        )

    @server.tool
    def filings(
        identifier: str,
        as_of: str,
        forms: list[str] | None = None,
        since: str | None = None,
    ) -> dict[str, Any]:
        """SEC EDGAR filings filtered on acceptance datetime."""
        return toolbox.filings(
            identifier,
            forms=forms,
            since=since,
            as_of=as_of,
        )

    return server


def build_knowledge_server(toolbox: Toolbox | None = None) -> Any:
    from fastmcp import FastMCP

    server = FastMCP("knowledge")
    if toolbox is not None:
        toolbox = cast(Any, gated_toolbox(toolbox))

        @server.tool
        def limits() -> dict[str, Any]:
            """The measured floor, data depth and refusal list."""
            return toolbox.limits()

        @server.tool
        def knowledge(
            query: str,
            k: int = 6,
            filters: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            """Cited retrieval over the indexed corpus; k capped at 10."""
            return toolbox.knowledge(query, k=k, filters=filters)

        @server.tool
        def memory(
            action: str = "recall",
            kind: str | None = None,
            body: dict[str, Any] | None = None,
            evidence: list[str] | None = None,
            query: str = "",
            claim_id: str | None = None,
            status: str | None = None,
            reason: str = "",
            limit: int = 10,
            as_of: str | None = None,
        ) -> dict[str, Any]:
            """Persistent register: claims, pre-registrations, negative results, lessons."""
            return toolbox.memory(
                action=action,
                kind=kind,
                body=body,
                evidence=evidence,
                query=query,
                claim_id=claim_id,
                status=status,
                reason=reason,
                limit=limit,
                as_of=as_of,
            )

        @server.tool
        def skill(
            action: str = "list", name: str | None = None, query: str = "", limit: int = 10
        ) -> dict[str, Any]:
            """Skill index and progressive disclosure."""
            return toolbox.skill(action=action, name=name, query=query, limit=limit)

        @server.tool
        def flow(
            action: str = "list",
            name: str | None = None,
            graph: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
            run_id: str | None = None,
        ) -> dict[str, Any]:
            """Deterministic flows: run, save, validate, compile, list."""
            return toolbox.flow(action=action, name=name, graph=graph, params=params, run_id=run_id)

        @server.tool
        def debate(
            question: str,
            rounds: int = 3,
            max_args: int = 4,
            evidence: list[str] | None = None,
        ) -> dict[str, Any]:
            """Bull/bear/judge panel; uncited sides report no_case_made."""
            return toolbox.debate(question, rounds=rounds, max_args=max_args, evidence=evidence)

        @server.tool
        def stats(
            scope: str | None = None,
            run_id: str | None = None,
            by: str = "run_id",
            json: bool = False,
        ) -> dict[str, Any]:
            """Telemetry metrics and ledger reconciliation."""
            return toolbox.stats(scope=scope, run_id=run_id, by=by, json=json)

        @server.tool
        def delegate(tasks: list[dict[str, Any]], max_workers: int = 4) -> dict[str, Any]:
            """Delegate tool tasks to a bounded worker set (depth 1)."""
            return toolbox.delegate(tasks, max_workers=max_workers)

    return server


def build_servers(toolbox: Toolbox) -> dict[str, Any]:
    return {
        "quant": build_quant_server(toolbox),
        "data": build_data_server(toolbox),
        "knowledge": build_knowledge_server(toolbox),
    }
