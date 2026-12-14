"""FastMCP servers generated around the same toolbox the CLI uses."""

from __future__ import annotations

from typing import Any

from upwell.mcp.toolbox import Toolbox


def build_quant_server(toolbox: Toolbox) -> Any:
    from fastmcp import FastMCP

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

    @server.tool(name="exec")
    def execute(code: str, lang: str = "python", timeout_s: int = 60) -> dict[str, Any]:
        """Run code in the run's scratch directory with a timeout."""
        return toolbox.execute(code, lang=lang, timeout_s=timeout_s)

    return server


def build_data_server(toolbox: Toolbox) -> Any:
    from fastmcp import FastMCP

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

    return server


def build_knowledge_server(toolbox: Toolbox | None = None) -> Any:
    from fastmcp import FastMCP

    server = FastMCP("knowledge")
    if toolbox is not None:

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

    return server


def build_servers(toolbox: Toolbox) -> dict[str, Any]:
    return {
        "quant": build_quant_server(toolbox),
        "data": build_data_server(toolbox),
        "knowledge": build_knowledge_server(toolbox),
    }
