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

    return server


def build_knowledge_server() -> Any:
    from fastmcp import FastMCP

    return FastMCP("knowledge")


def build_servers(toolbox: Toolbox) -> dict[str, Any]:
    return {
        "quant": build_quant_server(toolbox),
        "data": build_data_server(toolbox),
        "knowledge": build_knowledge_server(),
    }
