"""MCP facade helpers: server/tool discovery, client builders and job wrappers.

FastMCP is imported only when a server is actually built, so importing this
module (or listing the servers) works on the stdlib-only install.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from upwell.jobs import JobQueue, JobStatus

if TYPE_CHECKING:
    from upwell.mcp.toolbox import Toolbox

SERVER_NAMES: tuple[str, ...] = ("quant", "data", "knowledge")

TOOLS_BY_SERVER: dict[str, tuple[str, ...]] = {
    "quant": (
        "backtest",
        "artifact",
        "sweep",
        "walkforward",
        "leakage_check",
        "sentiment",
        "fit",
        "predict",
        "forecast",
        "exec",
    ),
    "data": (
        "bars",
        "calendar",
        "universe",
        "news",
        "web_fetch",
        "social",
        "macro",
        "filings",
    ),
    "knowledge": (
        "limits",
        "knowledge",
    ),
}


def list_servers() -> list[str]:
    """The three MCP servers, in stable order."""
    return list(SERVER_NAMES)


def list_tools(server_name: str | None = None) -> dict[str, list[str]] | list[str]:
    """List tools per server, or the tools on one server by name."""
    if server_name is None:
        return {name: list(TOOLS_BY_SERVER[name]) for name in SERVER_NAMES}
    if server_name not in TOOLS_BY_SERVER:
        raise ValueError(f"unknown server {server_name!r}; choose from {', '.join(SERVER_NAMES)}")
    return list(TOOLS_BY_SERVER[server_name])


def server_info() -> list[dict[str, Any]]:
    """A JSON-safe description of every server and its tools."""
    return [{"name": name, "tools": list(TOOLS_BY_SERVER[name])} for name in SERVER_NAMES]


def build_servers(
    toolbox: Toolbox,
    *,
    servers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build FastMCP servers for external clients; FastMCP is imported lazily."""
    if servers is not None:
        unknown = [name for name in servers if name not in TOOLS_BY_SERVER]
        if unknown:
            raise ValueError(
                f"unknown server(s) {unknown!r}; choose from {', '.join(SERVER_NAMES)}"
            )
    from upwell.mcp.app import build_servers as _build_servers

    built = _build_servers(toolbox)
    if servers is None:
        return built
    return {name: built[name] for name in servers}


# Readable alias for callers turning the toolbox into client-facing servers.
build_for_clients = build_servers


def build_server(name: str, toolbox: Toolbox) -> Any:
    """Build one named server for an external MCP client."""
    return build_servers(toolbox, servers=(name,))[name]


def submit_job(
    queue: JobQueue,
    fn: Callable[..., Any],
    *args: Any,
    name: str | None = None,
    **kwargs: Any,
) -> str:
    """Submit a callable to the in-process job queue."""
    return queue.submit(fn, *args, name=name, **kwargs)


def job_status(queue: JobQueue, job_id: str) -> JobStatus:
    return queue.status(job_id)


def job_snapshot(queue: JobQueue, job_id: str) -> dict[str, Any]:
    return queue.info(job_id)


def job_result(queue: JobQueue, job_id: str, *, timeout: float | None = None) -> Any:
    return queue.result(job_id, timeout=timeout)


def job_error(queue: JobQueue, job_id: str) -> str | None:
    return queue.error(job_id)


def submit_long_run(
    queue: JobQueue,
    toolbox: Toolbox,
    tool: str,
    *args: Any,
    **kwargs: Any,
) -> str:
    """Submit ``toolbox.sweep`` or ``toolbox.walkforward`` off the transcript."""
    if tool not in {"sweep", "walkforward"}:
        raise ValueError("long-run job was requested for another tool; choose sweep or walkforward")
    handler = getattr(toolbox, tool)
    return queue.submit(handler, *args, name=tool, **kwargs)


def submit_sweep(
    queue: JobQueue,
    toolbox: Toolbox,
    data: str,
    param_space: dict[str, list[Any]],
    *,
    strategy: str = "momentum",
    costs: dict[str, Any] | None = None,
    objective: str = "sharpe",
    seed: int | None = None,
) -> str:
    return queue.submit(
        toolbox.sweep,
        data,
        param_space,
        strategy=strategy,
        costs=costs,
        objective=objective,
        seed=seed,
        name="sweep",
    )


def submit_walkforward(
    queue: JobQueue,
    toolbox: Toolbox,
    data: str,
    param_space: dict[str, list[Any]],
    *,
    strategy: str = "momentum",
    windows: int = 4,
    costs: dict[str, Any] | None = None,
    seed: int | None = None,
) -> str:
    return queue.submit(
        toolbox.walkforward,
        data,
        param_space,
        strategy=strategy,
        windows=windows,
        costs=costs,
        seed=seed,
        name="walkforward",
    )


__all__ = [
    "SERVER_NAMES",
    "TOOLS_BY_SERVER",
    "build_for_clients",
    "build_server",
    "build_servers",
    "job_error",
    "job_result",
    "job_snapshot",
    "job_status",
    "list_servers",
    "list_tools",
    "server_info",
    "submit_job",
    "submit_long_run",
    "submit_sweep",
    "submit_walkforward",
]
