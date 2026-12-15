"""The MCP facade lists servers/tools, builds lazily and wraps the job queue."""

from __future__ import annotations

import subprocess
import sys

import pytest

from upwell.jobs import JobQueue
from upwell.mcp import facade
from upwell.mcp.facade import (
    SERVER_NAMES,
    build_for_clients,
    build_servers,
    job_error,
    job_result,
    job_snapshot,
    job_status,
    list_servers,
    list_tools,
    server_info,
    submit_job,
    submit_long_run,
    submit_sweep,
    submit_walkforward,
)


def test_importing_facade_does_not_require_fastmcp() -> None:
    code = (
        "import sys;"
        "import upwell.mcp.facade as f;"
        "assert 'fastmcp' not in sys.modules, 'fastmcp imported eagerly';"
        "assert f.list_servers() == ['quant', 'data', 'knowledge'];"
        "print(len(f.list_servers()))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "3"


def test_facade_lists_three_servers_and_their_tools() -> None:
    assert list_servers() == ["quant", "data", "knowledge"]
    assert SERVER_NAMES == ("quant", "data", "knowledge")
    tools = list_tools()
    assert isinstance(tools, dict)
    assert list(tools) == ["quant", "data", "knowledge"]
    assert "backtest" in tools["quant"]
    assert {"sweep", "walkforward", "exec"} <= set(tools["quant"])
    assert {"bars", "calendar", "universe"} <= set(tools["data"])
    assert tools["knowledge"] == ["limits", "knowledge"]
    assert list_tools("quant") == tools["quant"]
    with pytest.raises(ValueError):
        list_tools("bogus")
    info = server_info()
    assert [entry["name"] for entry in info] == ["quant", "data", "knowledge"]
    assert all(entry["tools"] for entry in info)
    assert facade.server_info() == info


def test_build_servers_for_external_clients(tmp_path) -> None:
    pytest.importorskip("fastmcp")
    from upwell.mcp.toolbox import Toolbox

    toolbox = Toolbox(tmp_path)
    built = build_servers(toolbox)
    assert set(built) == {"quant", "data", "knowledge"}
    assert built["quant"].name == "quant"
    assert built["data"].name == "data"
    assert built["knowledge"].name == "knowledge"
    only = build_for_clients(toolbox, servers=("quant",))
    assert set(only) == {"quant"}
    assert only["quant"].name == "quant"
    with pytest.raises(ValueError):
        build_servers(toolbox, servers=("bogus",))


def test_job_wrappers_call_the_queue() -> None:
    with JobQueue() as queue:
        job_id = submit_job(queue, lambda value: value * 2, 21, name="double")
        assert job_status(queue, job_id) in {"queued", "running", "done"}
        assert job_result(queue, job_id, timeout=5) == 42
        assert job_status(queue, job_id) == "done"
        snapshot = job_snapshot(queue, job_id)
        assert snapshot["status"] == "done"
        assert snapshot["name"] == "double"
        assert job_error(queue, job_id) is None


def test_long_run_wrappers_submit_sweep_and_walkforward() -> None:
    class FakeToolbox:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def sweep(self, data: str, param_space: dict[str, list[int]], **kwargs: object):
            self.calls.append(("sweep", data))
            return {"kind": "sweep", "data": data, "kwargs": kwargs}

        def walkforward(
            self,
            data: str,
            param_space: dict[str, list[int]],
            **kwargs: object,
        ):
            self.calls.append(("walkforward", data))
            return {"kind": "walkforward", "data": data, "kwargs": kwargs}

    toolbox = FakeToolbox()
    with JobQueue() as queue:
        sweep_id = submit_sweep(
            queue,
            toolbox,
            "art_bars",
            {"lookback": [10, 20]},
            objective="sharpe",
        )
        walk_id = submit_walkforward(
            queue,
            toolbox,
            "art_bars",
            {"lookback": [10, 20]},
            windows=3,
        )
        assert job_result(queue, sweep_id, timeout=5)["kind"] == "sweep"
        assert job_result(queue, walk_id, timeout=5)["kind"] == "walkforward"
        assert job_result(queue, walk_id, timeout=5)["kwargs"]["windows"] == 3
        assert toolbox.calls == [("sweep", "art_bars"), ("walkforward", "art_bars")]

        generic_id = submit_long_run(queue, toolbox, "sweep", "art_other", {"x": [1]})
        assert job_result(queue, generic_id, timeout=5)["data"] == "art_other"
        with pytest.raises(ValueError):
            submit_long_run(queue, toolbox, "backtest")
