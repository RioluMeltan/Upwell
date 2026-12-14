"""The MCP facade wraps the same toolbox; server construction is offline."""

from __future__ import annotations

import pytest

pytest.importorskip("fastmcp")

from upwell.mcp.app import build_servers
from upwell.mcp.toolbox import Toolbox


def test_three_servers_are_built(tmp_path) -> None:
    servers = build_servers(Toolbox(tmp_path))
    assert set(servers) == {"quant", "data", "knowledge"}
    assert servers["quant"].name == "quant"
    assert servers["data"].name == "data"
    assert servers["knowledge"].name == "knowledge"
