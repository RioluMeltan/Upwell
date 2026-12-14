"""The phase-1 frame mounts, switches workspaces, and reads the ledger."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from textual.widgets import ContentSwitcher, DataTable

from upwell.demo import run_demo
from upwell.domain.core.clock import FixedClock
from upwell.mcp.toolbox import Toolbox
from upwell.tui.app import UpwellApp
from upwell.tui.widgets import AgentTile, Plate


def _seed_sweep(tmp_path) -> None:
    box = Toolbox(tmp_path, clock=FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC)))
    box.open_run("sweep")
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", "2024-12-31T21:00:00Z")
    box.sweep(bars["id"], {"lookback": [10, 20]})
    box.fit(bars["id"], ["open", "high", "low", "volume"])
    box.finish("ok")


FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


def _mount(app: UpwellApp) -> None:
    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            assert isinstance(app.query_one("#plate"), Plate)
            assert len(app.query(AgentTile)) == 4
            await pilot.press("3")
            assert app.query_one("#switcher", ContentSwitcher).current == "backtest"
            await pilot.press("4")
            assert app.query_one("#switcher", ContentSwitcher).current == "sweep"
            await pilot.press("6")
            assert app.query_one("#switcher", ContentSwitcher).current == "runs"
            await pilot.press("7")
            assert app.query_one("#switcher", ContentSwitcher).current == "config"
            await pilot.press("1")
            assert app.query_one("#switcher", ContentSwitcher).current == "research"
            await pilot.press("2")
            assert app.query_one("#switcher", ContentSwitcher).current == "grid"

    asyncio.run(scenario())


def test_frame_mounts_and_switches_workspaces(tmp_path) -> None:
    _mount(UpwellApp(tmp_path))


def test_screens_read_a_finished_demo_run(tmp_path) -> None:
    run_demo(tmp_path, toolbox=Toolbox(tmp_path, clock=FIXED), out=lambda _: None)
    _seed_sweep(tmp_path)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("4")
            sweep = app.query_one("#sweep-table", DataTable)
            assert sweep.row_count == 2
            await pilot.press("5")
            models = app.query_one("#models-table", DataTable)
            assert models.row_count >= 1
            await pilot.press("6")
            runs = app.query_one("#runs-table", DataTable)
            assert runs.row_count >= 1
            await pilot.press("3")
            metrics = app.query_one("#bt-metrics", DataTable)
            assert metrics.row_count >= 6
            await pilot.press("7")
            config = app.query_one("#config-table", DataTable)
            assert config.row_count >= 5

    asyncio.run(scenario())
