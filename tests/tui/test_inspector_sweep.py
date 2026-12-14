"""Backtest inspector and sweep action menu modals."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from textual.widgets import Button

from upwell.demo import run_demo
from upwell.domain.core.clock import FixedClock
from upwell.mcp.toolbox import Toolbox
from upwell.tui.app import UpwellApp
from upwell.tui.screens import InspectorScreen, SweepActionScreen

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


def _seed_sweep(tmp_path) -> None:
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("sweep")
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", "2024-12-31T21:00:00Z")
    box.sweep(bars["id"], {"lookback": [10, 20]})
    box.fit(bars["id"], ["open", "high", "low", "volume"])
    box.finish("ok")


def test_backtest_enter_opens_inspector_modal(tmp_path) -> None:
    run_demo(tmp_path, toolbox=Toolbox(tmp_path, clock=FIXED), out=lambda _: None)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("3")
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, InspectorScreen)
            details = app.screen.details
            assert details is not None
            report = app.screen.report_text
            assert str(details["run_id"]) in report
            assert str(details["artifact_id"]) in report
            assert str(details["sha256"]) in report
            assert "metrics:" in report
            assert "provenance:" in report
            assert '"sharpe"' in report
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, InspectorScreen)

    asyncio.run(scenario())


def test_backtest_enter_opens_inspector_without_result(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("3")
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, InspectorScreen)
            assert "no backtest result" in app.screen.report_text
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, InspectorScreen)
            assert app.query_one("#switcher").current == "backtest"

    asyncio.run(scenario())


def test_sweep_enter_opens_action_menu_and_use_params(tmp_path) -> None:
    _seed_sweep(tmp_path)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("4")
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, SweepActionScreen)
            assert app.screen.row is not None
            assert "lookback" in app.screen.body_text
            assert "sharpe" in app.screen.body_text
            app.screen.query_one("#sweep-use", Button).press()
            await pilot.pause()
            assert not isinstance(app.screen, SweepActionScreen)
            assert app.selected_params == {"lookback": 10}
            lines = "\n".join(line.text for line in app.query_one("#transcript").lines)
            assert "params selected" in lines

            await pilot.press("enter")
            assert isinstance(app.screen, SweepActionScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, SweepActionScreen)

    asyncio.run(scenario())
