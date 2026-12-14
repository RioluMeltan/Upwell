"""Ctrl-K command palette and colon command line."""

from __future__ import annotations

import asyncio

from textual.widgets import ContentSwitcher, Input, OptionList, RichLog

from upwell.tui.app import UpwellApp
from upwell.tui.screens import CommandLineScreen, CommandPalette


def _transcript_text(app: UpwellApp) -> str:
    log = app.query_one("#transcript", RichLog)
    return "\n".join(line.text for line in log.lines)


def test_palette_filters_and_switches_workspace(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("ctrl+k")
            assert isinstance(app.screen, CommandPalette)
            palette_input = app.screen.query_one("#palette-input", Input)
            palette_input.value = "backtest"
            await pilot.pause()
            options = app.screen.query_one("#palette-options", OptionList)
            assert options.option_count == 1
            await pilot.press("enter")
            await pilot.pause()
            assert not isinstance(app.screen, CommandPalette)
            assert app.query_one("#switcher", ContentSwitcher).current == "backtest"

    asyncio.run(scenario())


def test_palette_escape_closes(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("ctrl+k")
            assert isinstance(app.screen, CommandPalette)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, CommandPalette)

    asyncio.run(scenario())


def test_palette_demo_message_and_reload_config(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("ctrl+k")
            palette_input = app.screen.query_one("#palette-input", Input)
            palette_input.value = "demo"
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert "upwell demo" in _transcript_text(app)

            (tmp_path / "upwell.toml").write_text(
                "[costs]\ncommission_bps = 3.0\n", encoding="utf-8"
            )
            await pilot.press("ctrl+k")
            palette_input = app.screen.query_one("#palette-input", Input)
            palette_input.value = "reload"
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert app.config.get("costs.commission_bps") == 3.0

    asyncio.run(scenario())


def test_command_line_switches_workspace(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press(":")
            assert isinstance(app.screen, CommandLineScreen)
            app.screen.query_one("#command-input", Input).value = "4"
            await pilot.press("enter")
            await pilot.pause()
            assert not isinstance(app.screen, CommandLineScreen)
            assert app.query_one("#switcher", ContentSwitcher).current == "sweep"

    asyncio.run(scenario())


def test_command_line_config_set_parses_and_saves(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press(":")
            app.screen.query_one(
                "#command-input", Input
            ).value = "config set costs.commission_bps 1.5"
            await pilot.press("enter")
            await pilot.pause()
            assert app.config.get("costs.commission_bps") == 1.5
            assert app.config.explain("costs.commission_bps")["source"] == "upwell.toml"

            await pilot.press(":")
            app.screen.query_one("#command-input", Input).value = "config set agent.max_workers 2"
            await pilot.press("enter")
            await pilot.pause()
            assert app.config.get("agent.max_workers") == 2
            assert isinstance(app.config.get("agent.max_workers"), int)

    asyncio.run(scenario())
    text = (tmp_path / "upwell.toml").read_text(encoding="utf-8")
    assert "commission_bps = 1.5" in text
    assert "max_workers = 2" in text


def test_command_line_unknown_command_and_escape(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press(":")
            app.screen.query_one("#command-input", Input).value = "frobnicate"
            await pilot.press("enter")
            await pilot.pause()
            assert "unknown command" in _transcript_text(app)

            await pilot.press(":")
            assert isinstance(app.screen, CommandLineScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, CommandLineScreen)
            assert app.query_one("#switcher", ContentSwitcher).current == "grid"

    asyncio.run(scenario())
