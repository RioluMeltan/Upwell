"""The phase-1 frame mounts, switches workspaces, and reads the ledger."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from textual.widgets import ContentSwitcher, DataTable, Input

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


def test_grid_puts_tiles_first_with_a_separator_then_transcript(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            assert app.theme == "upwell"
            assert app.current_theme.accent == "#5aa9e6"
            assert app.current_theme.variables["footer-key-foreground"] == "#5aa9e6"
            grid = app.query_one("#grid")
            assert [child.id for child in grid.children] == [
                "tiles",
                "chat-separator",
                "transcript",
            ]
            plate = app.query_one("#plate", Plate)
            assert set(plate._stats) == {"Runs", "Artifacts", "Feed", "Model", "Corpus"}
            await pilot.press("8")
            assert app.query_one("#switcher", ContentSwitcher).current == "claims"
            await pilot.press("2")
            assert app.query_one("#switcher", ContentSwitcher).current == "grid"

    asyncio.run(scenario())


def test_ask_upwell_prompt_is_only_visible_in_the_grid(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            prompt = app.query_one("#prompt", Input)
            assert prompt.placeholder == "❯  Ask Upwell…   (Tab to focus)"
            assert prompt.display is True
            await pilot.press("3")
            assert prompt.display is False
            await pilot.press("7")
            assert prompt.display is False
            await pilot.press("2")
            assert prompt.display is True

    asyncio.run(scenario())


def test_escape_clears_focus_and_returns_to_the_grid(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("7")
            await pilot.press("tab", "tab")  # into the model form
            assert app.focused is not None
            await pilot.press("escape")
            assert app.query_one("#switcher", ContentSwitcher).current == "grid"
            assert app.focused is None
            await pilot.press("3")
            assert app.query_one("#switcher", ContentSwitcher).current == "backtest"

    asyncio.run(scenario())


class _FakeModel:
    def plan(self, prompt: str, as_of: str) -> list[dict]:
        return [
            {
                "id": "A1",
                "goal": "fetch bars",
                "tool": "bars",
                "args": {
                    "symbols": ["SPY"],
                    "start": "2024-01-01",
                    "end": "2024-01-31",
                    "as_of": "2024-01-31T21:00:00Z",
                },
            }
        ]

    def work(self, task: dict, as_of: str) -> dict:
        return {"summary": str(task.get("goal"))}


def test_live_agent_updates_a_tile(tmp_path) -> None:
    app = UpwellApp(tmp_path, model_factory=lambda config: _FakeModel())

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("2")
            prompt = app.query_one("#prompt", Input)
            prompt.focus()
            prompt.value = "fetch SPY bars"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            tile = app.query_one("#tile-0", AgentTile)
            assert tile.state.agent_id == "A1"
            assert tile.state.status == "done"
            assert app._agent_running is False

    asyncio.run(scenario())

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
            from textual.widgets import OptionList

            menu = app.query_one("#config-menu", OptionList)
            assert menu.option_count >= 6

    asyncio.run(scenario())
