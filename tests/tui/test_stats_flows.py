"""Stats (9) and Flows (0) workspaces."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from textual.widgets import ContentSwitcher, DataTable, Static

from upwell.demo import run_demo
from upwell.domain.core.clock import FixedClock
from upwell.mcp.toolbox import Toolbox
from upwell.tui.app import UpwellApp

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


def test_stats_and_flows_bindings_and_empty_flows(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("9")
            assert app.query_one("#switcher", ContentSwitcher).current == "stats"
            table = app.query_one("#stats-table", DataTable)
            rows = [table.get_row_at(index) for index in range(table.row_count)]
            assert [str(row[0]) for row in rows] == [
                "runs",
                "artifacts",
                "calls",
                "spend",
                "tokens",
            ]
            assert str(rows[0][1]) == "0"

            await pilot.press("0")
            assert app.query_one("#switcher", ContentSwitcher).current == "flows"
            message = app.query_one("#flows-message", Static)
            assert "no flows committed" in str(message.content)

    asyncio.run(scenario())


def test_stats_counts_ledger_after_demo(tmp_path) -> None:
    run_demo(tmp_path, toolbox=Toolbox(tmp_path, clock=FIXED), out=lambda _: None)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("9")
            table = app.query_one("#stats-table", DataTable)
            values = {
                str(table.get_row_at(index)[0]): str(table.get_row_at(index)[1])
                for index in range(table.row_count)
            }
            assert int(values["runs"]) >= 1
            assert int(values["artifacts"]) > 0
            assert int(values["calls"]) > 0
            assert values["spend"].startswith("$")
            assert values["tokens"].replace(",", "").isdigit()

    asyncio.run(scenario())


def test_flows_lists_json_files_under_root(tmp_path) -> None:
    flows = tmp_path / "flows"
    flows.mkdir()
    (flows / "alpha.json").write_text('{"steps": []}\n', encoding="utf-8")
    (flows / "beta.json").write_text('{"steps": [1]}\n', encoding="utf-8")
    (flows / "notes.txt").write_text("ignored", encoding="utf-8")
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("0")
            table = app.query_one("#flows-table", DataTable)
            assert table.row_count == 2
            names = [str(table.get_row_at(index)[0]) for index in range(table.row_count)]
            assert names == ["alpha", "beta"]
            message = app.query_one("#flows-message", Static)
            assert "2 flow file(s)" in str(message.content)

    asyncio.run(scenario())
