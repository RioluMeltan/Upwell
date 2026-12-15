"""Costs, Keys and Sources panes in Config."""

from __future__ import annotations

import asyncio

from textual.widgets import Button, DataTable, Input, OptionList, Select, Static

from upwell.agent.keys import KeyStore
from upwell.tui.app import UpwellApp


def test_costs_editor_writes_config_and_updates_app(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            app.query_one("#costs-commission-bps", Input).value = "1.25"
            app.query_one("#costs-spread-bps", Input).value = "2.5"
            app.query_one("#costs-slippage", Select).value = "linear"
            app.query_one("#costs-impact-coef", Input).value = "0.25"
            app.query_one("#costs-save", Button).press()
            await pilot.pause()
            status = app.query_one("#costs-status", Static)
            assert "Saved" in str(status.content)

    asyncio.run(scenario())
    text = (tmp_path / "upwell.toml").read_text(encoding="utf-8")
    assert "[costs]" in text
    assert "commission_bps = 1.25" in text
    assert "spread_bps = 2.5" in text
    assert 'slippage = "linear"' in text
    assert "impact_coef = 0.25" in text
    assert app.config.get("costs.commission_bps") == 1.25
    assert app.config.get("costs.slippage") == "linear"
    assert app.config.explain("costs.commission_bps")["source"] == "upwell.toml"


def test_costs_editor_rejects_non_numeric_values(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            app.query_one("#costs-commission-bps", Input).value = "not-a-number"
            app.query_one("#costs-save", Button).press()
            await pilot.pause()
            status = app.query_one("#costs-status", Static)
            assert "invalid number" in str(status.content)

    asyncio.run(scenario())
    assert app.config.get("costs.commission_bps") == 0.5
    assert not (tmp_path / "upwell.toml").exists()


def test_keys_editor_stores_key_and_shows_source(tmp_path, monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_set(self, provider: str, secret: str) -> None:
        calls.append((provider, secret))

    def fake_source(self, provider: str, env_var: str | None) -> str:
        return "env:OPENAI_API_KEY"

    monkeypatch.setattr(KeyStore, "set", fake_set)
    monkeypatch.setattr(KeyStore, "source", fake_source)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            status = app.query_one("#keys-status", Static)
            assert "env:OPENAI_API_KEY" in str(status.content)
            key_input = app.query_one("#keys-key", Input)
            assert key_input.password is True
            key_input.value = "sk-secret"
            app.query_one("#keys-save", Button).press()
            await pilot.pause()
            assert calls == [("openai", "sk-secret")]
            assert key_input.value == ""
            assert "stored" in str(status.content)

    asyncio.run(scenario())


def test_keys_editor_reports_keyring_failure(tmp_path, monkeypatch) -> None:
    def fail_set(self, provider: str, secret: str) -> None:
        raise RuntimeError("keyring unavailable")

    monkeypatch.setattr(KeyStore, "set", fail_set)
    monkeypatch.setattr(KeyStore, "source", lambda self, provider, env_var: None)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            key_input = app.query_one("#keys-key", Input)
            key_input.value = "sk-secret"
            app.query_one("#keys-save", Button).press()
            await pilot.pause()
            status = app.query_one("#keys-status", Static)
            assert "not stored" in str(status.content)
            assert "keyring unavailable" in str(status.content)
            assert key_input.value == "sk-secret"

    asyncio.run(scenario())


def test_settings_menu_switches_panes_and_forms_apply_immediately(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            menu = app.query_one("#config-menu", OptionList)
            assert menu.option_count == 7
            switcher = app.query_one("#config-pane")
            assert switcher.current == "models"
            menu.highlighted = 1
            await pilot.pause()
            assert switcher.current == "costs"
            menu.highlighted = 4
            await pilot.pause()
            assert switcher.current == "agent"

            app.query_one("#agent-workers", Select).value = 2
            app.query_one("#agent-animations", Select).value = "off"
            app.query_one("#agent-save", Button).press()
            await pilot.pause()
            assert "workers: 2" in str(app.query_one("#config-summary", Static).content)

            menu.highlighted = 3
            await pilot.pause()
            app.query_one("#data-feed", Select).value = "binance"
            app.query_one("#data-save", Button).press()
            await pilot.pause()
            assert "feed: binance" in str(app.query_one("#config-summary", Static).content)

    asyncio.run(scenario())
    text = (tmp_path / "upwell.toml").read_text(encoding="utf-8")
    assert "max_workers = 2" in text
    assert "animations = false" in text
    assert 'feed = "binance"' in text
    assert app.config.get("agent.max_workers") == 2
    assert app.config.get("ui.animations") is False
    assert app.config.get("data.feed") == "binance"


def test_saved_pane_lists_and_removes_overrides(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            menu = app.query_one("#config-menu", OptionList)
            menu.highlighted = 5
            await pilot.pause()
            table = app.query_one("#saved-table", DataTable)
            assert table.row_count == 0
            assert "No saved overrides" in str(app.query_one("#saved-message", Static).content)

            menu.highlighted = 4
            await pilot.pause()
            app.query_one("#agent-workers", Select).value = 2
            app.query_one("#agent-animations", Select).value = "off"
            app.query_one("#agent-save", Button).press()
            await pilot.pause()

            menu.highlighted = 5
            await pilot.pause()
            rows = [tuple(table.get_row_at(row)) for row in range(table.row_count)]
            assert ("agent.max_workers", "2") in rows
            assert ("ui.animations", "False") in rows

            table.move_cursor(row=0, column=0)
            app.query_one("#saved-remove", Button).press()
            await pilot.pause()
            assert table.row_count == 1
            assert app.config.get("agent.max_workers") == 4
            assert "Removed agent.max_workers" in str(
                app.query_one("#saved-status", Static).content
            )

    asyncio.run(scenario())
    text = (tmp_path / "upwell.toml").read_text(encoding="utf-8")
    assert "max_workers" not in text
    assert "animations = false" in text
    assert app.config.get("agent.max_workers") == 4
    assert app.config.get("ui.animations") is False


def test_sources_pane_lists_toolbox_sources(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            table = app.query_one("#sources-table", DataTable)
            assert table.row_count == 2
            first = table.get_row_at(0)
            assert first[0] == "demo"
            assert first[1] == "no"
            assert "equity,crypto" in str(first[3])
            second = table.get_row_at(1)
            assert second[0] == "binance"
            assert second[1] == "yes"

    asyncio.run(scenario())
