"""Costs, Keys and Sources panes in Config."""

from __future__ import annotations

import asyncio
import sys

from textual.widgets import Button, DataTable, Input, OptionList, Select, Static

from upwell.agent.keys import KeyStore
from upwell.requirements import REQUIREMENTS
from upwell.tui.app import UpwellApp
from upwell.tui.widgets import access_form as access_form_module


def _fake_keyring(monkeypatch) -> dict[tuple[str, str], str]:
    store: dict[tuple[str, str], str] = {}

    class FakeKeyring:
        @classmethod
        def get_password(cls, service: str, account: str) -> str | None:
            return store.get((service, account))

        @classmethod
        def set_password(cls, service: str, account: str, secret: str) -> None:
            store[(service, account)] = secret

        @classmethod
        def delete_password(cls, service: str, account: str) -> None:
            store.pop((service, account), None)

    monkeypatch.setitem(sys.modules, "keyring", FakeKeyring)
    return store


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
            menu.highlighted = 5
            await pilot.pause()
            assert switcher.current == "agent"

            app.query_one("#agent-workers", Select).value = 2
            app.query_one("#agent-animations", Select).value = "off"
            app.query_one("#agent-save", Button).press()
            await pilot.pause()
            assert "workers: 2" in str(app.query_one("#config-summary", Static).content)

            menu.highlighted = 4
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


def test_saved_overrides_live_in_their_own_tabs_and_remove(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            menu = app.query_one("#config-menu", OptionList)

            menu.highlighted = 1
            await pilot.pause()
            app.query_one("#costs-commission-bps", Input).value = "1.5"
            app.query_one("#costs-save", Button).press()
            await pilot.pause()
            costs_table = app.query_one("#costs-saved-table", DataTable)
            cost_rows = [tuple(costs_table.get_row_at(row)) for row in range(costs_table.row_count)]
            assert ("costs.commission_bps", "1.5", "upwell.toml") in cost_rows

            menu.highlighted = 5
            await pilot.pause()
            agent_table = app.query_one("#agent-saved-table", DataTable)
            assert agent_table.row_count == 0
            app.query_one("#agent-workers", Select).value = 2
            app.query_one("#agent-animations", Select).value = "off"
            app.query_one("#agent-save", Button).press()
            await pilot.pause()
            agent_rows = [
                tuple(agent_table.get_row_at(row)) for row in range(agent_table.row_count)
            ]
            assert ("agent.max_workers", "2", "upwell.toml") in agent_rows
            assert ("ui.animations", "False", "upwell.toml") in agent_rows
            assert all(row[0].startswith(("agent.", "ui.")) for row in agent_rows)

            # Removing from the Agent tab only affects its own saved values.
            agent_table.move_cursor(row=0, column=0)
            app.query_one("#agent-saved-remove", Button).press()
            await pilot.pause()
            assert agent_table.row_count == 1
            assert app.config.get("agent.max_workers") == 4
            assert app.query_one("#agent-workers", Select).value == 4
            assert app.config.get("costs.commission_bps") == 1.5
            assert "Removed agent.max_workers" in str(
                app.query_one("#agent-saved-status", Static).content
            )
            assert costs_table.row_count == 4

    asyncio.run(scenario())
    text = (tmp_path / "upwell.toml").read_text(encoding="utf-8")
    assert "max_workers" not in text
    assert "animations = false" in text
    assert "commission_bps = 1.5" in text
    assert app.config.get("agent.max_workers") == 4
    assert app.config.get("ui.animations") is False
    assert app.config.get("costs.commission_bps") == 1.5


def test_access_tab_lists_requirements_and_saves_removes_keys(tmp_path, monkeypatch) -> None:
    store = _fake_keyring(monkeypatch)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("7")
            menu = app.query_one("#config-menu", OptionList)
            menu.highlighted = 3
            await pilot.pause()
            form = app.query_one("#access-form")
            assert len(form.query(".access-row")) == len(REQUIREMENTS)
            assert "no setup needed" in str(
                app.query_one("#access-line-market-data", Static).content
            )
            assert "needs FRED_API_KEY" in str(app.query_one("#access-status-fred", Static).content)
            alpaca_inputs = list(app.query("#access-row-alpaca Input"))
            assert len(alpaca_inputs) == 2
            assert all(field.password is True for field in alpaca_inputs)

            app.query_one("#access-input-fred-0", Input).value = "fake-key"
            app.query_one("#access-save-fred", Button).press()
            await pilot.pause()
            assert store[("upwell", "fred")] == "fake-key"
            assert "✓" in str(app.query_one("#access-line-fred", Static).content)

            monkeypatch.setattr(
                access_form_module,
                "probe_requirement",
                lambda *args, **kwargs: (False, "401 from provider"),
            )
            app.query_one("#access-test-fred", Button).press()
            await pilot.pause()
            status_text = str(app.query_one("#access-status-fred", Static).content)
            assert "Test failed" in status_text
            assert "401 from provider" in status_text

            app.query_one("#access-remove-fred", Button).press()
            await pilot.pause()
            assert ("upwell", "fred") not in store
            assert "needs FRED_API_KEY" in str(app.query_one("#access-status-fred", Static).content)

    asyncio.run(scenario())


def test_access_tab_renders_without_keyring_backend(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "upwell.requirements.require",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no backend")),
    )
    monkeypatch.setenv("FRED_API_KEY", "env-key")
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("7")
            menu = app.query_one("#config-menu", OptionList)
            menu.highlighted = 3
            await pilot.pause()
            keyring_line = app.query_one("#access-line-keyring", Static)
            assert "keys come from env vars" in str(keyring_line.content)
            assert "✓" in str(app.query_one("#access-line-fred", Static).content)
            assert "env:FRED_API_KEY" in str(app.query_one("#access-status-fred", Static).content)

    asyncio.run(scenario())


def test_access_tab_has_no_horizontal_clipping_at_small_sizes(tmp_path, monkeypatch) -> None:
    _fake_keyring(monkeypatch)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("7")
            menu = app.query_one("#config-menu", OptionList)
            menu.highlighted = 3
            await pilot.pause()
            form = app.query_one("#access-form")
            right = form.region.x + form.region.width
            for row in form.query(".access-row"):
                assert row.region.x + row.region.width <= right
                for child in row.children:
                    assert child.region.x + child.region.width <= right
            for button in form.query(".access-actions Button"):
                assert button.region.height == 3

    asyncio.run(scenario())


def test_model_tab_shows_and_removes_saved_provider_keys(tmp_path, monkeypatch) -> None:
    stored: dict[str, str] = {}

    def fake_set(self, provider: str, secret: str) -> None:
        stored[provider] = secret

    def fake_source(self, provider: str, env_var: str | None) -> str | None:
        if provider in stored:
            return "keyring"
        return None

    def fake_delete(self, provider: str) -> None:
        stored.pop(provider, None)

    monkeypatch.setattr(KeyStore, "set", fake_set)
    monkeypatch.setattr(KeyStore, "source", fake_source)
    monkeypatch.setattr(KeyStore, "delete", fake_delete)
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("7")
            provider = app.query_one("#model-provider", Select)
            provider.value = "openai"
            await pilot.pause()
            app.query_one("#model-name", Input).value = "gpt-4.0"
            app.query_one("#model-key", Input).value = "sk-openai"
            app.query_one("#model-save", Button).press()
            await pilot.pause()

            provider.value = "deepseek"
            await pilot.pause()
            app.query_one("#model-name", Input).value = "deepseek-v4.1"
            app.query_one("#model-key", Input).value = "sk-deepseek"
            app.query_one("#model-save", Button).press()
            await pilot.pause()

            table = app.query_one("#model-saved-table", DataTable)
            rows = [tuple(table.get_row_at(row)) for row in range(table.row_count)]
            assert any(row[0] == "key · openai" and row[2] == "keyring" for row in rows)
            assert (
                "key · deepseek",
                "deepseek-v4.1",
                "keyring",
            ) in rows
            assert ("model.provider", "deepseek", "upwell.toml") in rows
            assert set(stored) == {"openai", "deepseek"}

            row_index = next(index for index, row in enumerate(rows) if row[0] == "key · openai")
            table.move_cursor(row=row_index, column=0)
            app.query_one("#model-saved-remove", Button).press()
            await pilot.pause()
            assert set(stored) == {"deepseek"}
            assert "Removed keyring key for openai" in str(
                app.query_one("#model-saved-status", Static).content
            )
            remaining = [tuple(table.get_row_at(row)) for row in range(table.row_count)]
            assert all(row[0] != "key · openai" for row in remaining)
            assert any(row[0] == "key · deepseek" for row in remaining)

    asyncio.run(scenario())


def test_sources_pane_lists_toolbox_sources(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("7")
            table = app.query_one("#sources-table", DataTable)
            assert table.row_count == 4
            first = table.get_row_at(0)
            assert first[0] == "demo"
            assert first[1] == "no"
            assert "equity,crypto" in str(first[3])
            second = table.get_row_at(1)
            assert second[0] == "binance"
            assert second[1] == "yes"
            rows = {table.get_row_at(index)[0]: table.get_row_at(index) for index in range(4)}
            assert rows["fred"][2] == "yes"
            assert rows["edgar"][2] == "no"
            assert "SEC_USER_AGENT" in str(rows["edgar"][4])

    asyncio.run(scenario())
