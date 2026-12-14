"""Panes for the Config workspace besides the model form."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Input, Select, Static

from upwell.agent.keys import KeyStore
from upwell.agent.providers import PRESETS, preset_choices


class CostsForm(Vertical):
    """Edit the four main cost-model knobs and persist them to upwell.toml."""

    def compose(self) -> ComposeResult:
        config = self.app.config
        yield Static("costs — commission, spread, slippage, impact", id="costs-title")
        with Horizontal():
            yield Static("commission_bps", classes="field-label")
            yield Input(str(config.get("costs.commission_bps")), id="costs-commission-bps")
            yield Static("spread_bps", classes="field-label")
            yield Input(str(config.get("costs.spread_bps")), id="costs-spread-bps")
        with Horizontal():
            yield Static("slippage", classes="field-label")
            yield Input(str(config.get("costs.slippage")), id="costs-slippage")
            yield Static("impact_coef", classes="field-label")
            yield Input(str(config.get("costs.impact_coef")), id="costs-impact-coef")
        with Horizontal():
            yield Button("Save costs", id="costs-save", variant="primary")
            yield Static("", id="costs-status")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "costs-save":
            return
        status = self.query_one("#costs-status", Static)
        try:
            commission = float(self.query_one("#costs-commission-bps", Input).value.strip())
            spread = float(self.query_one("#costs-spread-bps", Input).value.strip())
            impact = float(self.query_one("#costs-impact-coef", Input).value.strip())
        except ValueError as exc:
            status.update(f"invalid number: {exc}")
            return
        slippage = self.query_one("#costs-slippage", Input).value.strip()
        config = self.app.config
        config = (
            config.with_value("costs.commission_bps", commission)
            .with_value("costs.spread_bps", spread)
            .with_value("costs.slippage", slippage)
            .with_value("costs.impact_coef", impact)
        )
        path = config.save(self.app.root)
        self.app.config = config
        self.app.refresh_config()
        status.update(f"Saved {path.name}")


class KeysForm(Vertical):
    """Store a provider API key in the OS keyring and show where it resolves from."""

    def compose(self) -> ComposeResult:
        config = self.app.config
        configured = str(config.get("model.provider"))
        provider = configured if configured in PRESETS else "openai"
        yield Static("keys — store provider keys in the OS keyring", id="keys-title")
        with Horizontal():
            yield Select(
                preset_choices(),
                value=provider,
                allow_blank=False,
                id="keys-provider",
            )
            yield Input(
                password=True,
                placeholder="API key (stored in the OS keyring)",
                id="keys-key",
            )
            yield Button("Save key", id="keys-save", variant="primary")
        yield Static(self._status_text(provider), id="keys-status")

    def _env_for(self, provider: str) -> str | None:
        if provider == str(self.app.config.get("model.provider")):
            configured = str(self.app.config.get("model.api_key_env") or "")
            if configured:
                return configured
        preset = PRESETS.get(provider)
        return preset.api_key_env if preset is not None else None

    def _status_text(self, provider: str) -> str:
        try:
            source = KeyStore().source(provider, self._env_for(provider))
        except Exception as exc:  # keyring backends can fail on headless machines
            return f"{provider}: key source unavailable ({exc})"
        if source:
            return f"{provider}: key source {source}"
        return f"{provider}: no key in env or keyring"

    def _refresh_status(self, provider: str, prefix: str = "") -> None:
        text = self._status_text(provider)
        status = self.query_one("#keys-status", Static)
        status.update(f"{prefix} · {text}" if prefix else text)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "keys-provider" or event.value is None:
            return
        self._refresh_status(str(event.value))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "keys-save":
            return
        provider = str(self.query_one("#keys-provider", Select).value)
        key_input = self.query_one("#keys-key", Input)
        secret = key_input.value.strip()
        status = self.query_one("#keys-status", Static)
        if not secret:
            status.update(f"{provider}: enter a key first")
            return
        try:
            KeyStore().set(provider, secret)
        except Exception as exc:  # keyring is optional; report why it failed
            status.update(f"{provider}: key not stored: {exc}")
            return
        key_input.value = ""
        source = self._status_text(provider)
        status.update(f"{provider}: key stored · {source}")


class SourcesView(Vertical):
    """Read-only view of the data sources the toolbox knows about."""

    def compose(self) -> ComposeResult:
        yield Static("sources — data venues and capabilities", id="sources-title")
        yield DataTable(id="sources-table")

    def set_sources(self, sources: list[dict[str, Any]]) -> None:
        table = self.query_one("#sources-table", DataTable)
        table.clear(columns=True)
        table.add_columns("name", "live", "requires_key", "asset_classes", "notes")
        for source in sources:
            table.add_row(
                str(source.get("name", "")),
                "yes" if source.get("live") else "no",
                "yes" if source.get("requires_key") else "no",
                ",".join(str(item) for item in source.get("asset_classes") or []),
                str(source.get("notes", "")),
            )
