"""Settings panes for the Config workspace besides the model form."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Input, Select, Static

from upwell.agent.keys import KeyStore
from upwell.agent.providers import PRESETS, preset_choices

_SLIPPAGE = ("none", "fixed_bps", "linear", "sqrt_impact")


class CostsForm(Vertical):
    """Constrained cost-model settings, persisted to upwell.toml."""

    def compose(self) -> ComposeResult:
        config = self.app.config
        yield Static("COSTS · commission, spread, slippage, impact", id="costs-title")
        with Horizontal(classes="field-row"):
            with Vertical(classes="field-cell"):
                yield Static("COMMISSION · BPS", classes="field-label")
                yield Input(str(config.get("costs.commission_bps")), id="costs-commission-bps")
            with Vertical(classes="field-cell"):
                yield Static("SPREAD · BPS", classes="field-label")
                yield Input(str(config.get("costs.spread_bps")), id="costs-spread-bps")
        with Horizontal(classes="field-row"):
            with Vertical(classes="field-cell"):
                yield Static("SLIPPAGE", classes="field-label")
                yield Select(
                    [(name, name) for name in _SLIPPAGE],
                    value=str(config.get("costs.slippage")),
                    allow_blank=False,
                    id="costs-slippage",
                )
            with Vertical(classes="field-cell"):
                yield Static("IMPACT COEF", classes="field-label")
                yield Input(str(config.get("costs.impact_coef")), id="costs-impact-coef")
        with Horizontal(classes="action-row"):
            yield Button("Save costs", id="costs-save", variant="primary")
            yield Static("", id="costs-status")

    def sync_from_config(self) -> None:
        config = self.app.config
        values = {
            "costs-commission-bps": str(config.get("costs.commission_bps")),
            "costs-spread-bps": str(config.get("costs.spread_bps")),
            "costs-impact-coef": str(config.get("costs.impact_coef")),
        }
        for widget_id, value in values.items():
            widget = self.query_one(f"#{widget_id}", Input)
            if widget.value != value:
                widget.value = value
        select = self.query_one("#costs-slippage", Select)
        if select.value != config.get("costs.slippage"):
            select.value = str(config.get("costs.slippage"))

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
        if min(commission, spread, impact) < 0:
            status.update("invalid number: costs cannot be negative")
            return
        slippage = str(self.query_one("#costs-slippage", Select).value)
        if slippage not in _SLIPPAGE:
            status.update("invalid slippage model")
            return
        config = (
            self.app.config.with_value("costs.commission_bps", commission)
            .with_value("costs.spread_bps", spread)
            .with_value("costs.slippage", slippage)
            .with_value("costs.impact_coef", impact)
        )
        path = config.save(self.app.root)
        self.app.on_config_changed(config)
        status.update(f"Saved {path.name} · active now")


class KeysForm(Vertical):
    """Store a provider API key in the OS keyring and show where it resolves from."""

    def compose(self) -> ComposeResult:
        config = self.app.config
        configured = str(config.get("model.provider"))
        provider = configured if configured in PRESETS else "openai"
        yield Static("KEYS · provider credentials in the OS keyring", id="keys-title")
        with Horizontal(classes="field-row"):
            with Vertical(classes="field-cell"):
                yield Static("PROVIDER", classes="field-label")
                yield Select(
                    preset_choices(),
                    value=provider,
                    allow_blank=False,
                    id="keys-provider",
                )
            with Vertical(classes="field-cell"):
                yield Static("API KEY", classes="field-label")
                yield Input(
                    password=True,
                    placeholder="stored in the OS keyring",
                    id="keys-key",
                )
        with Horizontal(classes="action-row"):
            yield Button("Save key", id="keys-save", variant="primary")
            yield Static(self._status_text(provider), id="keys-status")

    def sync_from_config(self) -> None:
        configured = str(self.app.config.get("model.provider"))
        provider = configured if configured in PRESETS else "openai"
        select = self.query_one("#keys-provider", Select)
        if select.value != provider:
            select.value = provider
        self._refresh_status(provider)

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


class DataForm(Vertical):
    """Constrained data settings: active feed."""

    def compose(self) -> ComposeResult:
        config = self.app.config
        yield Static("DATA · active feed and retrieval corpus", id="data-title")
        with Horizontal(classes="field-row"), Vertical(classes="field-cell"):
            yield Static("FEED", classes="field-label")
            yield Select(
                [
                    ("demo · offline fixture", "demo"),
                    ("binance · live crypto", "binance"),
                    ("auto", "auto"),
                ],
                value=str(config.get("data.feed")),
                allow_blank=False,
                id="data-feed",
            )
        with Horizontal(classes="action-row"):
            yield Button("Save data", id="data-save", variant="primary")
            yield Static(self._corpus_line(), id="data-status")

    def _corpus_line(self) -> str:
        from pathlib import Path

        rag_root = Path(str(self.app.config.get("rag.root")))
        if not rag_root.is_absolute():
            rag_root = Path(self.app.root) / rag_root
        chunks = rag_root / "corpus" / "chunks.jsonl"
        if not chunks.exists():
            return "corpus: not installed · run `upwell install corpus --essential`"
        count = sum(1 for line in chunks.read_text(encoding="utf-8").splitlines() if line.strip())
        return f"corpus: {count:,} chunks at {rag_root}"

    def sync_from_config(self) -> None:
        select = self.query_one("#data-feed", Select)
        feed = str(self.app.config.get("data.feed"))
        if select.value != feed:
            select.value = feed
        self.query_one("#data-status", Static).update(self._corpus_line())

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "data-save":
            return
        feed = str(self.query_one("#data-feed", Select).value)
        config = self.app.config.with_value("data.feed", feed)
        path = config.save(self.app.root)
        self.app.on_config_changed(config)
        self.query_one("#data-status", Static).update(
            f"Saved {path.name} · feed {feed} · {self._corpus_line()}"
        )


class AgentForm(Vertical):
    """Constrained agent and appearance settings."""

    def compose(self) -> ComposeResult:
        config = self.app.config
        workers = int(config.get("agent.max_workers"))
        animations = bool(config.get("ui.animations"))
        yield Static("AGENT · worker slots and plate animation", id="agent-title")
        with Horizontal(classes="field-row"):
            with Vertical(classes="field-cell"):
                yield Static("MAX WORKERS", classes="field-label")
                yield Select(
                    [(str(value), value) for value in (1, 2, 3, 4)],
                    value=workers if workers in (1, 2, 3, 4) else 4,
                    allow_blank=False,
                    id="agent-workers",
                )
            with Vertical(classes="field-cell"):
                yield Static("PLATE ANIMATION", classes="field-label")
                yield Select(
                    [("on", "on"), ("off", "off")],
                    value="on" if animations else "off",
                    allow_blank=False,
                    id="agent-animations",
                )
        with Horizontal(classes="action-row"):
            yield Button("Save agent", id="agent-save", variant="primary")
            yield Static("", id="agent-status")

    def sync_from_config(self) -> None:
        config = self.app.config
        workers = int(config.get("agent.max_workers"))
        select = self.query_one("#agent-workers", Select)
        if select.value != workers:
            select.value = workers
        state = "on" if bool(config.get("ui.animations")) else "off"
        animations = self.query_one("#agent-animations", Select)
        if animations.value != state:
            animations.value = state

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "agent-save":
            return
        workers = int(self.query_one("#agent-workers", Select).value)
        animations = str(self.query_one("#agent-animations", Select).value) == "on"
        config = self.app.config.with_value("agent.max_workers", workers).with_value(
            "ui.animations", animations
        )
        path = config.save(self.app.root)
        self.app.on_config_changed(config)
        self.query_one("#agent-status", Static).update(
            f"Saved {path.name} · workers {workers} · animations {'on' if animations else 'off'}"
        )


class SavedView(Vertical):
    """Every key saved in upwell.toml, removable one by one."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._keys: list[str] = []

    def compose(self) -> ComposeResult:
        yield Static("SAVED · overrides in upwell.toml", id="saved-title")
        yield Static("", id="saved-message")
        yield DataTable(id="saved-table")
        with Horizontal(classes="action-row"):
            yield Button("Remove selected", id="saved-remove", variant="primary")
            yield Static("", id="saved-status")

    def sync_from_config(self) -> None:
        from upwell.config import saved_overrides

        rows = saved_overrides(self.app.root)
        self._keys = sorted(rows)
        table = self.query_one("#saved-table", DataTable)
        table.clear(columns=True)
        table.add_columns("key", "value")
        for key in self._keys:
            table.add_row(key, str(rows[key]))
        message = self.query_one("#saved-message", Static)
        if not self._keys:
            message.update(
                "No saved overrides — everything is using defaults or environment values."
            )
        else:
            message.update(
                f"{len(self._keys)} saved key(s); select a row and press Remove selected."
            )
            table.move_cursor(row=0, column=0)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "saved-remove":
            return
        status = self.query_one("#saved-status", Static)
        if not self._keys:
            status.update("nothing to remove")
            return
        table = self.query_one("#saved-table", DataTable)
        row = getattr(table, "cursor_row", 0)
        if not isinstance(row, int) or row < 0 or row >= len(self._keys):
            row = 0
        key = self._keys[row]
        from upwell.config import remove_saved_override

        config = remove_saved_override(key, self.app.root)
        self.app.on_config_changed(config)
        self.query_one("#saved-status", Static).update(
            f"Removed {key} -> now {config.explain(key)['source']}"
        )


class SourcesView(Vertical):
    """Read-only view of the data sources the toolbox knows about."""

    def compose(self) -> ComposeResult:
        yield Static("SOURCES · data venues and capabilities", id="sources-title")
        yield DataTable(id="sources-table")

    def sync_from_config(self) -> None:
        return None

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
