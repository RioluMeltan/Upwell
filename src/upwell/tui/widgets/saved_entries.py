"""Per-pane list of saved config overrides and credentials with removal."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Static

from upwell.agent.keys import KeyStore
from upwell.agent.providers import PRESETS
from upwell.config import remove_saved_override, saved_overrides

_TAB_PREFIXES: dict[str, tuple[str, ...]] = {
    "model": ("model.",),
    "costs": ("costs.",),
    "data": ("data.", "rag.", "runs.", "demo.", "sources."),
    "agent": ("agent.", "ui.", "tools."),
}


class SavedEntries(Vertical):
    """Show the saved values relevant to one settings pane, removable per row."""

    def __init__(
        self,
        name: str,
        *,
        include_keyring: bool = False,
        include_unassigned: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._name = name
        self._include_keyring = include_keyring
        self._include_unassigned = include_unassigned
        self._rows: list[tuple[str, str]] = []

    def compose(self) -> ComposeResult:
        yield Static("SAVED", id=f"{self._name}-saved-title", classes="saved-title")
        yield Static("", id=f"{self._name}-saved-message", classes="saved-message")
        yield DataTable(id=f"{self._name}-saved-table", classes="saved-table")
        with Horizontal(classes="action-row"):
            yield Button("Remove selected", id=f"{self._name}-saved-remove")
            yield Static("", id=f"{self._name}-saved-status", classes="saved-status")

    def sync_from_config(self) -> None:
        rows = saved_overrides(self.app.root)
        prefixes = _TAB_PREFIXES.get(self._name, ())
        other_prefixes = tuple(
            prefix
            for tab, tab_prefixes in _TAB_PREFIXES.items()
            if tab != self._name
            for prefix in tab_prefixes
        )
        entries: list[tuple[str, str, str, str]] = []
        for key in sorted(rows):
            relevant = key.startswith(prefixes) or (
                self._include_unassigned and not key.startswith(other_prefixes)
            )
            if relevant:
                entries.append(("config", key, str(rows[key]), "upwell.toml"))
        if self._include_keyring:
            entries.extend(self._keyring_entries())

        self._rows = []
        table = self.query_one(f"#{self._name}-saved-table", DataTable)
        table.clear(columns=True)
        table.add_columns("saved", "value", "source")
        for kind, saved_key, value, source in entries:
            self._rows.append((kind, saved_key))
            table.add_row(saved_key, value, source)
        message = self.query_one(f"#{self._name}-saved-message", Static)
        if not entries:
            message.update("No saved values in this section — using defaults or environment.")
            return
        message.update(f"{len(entries)} saved item(s); select a row and press Remove selected.")
        table.move_cursor(row=0, column=0)

    def _keyring_entries(self) -> list[tuple[str, str, str, str]]:
        config = self.app.config
        active_provider = str(config.get("model.provider"))
        providers = list(PRESETS)
        if active_provider and active_provider not in providers:
            providers.append(active_provider)
        store = KeyStore()
        entries: list[tuple[str, str, str, str]] = []
        for provider in providers:
            try:
                if store.source(provider, None) != "keyring":
                    continue
            except Exception:  # keyring backends can fail on headless machines
                continue
            preset = PRESETS.get(provider)
            if provider == active_provider:
                model = str(config.get("model.name") or (preset.default_model if preset else ""))
            else:
                model = preset.default_model if preset else ""
            entries.append(("keyring", f"key · {provider}", model or "stored", "keyring"))
        return entries

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != f"{self._name}-saved-remove":
            return
        status = self.query_one(f"#{self._name}-saved-status", Static)
        if not self._rows:
            status.update("nothing to remove")
            return
        table = self.query_one(f"#{self._name}-saved-table", DataTable)
        row = getattr(table, "cursor_row", 0)
        if not isinstance(row, int) or row < 0 or row >= len(self._rows):
            row = 0
        kind, saved_key = self._rows[row]
        if kind == "keyring":
            provider = saved_key.removeprefix("key · ")
            try:
                KeyStore().delete(provider)
            except Exception as exc:  # keyring backends can fail on headless machines
                status.update(f"could not remove keyring key for {provider}: {exc}")
                return
            self.app.on_config_changed(self.app.config)
            status.update(f"Removed keyring key for {provider}")
            return
        config = remove_saved_override(saved_key, self.app.root)
        self.app.on_config_changed(config)
        status.update(f"Removed {saved_key} -> now {config.explain(saved_key)['source']}")
