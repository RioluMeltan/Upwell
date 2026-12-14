"""Modal screens: command palette, command line, inspector and sweep actions."""

from __future__ import annotations

import json
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option


class CommandPalette(ModalScreen[None]):
    """Ctrl-K: filter and run a command."""

    BINDINGS = [
        Binding("escape", "close", "close"),
        Binding("q", "close", "close", show=False),
    ]

    def __init__(self, commands: list[tuple[str, str]]) -> None:
        super().__init__()
        self._commands = list(commands)
        self._visible = list(commands)

    def compose(self) -> ComposeResult:
        with Vertical(id="palette-box"):
            yield Static(
                "command palette — type to filter · Enter run · Esc close",
                id="palette-title",
            )
            yield Input(placeholder="> command", id="palette-input")
            yield OptionList(id="palette-options")

    def on_mount(self) -> None:
        self._filter("")
        self.query_one("#palette-input", Input).focus()

    def _filter(self, query: str) -> None:
        needle = query.strip().lower()
        self._visible = [
            command
            for command in self._commands
            if needle in command[1].lower() or needle in command[0].lower()
        ]
        options = self.query_one("#palette-options", OptionList)
        options.clear_options()
        options.add_options([Option(label, id=command_id) for command_id, label in self._visible])
        if self._visible:
            options.highlighted = 0

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "palette-input":
            self._filter(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "palette-input" or not self._visible:
            return
        options = self.query_one("#palette-options", OptionList)
        index = options.highlighted
        if index is None or index < 0 or index >= len(self._visible):
            index = 0
        self._execute(self._visible[index][0])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        command_id = event.option.id
        if command_id is not None:
            self._execute(str(command_id))

    def _execute(self, command_id: str) -> None:
        app: Any = self.app
        self.dismiss(None)
        app.run_palette_command(command_id)

    def action_close(self) -> None:
        self.dismiss(None)


class CommandLineScreen(ModalScreen[None]):
    """Colon: one-line command entry."""

    BINDINGS = [
        Binding("escape", "close", "close"),
        Binding("q", "close", "close", show=False),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="cmdline-box"):
            yield Static(
                "command line — 1-9/0 workspace · config set key value · Esc close",
                id="cmdline-title",
            )
            yield Input(placeholder=": command", id="command-input")

    def on_mount(self) -> None:
        self.query_one("#command-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "command-input":
            return
        text = event.value
        app: Any = self.app
        self.dismiss(None)
        app.run_command_line(text)

    def action_close(self) -> None:
        self.dismiss(None)


class InspectorScreen(ModalScreen[None]):
    """Scrollable report for the latest backtest result."""

    BINDINGS = [
        Binding("escape", "close", "close"),
        Binding("q", "close", "close", show=False),
    ]

    def __init__(self, details: dict[str, Any] | None) -> None:
        super().__init__()
        self.details = details
        self.report_text = _build_report(details)

    def compose(self) -> ComposeResult:
        with Vertical(id="inspector-box"):
            yield Static("backtest inspector", id="inspector-title")
            with VerticalScroll(id="inspector-scroll"):
                yield Static(Text(self.report_text), id="inspector-body")
            yield Static("Esc close", id="inspector-hint")

    def action_close(self) -> None:
        self.dismiss(None)


class SweepActionScreen(ModalScreen[None]):
    """Actions for one sweep trial row."""

    BINDINGS = [
        Binding("escape", "close", "close"),
        Binding("s", "use_params", "use params"),
        Binding("q", "close", "close", show=False),
    ]

    def __init__(self, row: dict[str, Any] | None) -> None:
        super().__init__()
        self.row = row
        self.body_text = _build_sweep_text(row)

    def compose(self) -> ComposeResult:
        with Vertical(id="sweep-modal"):
            yield Static("sweep trial", id="sweep-title")
            with VerticalScroll(id="sweep-scroll"):
                yield Static(Text(self.body_text), id="sweep-body")
            if self.row is not None:
                yield Static("s Use params · Esc close", id="sweep-hint")
            with Horizontal(id="sweep-actions"):
                if self.row is not None:
                    yield Button("Use params", id="sweep-use", variant="primary")
                yield Button("Close", id="sweep-close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "sweep-use":
            self.action_use_params()
        elif event.button.id == "sweep-close":
            self.action_close()

    def action_use_params(self) -> None:
        row = self.row
        app: Any = self.app
        self.dismiss(None)
        if row is not None:
            app.use_sweep_params(row)

    def action_close(self) -> None:
        self.dismiss(None)


def _build_report(details: dict[str, Any] | None) -> str:
    if details is None:
        return "no backtest result yet — run `upwell demo`"
    metrics = details.get("metrics")
    provenance = details.get("provenance")
    return "\n".join(
        [
            f"run id: {details.get('run_id')}",
            f"result artifact: {details.get('artifact_id')}",
            f"path: {details.get('path', '')}",
            f"sha256: {details.get('sha256')}",
            "",
            "metrics:",
            json.dumps(metrics, indent=2, sort_keys=True, default=str),
            "",
            "provenance:",
            json.dumps(provenance, indent=2, sort_keys=True, default=str),
        ]
    )


def _parse_params(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _build_sweep_text(row: dict[str, Any] | None) -> str:
    if row is None:
        return "no sweep trials yet — run `upwell sweep`"
    metrics = {
        key: row.get(key)
        for key in (
            "sharpe",
            "dsr",
            "max_dd",
            "cost_drag_ann",
            "total_return",
            "cagr",
            "psr",
            "n_trades",
            "n_trials",
        )
        if key in row
    }
    params = _parse_params(row.get("params"))
    return "\n".join(
        [
            f"trial: {row.get('trial')}",
            "",
            "params:",
            json.dumps(params, indent=2, sort_keys=True, default=str),
            "",
            "metrics:",
            json.dumps(metrics, indent=2, sort_keys=True, default=str),
        ]
    )
