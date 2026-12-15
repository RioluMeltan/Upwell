"""Settings -> Access: keys, extras and services with live state and actions."""

from __future__ import annotations

import os
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Static

from upwell.requirements import (
    REQUIREMENTS,
    Requirement,
    Status,
    probe_requirement,
    remove_credential,
    set_credential,
    status_map,
)


def _glyph(item: Status) -> str:
    if item.ready or item.state == "keyless":
        return "✓"
    return "!"


def _tone_class(item: Status) -> str:
    if item.ready or item.state == "keyless":
        return "access-ok"
    if item.state == "unreachable":
        return "access-down"
    return "access-warn"


class AccessRow(Vertical):
    """One access requirement: keyed rows are editable, the rest read-only."""

    def __init__(self, requirement: Requirement, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.requirement = requirement
        self._status: Status | None = None

    @property
    def keyed(self) -> bool:
        return self.requirement.kind in {"key", "multi_key", "header"}

    def compose(self) -> ComposeResult:
        requirement = self.requirement
        yield Static("", id=f"access-line-{requirement.id}", classes="access-line")
        if requirement.kind in {"key", "multi_key"}:
            with Horizontal(classes="access-inputs"):
                for index, variable in enumerate(requirement.env):
                    yield Input(
                        password=True,
                        placeholder=variable,
                        id=f"access-input-{requirement.id}-{index}",
                    )
            with Horizontal(classes="access-actions"):
                yield Button("Save", id=f"access-save-{requirement.id}", variant="primary")
                yield Button("Test", id=f"access-test-{requirement.id}")
                yield Button("Remove", id=f"access-remove-{requirement.id}")
            yield Static("", id=f"access-status-{requirement.id}", classes="access-status")

    def sync_status(self, item: Status) -> None:
        self._status = item
        line = self.query_one(f"#access-line-{self.requirement.id}", Static)
        line.remove_class("access-ok", "access-warn", "access-down")
        line.add_class(_tone_class(item))
        mark = _glyph(item)
        if self.requirement.kind in {"key", "multi_key"}:
            text = f"{mark} {item.label}  ·  {item.kind}  ·  {item.state}"
        else:
            detail = item.detail
            if not item.ready and item.state not in {"keyless"} and item.setup_hint:
                detail = f"{detail} — {item.setup_hint}"
            text = f"{mark} {item.label}  ·  {item.kind}  ·  {detail}"
        line.update(text)
        if self.requirement.kind in {"key", "multi_key"}:
            status = self.query_one(f"#access-status-{self.requirement.id}", Static)
            status.update(item.detail)

    def _show_note(self, text: str, tone: str = "") -> None:
        status = self.query_one(f"#access-status-{self.requirement.id}", Static)
        status.display = True
        status.remove_class("access-ok", "access-warn", "access-down")
        if tone:
            status.add_class(tone)
        status.update(text)

    def _input_value(self, index: int) -> Input:
        return self.query_one(f"#access-input-{self.requirement.id}-{index}", Input)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        requirement = self.requirement
        if button_id == f"access-save-{requirement.id}":
            self._save()
        elif button_id == f"access-test-{requirement.id}":
            self._test()
        elif button_id == f"access-remove-{requirement.id}":
            self._remove()

    def _save(self) -> None:
        requirement = self.requirement
        values: dict[str, str] = {}
        for index, variable in enumerate(requirement.env):
            value = self._input_value(index).value.strip()
            if not value:
                self._show_note(f"{variable}: enter a value first", "access-warn")
                return
            values[variable] = value
        try:
            item = set_credential(
                requirement.id,
                values,
                root=getattr(self.app, "root", "."),
                config=getattr(self.app, "config", None),
            )
        except Exception as exc:
            self._show_note(f"could not store key: {exc}", "access-down")
            return
        for index in range(len(requirement.env)):
            self._input_value(index).value = ""
        self.app.on_config_changed(getattr(self.app, "config", None))  # type: ignore[attr-defined]
        self._show_note(f"Saved to keyring · {item.detail}", "access-ok")

    def _test(self) -> None:
        requirement = self.requirement
        try:
            ok, detail = probe_requirement(
                requirement.id,
                root=getattr(self.app, "root", "."),
                config=getattr(self.app, "config", None),
                environ=os.environ,
            )
        except Exception as exc:
            self._show_note(f"Test failed: {exc}", "access-down")
            return
        if ok:
            self._show_note(f"Test passed · {detail}", "access-ok")
        else:
            self._show_note(f"Test failed · {detail}", "access-down")

    def _remove(self) -> None:
        requirement = self.requirement
        try:
            remove_credential(
                requirement.id,
                root=getattr(self.app, "root", "."),
                config=getattr(self.app, "config", None),
            )
        except Exception as exc:
            self._show_note(f"could not remove key: {exc}", "access-down")
            return
        self.app.on_config_changed(getattr(self.app, "config", None))  # type: ignore[attr-defined]
        current = self._status
        detail = current.detail if current is not None else "removed"
        self._show_note(f"Removed keyring credential · {detail}", "access-ok")


class AccessForm(Vertical):
    """Every non-model access requirement, whether installed or not."""

    def compose(self) -> ComposeResult:
        yield Static("ACCESS · keys, extras and services", id="access-title")
        yield Static(
            "Environment variables win first, then the OS keyring.",
            id="access-message",
        )
        with VerticalScroll(id="access-list"):
            for requirement in REQUIREMENTS:
                yield AccessRow(
                    requirement,
                    id=f"access-row-{requirement.id}",
                    classes="access-row",
                )

    def sync_from_config(self) -> None:
        items = status_map(
            getattr(self.app, "root", "."),
            config=getattr(self.app, "config", None),
            environ=os.environ,
        )
        for requirement in REQUIREMENTS:
            row = self.query_one(f"#access-row-{requirement.id}", AccessRow)
            row.sync_status(items[requirement.id])
