"""A tile is a status view, not a chat log: id, role, dot, last events, artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.text import Text
from textual.widgets import Static

from ..theme import ACCENT_DIM, DOWN, MUTED, TEXT, UP, WARN

_DOT = {"idle": "○", "running": "●", "done": "✓", "failed": "!"}
_STATUS_COLOR = {"idle": MUTED, "running": WARN, "done": UP, "failed": DOWN}


@dataclass
class TileState:
    agent_id: str = "—"
    role: str = "idle"
    status: str = "idle"
    lines: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)


class AgentTile(Static):
    def __init__(self, state: TileState | None = None, **kwargs) -> None:
        self.state = state or TileState()
        super().__init__(self._content(), **kwargs)

    def _content(self) -> Text:
        dot = _DOT.get(self.state.status, "○")
        color = _STATUS_COLOR.get(self.state.status, MUTED)
        header = (
            f"[bold {TEXT}]{self.state.agent_id}[/] [{MUTED}]·[/] "
            f"[{MUTED}]{self.state.role}[/]  [{color}]{dot}[/]"
        )
        body = (
            "\n".join(f"[{MUTED}]{line}[/]" for line in self.state.lines[-3:])
            if self.state.lines
            else f"[{MUTED}]waiting[/]"
        )
        artifacts = (
            "\n" + " · ".join(f"[{ACCENT_DIM}]{item}[/]" for item in self.state.artifacts[-2:])
            if self.state.artifacts
            else ""
        )
        return Text.from_markup(f"{header}\n{body}{artifacts}")

    def update_state(self, state: TileState) -> None:
        self.set_classes(state.status)
        self.state = state
        self.update(self._content())
