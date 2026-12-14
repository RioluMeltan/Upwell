"""A tile is a status view, not a chat log: id, role, dot, last events, artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.text import Text
from textual.widgets import Static

_DOT = {"idle": "○", "running": "●", "done": "✓", "failed": "!"}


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
        header = f"[bold]{self.state.agent_id}[/] [dim]{self.state.role}[/]  {dot}"
        body = "\n".join(self.state.lines[-3:]) if self.state.lines else "[dim]waiting[/]"
        artifacts = (
            f"\n[dim]{' · '.join(self.state.artifacts[-2:])}[/]" if self.state.artifacts else ""
        )
        return Text.from_markup(f"{header}\n{body}{artifacts}")

    def update_state(self, state: TileState) -> None:
        self.set_classes(state.status)
        self.state = state
        self.update(self._content())
