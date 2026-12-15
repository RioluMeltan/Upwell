"""One-line strips: the run, the agents, the spend, the clock."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Static

from ..theme import ACCENT, FAINT, MUTED, TEXT, UP


class StatusStrip(Static):
    def set_state(
        self,
        *,
        run_id: str | None = None,
        agents: int = 0,
        tokens: int = 0,
        spend: float = 0.0,
        elapsed: str = "00:00:00",
        page: str = "1/1",
    ) -> None:
        label = run_id or "no run"
        text = Text(no_wrap=True, overflow="crop")
        text.append(label, style=ACCENT if run_id else MUTED)
        text.append("  ", style=MUTED)
        text.append(f"{agents} agents", style=MUTED)
        text.append(f" · p {page}", style=MUTED)
        text.append("   │   ", style=FAINT)
        text.append("● ", style=UP if agents else MUTED)
        text.append("tokens ", style=MUTED)
        text.append(f"{tokens:>9,}", style=TEXT)
        text.append("  │  ", style=FAINT)
        text.append("spend ", style=MUTED)
        text.append(f"${spend:>8.3f}", style=TEXT)
        text.append("  │  ", style=FAINT)
        text.append("elapsed ", style=MUTED)
        text.append(elapsed, style=TEXT)
        self.update(text)
