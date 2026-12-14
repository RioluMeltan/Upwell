"""One-line strips: the run, the agents, the spend, the clock."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Static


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
        self.update(
            Text(
                f"{label} · {agents} agents · p {page}   "
                f"● tokens {tokens:,} · ${spend:.3f} · {elapsed}"
            )
        )
