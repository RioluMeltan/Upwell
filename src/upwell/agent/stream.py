"""One RunEvent stream feeds the tiles, strips, ledger and headless output."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from upwell.domain.core.clock import Clock, FixedClock, SystemClock, to_iso

EventKind = Literal[
    "node.start",
    "node.end",
    "tool.call",
    "tool.result",
    "artifact",
    "token",
    "error",
    "merge",
    "awaiting_input",
]


@dataclass(frozen=True, slots=True)
class RunEvent:
    run_id: str
    seq: int
    ts: str
    kind: EventKind
    agent_id: str | None = None
    name: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seq": self.seq,
            "ts": self.ts,
            "kind": self.kind,
            "agent_id": self.agent_id,
            "name": self.name,
            "payload": self.payload,
            "elapsed_ms": self.elapsed_ms,
        }


class EventStream:
    """Appends every event to ``runs/<run>/events.jsonl`` and notifies listeners."""

    def __init__(
        self,
        run_id: str,
        *,
        root: str | Path = ".",
        clock: Clock | None = None,
    ) -> None:
        self.run_id = run_id
        self.root = Path(root)
        self.clock = clock or SystemClock()
        self._path = self.root / "runs" / run_id / "events.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._lock = Lock()
        self._listeners: list[Callable[[RunEvent], None]] = []

    def subscribe(self, listener: Callable[[RunEvent], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(listener)
        return lambda: self.unsubscribe(listener)

    def unsubscribe(self, listener: Callable[[RunEvent], None]) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def emit(
        self,
        kind: EventKind,
        *,
        agent_id: str | None = None,
        name: str | None = None,
        payload: dict[str, Any] | None = None,
        elapsed_ms: int | None = None,
    ) -> RunEvent:
        with self._lock:
            self._seq += 1
            event = RunEvent(
                run_id=self.run_id,
                seq=self._seq,
                ts=to_iso(self.clock.now()),
                kind=kind,
                agent_id=agent_id,
                name=name,
                payload=dict(payload or {}),
                elapsed_ms=elapsed_ms,
            )
            with self._path.open("ab") as handle:
                handle.write(json.dumps(event.to_dict(), sort_keys=True).encode("utf-8") + b"\n")
            listeners = list(self._listeners)
        for listener in listeners:
            listener(event)
        return event

    def events(self) -> list[RunEvent]:
        if not self._path.exists():
            return []
        collected = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            collected.append(
                RunEvent(
                    run_id=data["run_id"],
                    seq=data["seq"],
                    ts=data["ts"],
                    kind=data["kind"],
                    agent_id=data.get("agent_id"),
                    name=data.get("name"),
                    payload=data.get("payload") or {},
                    elapsed_ms=data.get("elapsed_ms"),
                )
            )
        return collected


def demo_stream(tmp_path: Path) -> EventStream:
    """A fixed stream for tests and TUI snapshots."""
    return EventStream(
        "run_demo",
        root=tmp_path,
        clock=FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC)),
    )
