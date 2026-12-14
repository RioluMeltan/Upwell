"""One event stream, one truth: sequence numbers, JSONL, and subscribers."""

from __future__ import annotations

from datetime import UTC, datetime

from upwell.agent.stream import EventStream
from upwell.domain.core.clock import FixedClock

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


def test_events_are_sequenced_and_appended(tmp_path) -> None:
    stream = EventStream("run_t", root=tmp_path, clock=FIXED)
    first = stream.emit("node.start", agent_id="principal", name="principal")
    second = stream.emit("token", payload={"text": "hi"})
    assert first.seq == 1
    assert second.seq == 2
    path = tmp_path / "runs" / "run_t" / "events.jsonl"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    restored = stream.events()
    assert [event.kind for event in restored] == ["node.start", "token"]
    assert restored[1].payload == {"text": "hi"}


def test_subscribers_see_every_event_and_can_unsubscribe(tmp_path) -> None:
    stream = EventStream("run_t", root=tmp_path, clock=FIXED)
    seen = []
    stop = stream.subscribe(seen.append)
    stream.emit("node.start")
    stop()
    stream.emit("node.end")
    assert [event.kind for event in seen] == ["node.start"]
