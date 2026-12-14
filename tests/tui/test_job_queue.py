"""Prompts submitted while an agent is running are queued, not refused."""

from __future__ import annotations

import asyncio
import threading
import time

from textual.widgets import Input, RichLog

from upwell.tui.app import UpwellApp
from upwell.tui.widgets import AgentTile


class _GatedModel:
    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self.started = started
        self.release = release

    def plan(self, prompt: str, as_of: str) -> list[dict]:
        self.started.set()
        self.release.wait(timeout=5)
        return [
            {
                "id": "A1",
                "goal": "fetch bars",
                "tool": "bars",
                "args": {
                    "symbols": ["SPY"],
                    "start": "2024-01-01",
                    "end": "2024-01-31",
                    "as_of": "2024-01-31T21:00:00Z",
                },
            }
        ]

    def work(self, task: dict, as_of: str) -> dict:
        return {"summary": str(task.get("goal"))}


async def _wait_until(pilot, predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met before timeout")
        await pilot.pause()
        await asyncio.sleep(0.01)


def test_two_prompts_queue_and_both_runs_complete(tmp_path) -> None:
    started = threading.Event()
    release = threading.Event()
    app = UpwellApp(tmp_path, model_factory=lambda config: _GatedModel(started, release))

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("2")
            prompt = app.query_one("#prompt", Input)
            prompt.focus()
            prompt.value = "first prompt"
            await pilot.press("enter")
            await _wait_until(pilot, started.is_set)
            assert app._agent_running is True

            prompt.focus()
            prompt.value = "second prompt"
            await pilot.press("enter")
            await pilot.pause()
            assert app._pending_prompts == ["second prompt"]

            release.set()
            await _wait_until(
                pilot,
                lambda: (
                    len([run for run in app.ledger.list() if run.status == "ok"]) >= 2
                    and not app._agent_running
                    and not app._pending_prompts
                ),
            )
            await app.workers.wait_for_complete()
            await pilot.pause()

            ok_runs = [run for run in app.ledger.list() if run.status == "ok"]
            assert len(ok_runs) == 2
            assert app._pending_prompts == []
            assert app._agent_running is False
            log = app.query_one("#transcript", RichLog)
            text = "\n".join(line.text for line in log.lines)
            assert "first prompt" in text
            assert "second prompt" in text
            assert text.count("✓ run") >= 2
            tile = app.query_one("#tile-0", AgentTile)
            assert tile.state.status == "done"

    asyncio.run(scenario())
