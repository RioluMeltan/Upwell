"""The supervisor: principal plans, Send fans out, merge names its inputs."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from upwell.agent.graph import Agent
from upwell.agent.stream import EventStream
from upwell.domain.core.clock import FixedClock
from upwell.domain.core.errors import UpwellError

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
AS_OF = "2024-12-31T21:00:00Z"


class FakeToolbox:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def bars(self, **kwargs):
        self.calls.append(kwargs)
        return {"id": "art_bars", "rows": 10}


class FakeModel:
    def __init__(self, tasks: list[dict]) -> None:
        self.tasks = tasks
        self.worked: list[dict] = []

    def plan(self, prompt: str, as_of: str) -> list[dict]:
        return [dict(task) for task in self.tasks]

    def work(self, task: dict, as_of: str) -> dict:
        self.worked.append(task)
        return {"summary": task["goal"]}


def make_agent(tmp_path, tasks: list[dict], *, max_workers: int = 4):
    stream = EventStream("run_t", root=tmp_path, clock=FIXED)
    toolbox = FakeToolbox()
    model = FakeModel(tasks)
    return Agent(model, toolbox, stream, max_workers=max_workers), toolbox, model, stream


def test_principal_fans_out_and_merges(tmp_path) -> None:
    tasks = [
        {"id": "A1", "goal": "bars BTC", "tool": "bars", "args": {"symbols": ["BTC-USD"]}},
        {"id": "A2", "goal": "bars SPY", "tool": "bars", "args": {"symbols": ["SPY"]}},
    ]
    agent, toolbox, _, stream = make_agent(tmp_path, tasks)
    result = agent.run("compare BTC and SPY", as_of=AS_OF, run_id="run_t")

    assert [item["id"] for item in result["results"]] == ["A1", "A2"]
    assert len(toolbox.calls) == 2
    kinds = [(event.kind, event.agent_id) for event in stream.events()]
    assert ("node.start", "principal") in kinds
    assert ("node.start", "A1") in kinds
    assert ("node.start", "A2") in kinds
    merge = [event for event in stream.events() if event.kind == "merge"][0]
    assert merge.payload["used"] == ["A1", "A2"]


def test_max_workers_caps_the_fan_out_and_reports_skipped(tmp_path) -> None:
    tasks = [{"id": f"A{index}", "goal": f"task {index}"} for index in range(1, 5)]
    agent, _, _, stream = make_agent(tmp_path, tasks, max_workers=2)
    result = agent.run("four tasks", as_of=AS_OF, run_id="run_t")
    assert len(result["results"]) == 2
    skipped = [event for event in stream.events() if event.kind == "error"]
    assert skipped and skipped[0].payload["skipped"] == ["A3", "A4"]


def test_workers_cannot_delegate_again(tmp_path) -> None:
    tasks = [{"id": "A1", "goal": "go deeper", "tasks": [{"goal": "too deep"}]}]
    agent, _, _, _ = make_agent(tmp_path, tasks)
    with pytest.raises(UpwellError, match="depth"):
        agent.run("recursive", as_of=AS_OF, run_id="run_t")


def test_a_worker_without_a_tool_asks_the_model(tmp_path) -> None:
    tasks = [{"id": "A1", "goal": "think"}]
    agent, _, model, _ = make_agent(tmp_path, tasks)
    result = agent.run("think", as_of=AS_OF, run_id="run_t")
    assert model.worked == tasks
    assert result["results"][0]["output"] == {"summary": "think"}
