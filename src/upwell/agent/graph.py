"""The LangGraph supervisor: a principal plans, workers fan out, a merge names its inputs.

LangGraph lives behind this one file. The graph's nodes emit RunEvents; the model
is any object with ``plan`` and ``work``, so tests run a scripted fake with no key.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Protocol, TypedDict

from upwell.agent.context import ContextPolicy
from upwell.agent.stream import EventStream
from upwell.domain.core.errors import OptionalDependencyError, UpwellError


class Model(Protocol):
    def plan(self, prompt: str, as_of: str) -> list[dict[str, Any]]: ...

    def work(self, task: dict[str, Any], as_of: str) -> dict[str, Any]: ...


class AgentState(TypedDict, total=False):
    prompt: str
    run_id: str
    as_of: str
    tasks: list[dict[str, Any]]
    results: Annotated[list[dict[str, Any]], operator.add]
    merged: list[dict[str, Any]]


def _langgraph() -> tuple[Any, Any, Any, Any]:
    try:
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Send
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without the extra
        raise OptionalDependencyError(
            "the LangGraph agent dependency is missing; "
            'install the agent extra with `uv tool install "upwell[agent]"`',
            extra="agent",
        ) from exc
    return START, END, StateGraph, Send


@dataclass
class Agent:
    model: Model
    toolbox: Any
    stream: EventStream
    max_workers: int = 4
    context: ContextPolicy = ContextPolicy()

    def run(self, prompt: str, *, as_of: str, run_id: str) -> dict[str, Any]:
        graph = build_graph(self)
        result = graph.invoke(
            {"prompt": prompt, "run_id": run_id, "as_of": as_of, "results": []},
            {"recursion_limit": 24},
        )
        return {
            "run_id": run_id,
            "plan": result.get("tasks", []),
            "results": result.get("merged", []),
        }

    # -- nodes -------------------------------------------------------------

    def _principal(self, state: AgentState) -> dict[str, Any]:
        self.stream.emit(
            "node.start",
            agent_id="principal",
            name="principal",
            payload={"prompt": state["prompt"]},
        )
        tasks = self.model.plan(state["prompt"], state["as_of"])
        for index, task in enumerate(tasks, start=1):
            task.setdefault("id", f"A{index}")
        self.stream.emit(
            "token",
            agent_id="principal",
            payload={"text": f"plan: {len(tasks)} task(s)", "tasks": tasks},
        )
        self.stream.emit(
            "node.end",
            agent_id="principal",
            name="principal",
            payload={"tasks": len(tasks)},
        )
        return {"tasks": tasks}

    def _fan_out(self, state: AgentState) -> Any:
        _, _, _, Send = _langgraph()
        tasks = state.get("tasks", [])
        if not tasks:
            return "merge"
        admitted = tasks[: self.max_workers]
        skipped = tasks[self.max_workers :]
        if skipped:
            self.stream.emit(
                "error",
                agent_id="principal",
                payload={"skipped": [task["id"] for task in skipped], "reason": "max_workers"},
            )
        return [
            Send(
                "worker",
                {
                    "task": task,
                    "as_of": state["as_of"],
                    "run_id": state["run_id"],
                },
            )
            for task in admitted
        ]

    def _worker(self, state: dict[str, Any]) -> dict[str, Any]:
        task = state["task"]
        agent_id = str(task["id"])
        self.stream.emit(
            "node.start",
            agent_id=agent_id,
            name="worker",
            payload={"goal": task.get("goal", "")},
        )
        if task.get("delegate") or task.get("tasks"):
            raise UpwellError(
                "delegation depth is already 1; let the worker finish without delegating again"
            )
        tool = task.get("tool")
        if tool:
            handler = getattr(self.toolbox, str(tool), None)
            if handler is None:
                raise UpwellError(f"unknown worker tool: {tool}")
            output = handler(**dict(task.get("args") or {}))
        else:
            output = self.model.work(task, state["as_of"])
        if isinstance(output, dict) and output.get("id"):
            self.stream.emit("artifact", agent_id=agent_id, payload={"id": output["id"]})
        self.stream.emit(
            "node.end",
            agent_id=agent_id,
            name="worker",
            payload={
                "goal": task.get("goal", ""),
                "output_keys": sorted(output) if isinstance(output, dict) else None,
            },
        )
        return {"results": [{"id": agent_id, "goal": task.get("goal", ""), "output": output}]}

    def _merge(self, state: AgentState) -> dict[str, Any]:
        results = state.get("results", [])
        self.stream.emit(
            "merge",
            agent_id="principal",
            payload={"used": [result["id"] for result in results]},
        )
        return {"merged": results}


def build_graph(agent: Agent) -> Any:
    START, END, StateGraph, _ = _langgraph()
    graph = StateGraph(AgentState)
    graph.add_node("principal", agent._principal)
    graph.add_node("worker", agent._worker)
    graph.add_node("merge", agent._merge)
    graph.add_edge(START, "principal")
    graph.add_conditional_edges("principal", agent._fan_out, ["worker", "merge"])
    graph.add_edge("worker", "merge")
    graph.add_edge("merge", END)
    return graph.compile()
