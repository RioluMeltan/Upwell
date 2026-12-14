"""The chat model: plan as JSON, work as prose, SDK imported lazily."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from upwell.agent.llm import ChatModel, ModelSettings, build_model
from upwell.config import Config
from upwell.domain.core.errors import ConfigError


class FakeClient:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls: list[dict] = []
        completions = SimpleNamespace(create=self._create)
        self.chat = SimpleNamespace(completions=completions)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        content = self.contents.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def settings(tmp_path, **overrides) -> ModelSettings:
    config = Config.load(tmp_path, env={})
    for key, value in overrides.items():
        config = config.with_value(f"model.{key}", value)
    return ModelSettings.from_config(config)


def test_plan_parses_json_tasks(tmp_path) -> None:
    client = FakeClient(
        ['{"tasks":[{"id":"A1","goal":"fetch bars","tool":"bars","args":{"symbols":["SPY"]}}]}']
    )
    model = ChatModel(settings(tmp_path), client=client)
    tasks = model.plan("compare SPY", as_of="2024-12-31T21:00:00Z")
    assert tasks == [
        {"id": "A1", "goal": "fetch bars", "tool": "bars", "args": {"symbols": ["SPY"]}}
    ]
    call = client.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["model"] == "gpt-4o-mini"


def test_bad_json_falls_back_to_one_task(tmp_path) -> None:
    model = ChatModel(settings(tmp_path), client=FakeClient(["not json"]))
    tasks = model.plan("look at BTC", as_of="2024-12-31T21:00:00Z")
    assert tasks == [{"id": "A1", "goal": "look at BTC"}]


def test_work_returns_prose_with_the_goal(tmp_path) -> None:
    model = ChatModel(settings(tmp_path), client=FakeClient(["SPY rose 8%."]))
    result = model.work({"goal": "summarise SPY"}, as_of="2024-12-31T21:00:00Z")
    assert result == {"summary": "SPY rose 8%.", "goal": "summarise SPY"}


def test_missing_key_names_the_env_var(tmp_path) -> None:
    model = ChatModel(settings(tmp_path), keys=_NoKeys())
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        model.complete([{"role": "user", "content": "hi"}])


def test_local_provider_needs_no_key(tmp_path) -> None:
    local = settings(tmp_path).__class__(
        provider="ollama",
        model="llama3.2",
        base_url="http://localhost:11434/v1",
        api_key_env=None,
        temperature=0.2,
        max_tokens=100,
        requires_key=False,
    )
    client = FakeClient(["ok"])
    model = ChatModel(local, client=client)
    assert model.complete([{"role": "user", "content": "hi"}]) == "ok"


class _NoKeys:
    def get(self, provider, env_var):
        return None


def test_build_model_from_config(tmp_path) -> None:
    client = FakeClient(['{"tasks":[]}'])
    model = build_model(Config.load(tmp_path, env={}), client=client)
    assert model.settings.provider == "openai"
    assert model.plan("x", as_of="2024-01-01")[0]["goal"] == "x"
