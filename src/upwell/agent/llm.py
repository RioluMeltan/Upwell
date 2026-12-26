"""An OpenAI-compatible chat model with a plan/work interface for the graph.

Every hosted provider in ``providers.PRESETS`` speaks this protocol, and so do
Ollama, LM Studio, vLLM and any gateway the user adds as ``custom``. The SDK is
imported lazily, and a key is required only when the preset says so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from upwell._optional import require
from upwell.config import Config
from upwell.domain.core.errors import ConfigError

from .keys import KeyStore
from .providers import get_preset

_PROMPT_PATH = Path(__file__).with_name("prompts") / "system.md"


def _principal_prompt() -> str:
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


_PLAN_TOOLS = """You are the principal agent of Upwell, a quant research harness.

Split the request into at most four independent tasks. For each task, name a tool
only when the tool is the right shortcut; otherwise leave the tool out and the
worker will reason with the model.

Available tools:
- bars: args {symbols, start, end, as_of, freq?}
- calendar: args {venue, start, end}
- universe: args {spec, as_of}
- artifact: args {artifact_id, as?}
- backtest: args {data, strategy?, params?, costs?}
- sweep: args {data, param_space, strategy?, costs?, objective?}
- exec: args {code, lang?, timeout_s?}

Return strict JSON:
{"tasks": [{"id": "A1", "goal": "...", "tool": "bars", "args": {...}}]}
"""

PLAN_SYSTEM = "\n\n".join(part for part in (_principal_prompt(), _PLAN_TOOLS) if part)

_WORK_WORKER = """You are a worker in Upwell. Answer the task in one short paragraph.
Every number you cite must carry its artifact id or run id. If you cannot produce
evidence, say what is missing instead of guessing."""

WORK_SYSTEM = "\n\n".join(part for part in (_principal_prompt(), _WORK_WORKER) if part)


@dataclass(frozen=True, slots=True)
class ModelSettings:
    provider: str
    model: str
    base_url: str | None
    api_key_env: str | None
    temperature: float
    max_tokens: int
    plan_model: str | None = None
    summary_model: str | None = None
    requires_key: bool = True

    @classmethod
    def from_config(cls, config: Config) -> ModelSettings:
        provider = str(config.get("model.provider"))
        preset = get_preset(provider)
        base_url = str(config.get("model.base_url") or preset.base_url or "") or None
        api_key_env = str(config.get("model.api_key_env") or preset.api_key_env or "") or None
        model = str(config.get("model.name") or preset.default_model)
        if not base_url:
            raise ConfigError(
                "custom provider has no base_url; "
                "set model.base_url to its OpenAI-compatible /v1 endpoint"
            )
        if not model:
            raise ConfigError(
                "model.name is empty; choose a model id in Config → Models or set model.name"
            )
        return cls(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            temperature=float(config.get("model.temperature")),
            max_tokens=int(config.get("model.max_tokens")),
            plan_model=str(config.get("model.plan_model") or "") or None,
            summary_model=str(config.get("model.summary_model") or "") or None,
            requires_key=preset.requires_key,
        )


class ChatModel:
    def __init__(
        self,
        settings: ModelSettings,
        *,
        client: Any | None = None,
        keys: KeyStore | None = None,
    ) -> None:
        self.settings = settings
        self._client = client
        self.keys = keys or KeyStore()

    @property
    def client(self) -> Any:
        if self._client is None:
            openai = require("openai", extra="agent")
            key = self.keys.get(self.settings.provider, self.settings.api_key_env)
            if self.settings.requires_key and not key:
                variable = self.settings.api_key_env or "the provider's API key"
                raise ConfigError(
                    f"no API key for {self.settings.provider}; set {variable} "
                    "or add it in Config → Models"
                )
            self._client = openai.OpenAI(
                api_key=key or "not-needed",
                base_url=self.settings.base_url,
            )
        return self._client

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        json_mode: bool = False,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": model or self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    def plan(self, prompt: str, as_of: str) -> list[dict[str, Any]]:
        content = self.complete(
            [
                {"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": f"as_of={as_of}\n{prompt}"},
            ],
            model=self.settings.plan_model,
            json_mode=True,
        )
        tasks = _parse_tasks(content)
        return tasks or [{"id": "A1", "goal": prompt}]

    def work(self, task: dict[str, Any], as_of: str) -> dict[str, Any]:
        content = self.complete(
            [
                {"role": "system", "content": WORK_SYSTEM},
                {
                    "role": "user",
                    "content": f"as_of={as_of}\ntask: {task.get('goal', '')}",
                },
            ],
            model=self.settings.summary_model,
        )
        return {"summary": content, "goal": task.get("goal", "")}


def _parse_tasks(content: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return []
    items = data.get("tasks") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    tasks: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, str):
            item = {"goal": item}
        if not isinstance(item, dict):
            continue
        goal = str(item.get("goal") or "").strip()
        if not goal:
            continue
        task: dict[str, Any] = {"id": str(item.get("id") or f"A{index}"), "goal": goal}
        if item.get("tool"):
            task["tool"] = str(item["tool"])
            args = item.get("args")
            task["args"] = args if isinstance(args, dict) else {}
        tasks.append(task)
    return tasks


def build_model(
    config: Config,
    *,
    client: Any | None = None,
    keys: KeyStore | None = None,
) -> ChatModel:
    return ChatModel(ModelSettings.from_config(config), client=client, keys=keys)
