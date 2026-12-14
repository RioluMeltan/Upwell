"""Keys: env first, OS keyring second, never the config file."""

from __future__ import annotations

import sys

from upwell.agent.keys import KeyStore


def test_environment_wins() -> None:
    keys = KeyStore(environ={"OPENAI_API_KEY": "sk-env"})
    assert keys.get("openai", "OPENAI_API_KEY") == "sk-env"
    assert keys.source("openai", "OPENAI_API_KEY") == "env:OPENAI_API_KEY"


def test_missing_key_is_none(monkeypatch) -> None:
    import upwell.agent.keys as module
    from upwell.domain.core.errors import OptionalDependencyError

    def missing(*args, **kwargs):
        raise OptionalDependencyError("keyring", extra="agent")

    monkeypatch.setattr(module, "require", missing)
    assert KeyStore(environ={}).get("openai", "OPENAI_API_KEY") is None
    assert KeyStore(environ={}).source("openai", "OPENAI_API_KEY") is None


def test_keyring_round_trip(monkeypatch) -> None:
    class FakeKeyring:
        store: dict[tuple[str, str], str] = {}

        @classmethod
        def get_password(cls, service: str, provider: str):
            return cls.store.get((service, provider))

        @classmethod
        def set_password(cls, service: str, provider: str, secret: str) -> None:
            cls.store[(service, provider)] = secret

        @classmethod
        def delete_password(cls, service: str, provider: str) -> None:
            cls.store.pop((service, provider), None)

    monkeypatch.setitem(sys.modules, "keyring", FakeKeyring)
    FakeKeyring.store.clear()
    keys = KeyStore(environ={})
    keys.set("deepseek", "sk-keyring")
    assert keys.get("deepseek", "DEEPSEEK_API_KEY") == "sk-keyring"
    assert keys.source("deepseek", "DEEPSEEK_API_KEY") == "keyring"
    keys.delete("deepseek")
    assert keys.get("deepseek", "DEEPSEEK_API_KEY") is None
