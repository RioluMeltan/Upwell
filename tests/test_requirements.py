"""The access registry accounts for every tool and drives states consistently."""

from __future__ import annotations

import sys

from upwell.doctor import run_doctor
from upwell.mcp.registry import TOOLS
from upwell.requirements import (
    READY_STATES,
    REQUIREMENTS,
    probe_requirement,
    remove_credential,
    resolve_credential,
    set_credential,
    status,
    status_for_requirement,
    status_map,
    tool_unavailable,
)


def _fake_keyring(monkeypatch) -> dict[tuple[str, str], str]:
    store: dict[tuple[str, str], str] = {}

    class FakeKeyring:
        @classmethod
        def get_password(cls, service: str, account: str) -> str | None:
            return store.get((service, account))

        @classmethod
        def set_password(cls, service: str, account: str, secret: str) -> None:
            store[(service, account)] = secret

        @classmethod
        def delete_password(cls, service: str, account: str) -> None:
            store.pop((service, account), None)

    monkeypatch.setitem(sys.modules, "keyring", FakeKeyring)
    return store


def test_every_registered_tool_is_accounted_for_exactly_once() -> None:
    unlocked = [tool for item in REQUIREMENTS for tool in item.unlocks]
    assert len(unlocked) == len(set(unlocked))
    assert set(unlocked) == {spec.name for spec in TOOLS}
    assert len(TOOLS) == 34
    assert {"macro", "filings"} <= set(unlocked)


def test_registry_ids_are_unique_and_states_are_known(tmp_path, monkeypatch) -> None:
    _fake_keyring(monkeypatch)
    ids = [item.id for item in REQUIREMENTS]
    assert len(ids) == len(set(ids))
    states = status(tmp_path, environ={})
    assert len(states) == len(REQUIREMENTS)
    allowed = {"ready", "keyless", "missing_key", "missing_extra", "unreachable"}
    assert all(item.state in allowed for item in states)
    payload = [item.to_dict() for item in states]
    assert {item["id"] for item in payload} == set(ids)


def test_set_remove_fred_key_flips_state_and_tool_gate(tmp_path, monkeypatch) -> None:
    store = _fake_keyring(monkeypatch)
    missing = status_for_requirement("fred", tmp_path, environ={})
    assert missing.state == "missing_key"
    reason = tool_unavailable("macro", root=tmp_path, environ={})
    assert reason is not None and "needs FRED_API_KEY" in reason
    assert tool_unavailable("filings", root=tmp_path, environ={}) is not None

    ready = set_credential("fred", "fake-key", root=tmp_path, environ={})
    assert ready.state == "ready"
    assert store[("upwell", "fred")] == "fake-key"
    values, source = resolve_credential("fred", root=tmp_path, environ={})
    assert values == {"FRED_API_KEY": "fake-key"}
    assert source is not None and "keyring" in source
    assert tool_unavailable("macro", root=tmp_path, environ={}) is None

    removed = remove_credential("fred", root=tmp_path, environ={})
    assert removed.state == "missing_key"
    assert ("upwell", "fred") not in store
    assert "needs FRED_API_KEY" in str(tool_unavailable("macro", root=tmp_path, environ={}))


def test_env_key_wins_and_alpaca_needs_both_fields(tmp_path, monkeypatch) -> None:
    store = _fake_keyring(monkeypatch)
    set_credential(
        "alpaca",
        {"ALPACA_API_KEY_ID": "id", "ALPACA_API_SECRET_KEY": "sec"},
        root=tmp_path,
        environ={},
    )
    assert status_for_requirement("alpaca", tmp_path, environ={}).state == "ready"
    assert ("upwell", "alpaca") in store
    values, source = resolve_credential("alpaca", root=tmp_path, environ={})
    assert values == {"ALPACA_API_KEY_ID": "id", "ALPACA_API_SECRET_KEY": "sec"}
    assert source is not None and "keyring" in source
    assert (
        status_for_requirement("alpaca", tmp_path, environ={"ALPACA_API_KEY_ID": "env"}).state
        == "missing_key"
    )
    env_values, env_source = resolve_credential(
        "alpaca",
        root=tmp_path,
        environ={"ALPACA_API_KEY_ID": "id", "ALPACA_API_SECRET_KEY": "sec"},
    )
    assert env_values == {"ALPACA_API_KEY_ID": "id", "ALPACA_API_SECRET_KEY": "sec"}
    assert env_source is not None and env_source.startswith("env:")


def test_credential_test_reports_401_cleanly_and_success(tmp_path, monkeypatch) -> None:
    _fake_keyring(monkeypatch)
    env = {"FRED_API_KEY": "fake-key"}
    ok, detail = probe_requirement(
        "fred", root=tmp_path, environ=env, http_get=lambda *a, **k: (401, "")
    )
    assert ok is False
    assert detail == "401 from provider"
    ok, detail = probe_requirement(
        "fred", root=tmp_path, environ=env, http_get=lambda *a, **k: (200, "{}")
    )
    assert ok is True
    assert "accepted" in detail
    ok, detail = probe_requirement("fred", root=tmp_path, environ={})
    assert ok is False
    assert "needs FRED_API_KEY" in detail


def test_sec_header_env_or_config_unlocks_filings(tmp_path, monkeypatch) -> None:
    _fake_keyring(monkeypatch)
    monkeypatch.setattr("upwell.agent.keys.KeyStore.get", lambda self, provider, env_var: None)
    assert status_for_requirement("sec-ua", tmp_path, environ={}).state == "missing_key"
    assert "needs SEC_USER_AGENT" in str(tool_unavailable("filings", root=tmp_path, environ={}))
    assert (
        status_for_requirement("sec-ua", tmp_path, environ={"SEC_USER_AGENT": "A a@b.c"}).state
        == "ready"
    )
    (tmp_path / "upwell.toml").write_text(
        '[sources]\nsec_user_agent = "Config contact c@d.e"\n', encoding="utf-8"
    )
    items = status_map(tmp_path, environ={})
    assert items["sec-ua"].state == "ready"


def test_doctor_and_credentials_list_agree_on_registry_states(tmp_path, monkeypatch) -> None:
    _fake_keyring(monkeypatch)
    monkeypatch.setattr("upwell.agent.keys.KeyStore.get", lambda self, provider, env_var: None)
    report = run_doctor(tmp_path, environ={})
    checks = {check["name"]: check for check in report["checks"]}
    states = status_map(tmp_path, environ={})
    for item in states.values():
        check = checks[f"access.{item.id}"]
        assert check["ok"] is item.ready
        assert check["required"] is False
    assert states["fred"].state == "missing_key"
    assert all(state.state in READY_STATES for state in states.values() if state.kind == "none")
