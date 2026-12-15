"""CLI access registry: list/set/test/remove and structured missing-key errors."""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest

from upwell import cli
from upwell.agent.keys import KeyStore
from upwell.domain.core.errors import ConfigError
from upwell.mcp.registry import TOOLS
from upwell.requirements import REQUIREMENTS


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


def test_credentials_list_json_returns_every_requirement(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    _fake_keyring(monkeypatch)
    code = cli.main(["credentials", "list", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == len(REQUIREMENTS)
    assert {item["id"] for item in payload} == {req.id for req in REQUIREMENTS}
    assert all("state" in item for item in payload)


def test_credentials_set_test_remove_never_echoes_secret(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    _fake_keyring(monkeypatch)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: "fake-secret")
    code = cli.main(["credentials", "set", "fred"])
    captured = capsys.readouterr()
    assert code == 0
    assert "fake-secret" not in captured.out
    assert "fake-secret" not in captured.err
    assert json.loads(captured.out)["state"] == "ready"

    monkeypatch.setattr(
        "upwell.requirements._http_get",
        lambda *args, **kwargs: (401, ""),
    )
    code = cli.main(["credentials", "test", "fred"])
    captured = capsys.readouterr()
    assert code == 1
    assert "401 from provider" in captured.err
    assert "Traceback" not in captured.err

    monkeypatch.setattr(
        "upwell.requirements._http_get",
        lambda *args, **kwargs: (200, "{}"),
    )
    code = cli.main(["credentials", "test", "fred"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    code = cli.main(["credentials", "remove", "fred"])
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["state"] == "missing_key"


def test_macro_and_filings_help_and_missing_credential_errors(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    _fake_keyring(monkeypatch)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(KeyStore, "get", lambda self, provider, env_var: None)

    parser = cli.build_parser()
    with pytest.raises(SystemExit) as macro_help:
        parser.parse_args(["macro", "--help"])
    assert macro_help.value.code == 0
    with pytest.raises(SystemExit) as filings_help:
        parser.parse_args(["filings", "--help"])
    assert filings_help.value.code == 0
    assert {spec.name for spec in TOOLS} >= {"macro", "filings"}

    code = cli.main(["macro", "--series-ids", "DGS10", "--as-of", "2024-12-31T21:00:00Z"])
    captured = capsys.readouterr()
    assert code == 1
    assert "needs FRED_API_KEY" in captured.err
    assert "Traceback" not in captured.err

    code = cli.main(["filings", "AAPL", "--as-of", "2024-12-31T21:00:00Z"])
    captured = capsys.readouterr()
    assert code == 1
    assert "needs SEC_USER_AGENT" in captured.err
    assert "Traceback" not in captured.err


def test_macro_with_fake_key_attempts_request_and_surfaces_401(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    _fake_keyring(monkeypatch)
    monkeypatch.setenv("FRED_API_KEY", "fake-key")
    calls: list[str] = []

    def fake_get(url: str, params: dict[str, Any]) -> dict[str, Any]:
        calls.append(url)
        raise ConfigError("401 from provider")

    monkeypatch.setattr(
        "upwell.domain.data.sources.fred.FredSource._http_get",
        staticmethod(fake_get),
    )
    code = cli.main(["macro", "--series-ids", "DGS10", "--as-of", "2024-12-31T21:00:00Z"])
    captured = capsys.readouterr()
    assert code != 0
    assert calls
    assert "401 from provider" in captured.err
    assert "Traceback" not in captured.err
    assert "fake-key" not in captured.err
