"""Doctor diagnostics: structure, required checks, corpus hints and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import upwell.doctor as doctor


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["name"] == name)


def _all_modules_present(monkeypatch) -> None:
    monkeypatch.setattr(doctor, "find_spec", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(doctor, "installed", lambda extra: True)


def test_run_doctor_report_structure_and_required_checks(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    report = doctor.run_doctor(tmp_path, environ={})

    assert set(report) == {"ok", "checks", "summary"}
    assert report["ok"] is True
    assert isinstance(report["summary"], str) and report["summary"]
    for check in report["checks"]:
        assert set(check) == {"name", "ok", "required", "detail"}
        assert isinstance(check["ok"], bool)
        assert isinstance(check["required"], bool)
        assert isinstance(check["detail"], str)

    required = {check["name"] for check in report["checks"] if check["required"]}
    assert required == {"python", "data_deps", "demo_assets", "writable"}
    assert all(check["ok"] for check in report["checks"] if check["required"])


def test_missing_data_dependency_fails_required_check(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        doctor, "find_spec", lambda name: None if name == "pyarrow" else SimpleNamespace()
    )
    monkeypatch.setattr(doctor, "installed", lambda extra: True)
    report = doctor.run_doctor(tmp_path, environ={})

    deps = _check(report, "data_deps")
    assert deps["ok"] is False
    assert deps["required"] is True
    assert "pyarrow" in deps["detail"]
    assert report["ok"] is False


def test_missing_demo_fixture_fails_required_check(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    monkeypatch.setattr(doctor, "DEMO_ROOT", tmp_path / "missing-demo")
    report = doctor.run_doctor(tmp_path, environ={})

    demo = _check(report, "demo_assets")
    assert demo["ok"] is False
    assert demo["required"] is True
    assert report["ok"] is False


def test_optional_extras_are_reported_as_warnings(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    monkeypatch.setattr(doctor, "installed", lambda extra: extra.key in {"tui", "models"})
    report = doctor.run_doctor(tmp_path, environ={})

    assert report["ok"] is True
    assert _check(report, "extra.tui")["ok"] is True
    assert _check(report, "extra.tui")["required"] is False
    assert _check(report, "extra.agent")["ok"] is False
    assert _check(report, "extra.agent")["required"] is False
    assert "upwell[agent]" in _check(report, "extra.agent")["detail"]


def test_missing_corpus_warns_with_install_hint(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    monkeypatch.setattr(doctor, "state_path", lambda: tmp_path / "setup.json")
    report = doctor.run_doctor(tmp_path, environ={})

    corpus = _check(report, "corpus")
    assert corpus["ok"] is False
    assert corpus["required"] is False
    assert "upwell install corpus --essential" in corpus["detail"]
    assert report["ok"] is True


def test_present_corpus_reports_counts(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    corpus_dir = tmp_path / "rag" / "corpus"
    index_dir = tmp_path / "rag" / "index"
    corpus_dir.mkdir(parents=True)
    index_dir.mkdir(parents=True)
    (corpus_dir / "chunks.jsonl").write_text('{"id": "1"}\n{"id": "2"}\n', encoding="utf-8")
    (index_dir / "meta.json").write_text(
        json.dumps({"n": 2, "backend": "hashing"}), encoding="utf-8"
    )
    report = doctor.run_doctor(tmp_path, environ={})

    corpus = _check(report, "corpus")
    assert corpus["ok"] is True
    assert "2 chunks" in corpus["detail"]
    assert "hashing" in corpus["detail"]


def test_invalid_model_config_is_reported_gracefully(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    (tmp_path / "upwell.toml").write_text('[model]\nprovider = "nope"\n', encoding="utf-8")
    report = doctor.run_doctor(tmp_path, environ={})

    assert _check(report, "config_file")["ok"] is True
    model = _check(report, "model")
    assert model["ok"] is False
    assert model["required"] is False
    assert "unknown model provider" in model["detail"]
    assert report["ok"] is True


def test_missing_model_key_is_an_optional_warning(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    monkeypatch.setattr(doctor, "state_path", lambda: tmp_path / "setup.json")

    class NoKeyStore:
        def __init__(self, **kwargs) -> None:
            pass

        def source(self, provider, env_var):
            return None

    monkeypatch.setattr(doctor, "KeyStore", NoKeyStore)
    report = doctor.run_doctor(tmp_path, environ={})

    key = _check(report, "key_source")
    assert key["ok"] is False
    assert key["required"] is False
    assert "OPENAI_API_KEY" in key["detail"]
    assert report["ok"] is True


def test_setup_state_reports_completed(tmp_path, monkeypatch) -> None:
    _all_modules_present(monkeypatch)
    state = tmp_path / "setup.json"
    state.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(doctor, "state_path", lambda: state)
    report = doctor.run_doctor(tmp_path, environ={})

    check = _check(report, "setup_state")
    assert check["ok"] is True
    assert check["required"] is False


def test_cli_parses_doctor_json_flag() -> None:
    from upwell.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["doctor", "--json"])
    assert args.command == "doctor"
    assert args.json is True
    assert parser.parse_args(["doctor"]).json is False


def test_cli_doctor_json_subprocess(tmp_path) -> None:
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(token in key.upper() for token in ("API_KEY", "SECRET", "TOKEN"))
    }
    result = subprocess.run(
        [sys.executable, "-m", "upwell", "doctor", "--json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert result.returncode in {0, 1}, result.stderr
    payload = json.loads(result.stdout)
    assert set(payload) == {"ok", "checks", "summary"}
    assert isinstance(payload["ok"], bool)
    assert isinstance(payload["checks"], list)
    assert payload["checks"]
    assert payload["ok"] is (result.returncode == 0)
