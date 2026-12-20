"""First-run setup: choices, commands, state and skip behaviour."""

from __future__ import annotations

import json
from types import SimpleNamespace

import upwell.setup as setup


def test_parse_extras_accepts_numbers_names_and_all(monkeypatch) -> None:
    monkeypatch.setattr(setup, "installed", lambda extra: False)
    assert setup.parse_extras("1, 3") == ["data", "agent"]
    assert setup.parse_extras("tui") == ["tui"]
    assert setup.parse_extras("all") == [extra.key for extra in setup.EXTRAS]
    assert setup.parse_extras("") == ["data", "tui", "agent"]


def test_parse_extras_skips_installed_recommended(monkeypatch) -> None:
    monkeypatch.setattr(setup, "installed", lambda extra: extra.key == "data")
    assert setup.parse_extras("") == ["tui", "agent"]


def test_parse_corpus_choices() -> None:
    assert setup.parse_corpus("") is None
    assert setup.parse_corpus("n") is None
    assert setup.parse_corpus("e") == "essential"
    assert setup.parse_corpus("standard") == "standard"
    assert setup.parse_corpus("a") == "all"


def test_install_command_names_the_extras() -> None:
    assert setup.install_command([]) == ""
    assert "upwell[data,tui]" in setup.install_command(["data", "tui"])


def test_first_run_uses_state_file_and_environment(tmp_path) -> None:
    state = tmp_path / "setup.json"
    assert setup.is_first_run(state, environ={}) is True
    state.write_text("{}", encoding="utf-8")
    assert setup.is_first_run(state, environ={}) is False
    fresh = tmp_path / "other.json"
    assert setup.is_first_run(fresh, environ={"UPWELL_SKIP_SETUP": "1"}) is False


def test_run_setup_records_choices(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(setup, "installed", lambda extra: False)
    state_file = tmp_path / "setup.json"
    answers = iter(["1", "n", "n", "n"])

    state = setup.run_setup(
        ask=lambda prompt: next(answers),
        out=lambda _: None,
        state_file=state_file,
        environ={},
    )
    assert state["extras"] == ["data"]
    assert state["corpus"] is None
    assert state["skills"] == []
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["extras"] == ["data"]
    assert saved["version"]


def test_run_setup_installs_a_corpus_profile_when_chosen(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(setup, "installed", lambda extra: False)
    calls: list[str] = []

    def fake_install(root, *, profile, out):
        calls.append(profile)
        return {"sources": ["statsmodels", "nist"]}

    monkeypatch.setattr(setup, "install_corpus", fake_install)
    answers = iter(["1", "n", "e", "n"])
    state = setup.run_setup(
        ask=lambda prompt: next(answers),
        out=lambda _: None,
        state_file=tmp_path / "setup.json",
        environ={},
    )
    assert calls == ["essential"]
    assert state["corpus"] == "essential"


def test_run_setup_can_run_the_install_command(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(setup, "installed", lambda extra: False)
    commands: list[str] = []
    answers = iter(["1", "y", "n", "n"])
    setup.run_setup(
        ask=lambda prompt: next(answers),
        out=lambda _: None,
        runner=lambda command, shell: commands.append(command) or SimpleNamespace(returncode=0),
        state_file=tmp_path / "setup.json",
        environ={},
    )
    assert commands and "upwell[data]" in commands[0]


def test_run_setup_installs_skills_when_chosen(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(setup, "installed", lambda extra: False)
    calls: list[str] = []

    def fake_skills(root, *, out):
        calls.append(str(root))
        return {"installed": ["split-hygiene"], "skipped": []}

    monkeypatch.setattr(setup, "install_skills", fake_skills)
    answers = iter(["1", "n", "n", "y"])
    state = setup.run_setup(
        ask=lambda prompt: next(answers),
        out=lambda _: None,
        state_file=tmp_path / "setup.json",
        environ={},
    )
    assert calls == ["."]
    assert state["skills"] == ["split-hygiene"]


def test_cli_has_setup_and_no_setup_flag() -> None:
    from upwell.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["setup"]).command == "setup"
    args = parser.parse_args(["--no-setup"])
    assert args.no_setup is True
