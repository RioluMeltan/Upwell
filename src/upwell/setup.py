"""First-run setup: choose extras, corpus and bundled skills, then record that setup happened."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from upwell import __version__
from upwell.domain.core.clock import SystemClock
from upwell.install import CORPUS_PROFILES, install_corpus, install_skills


@dataclass(frozen=True, slots=True)
class Extra:
    key: str
    label: str
    modules: tuple[str, ...]
    recommended: bool = False


EXTRAS: tuple[Extra, ...] = (
    Extra("data", "demo, parquet lake and HTTP data", ("numpy", "pyarrow", "httpx"), True),
    Extra("tui", "terminal interface", ("textual",), True),
    Extra("agent", "LangGraph agent and model providers", ("openai", "langgraph"), True),
    Extra("mcp", "MCP tool servers", ("fastmcp",), False),
    Extra("sources", "Alpaca / ccxt vendor adapters", ("alpaca", "ccxt"), False),
    Extra(
        "models", "xgb / lgbm / scikit-learn estimators", ("xgboost", "lightgbm", "sklearn"), False
    ),
    Extra("sentiment", "FinBERT sentiment", ("transformers", "torch"), False),
)


def state_path() -> Path:
    return Path.home() / ".upwell" / "setup.json"


def is_first_run(
    state_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    environment = environ if environ is not None else __import__("os").environ
    if environment.get("UPWELL_SKIP_SETUP", "").lower() in {"1", "true", "yes"}:
        return False
    return not Path(state_file or state_path()).exists()


def installed(extra: Extra) -> bool:
    return all(find_spec(module) is not None for module in extra.modules)


def missing_recommended() -> list[str]:
    return [extra.key for extra in EXTRAS if extra.recommended and not installed(extra)]


def parse_extras(text: str) -> list[str]:
    value = text.strip().lower()
    if value in {"a", "all"}:
        return [extra.key for extra in EXTRAS]
    if not value:
        return missing_recommended()
    selected: list[str] = []
    known = {extra.key for extra in EXTRAS}
    for part in value.replace(",", " ").split():
        if part.isdigit() and 1 <= int(part) <= len(EXTRAS):
            selected.append(EXTRAS[int(part) - 1].key)
        elif part in known:
            selected.append(part)
    return list(dict.fromkeys(selected))


def install_command(extras: list[str]) -> str:
    if not extras:
        return ""
    return f'uv tool install --force "upwell[{",".join(extras)}]"'


def parse_corpus(text: str) -> str | None:
    value = text.strip().lower()
    if value in {"", "n", "none", "no", "skip"}:
        return None
    if value in {"e", "essential"}:
        return "essential"
    if value in {"s", "standard"}:
        return "standard"
    if value in {"a", "all"}:
        return "all"
    return None


def run_setup(
    *,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
    runner: Callable[..., Any] | None = None,
    root: str | Path = ".",
    state_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    out(f"Upwell {__version__} — first-run setup")
    out("")
    out("Optional pieces (installed extras are marked):")
    for index, extra in enumerate(EXTRAS, start=1):
        status = "installed" if installed(extra) else "not installed"
        mark = " *" if extra.recommended else ""
        out(f"  {index}. {extra.key:<10} {extra.label} [{status}]{mark}")
    out("  * recommended. Enter numbers/names, 'all', or leave blank for recommended.")

    extras = parse_extras(ask("Extras to install: "))
    command = install_command(extras)
    if command:
        out(f"\nInstall command:\n  {command}")
        if ask("Run it now? [y/N] ").strip().lower() in {"y", "yes"}:
            result = (runner or subprocess.run)(command, shell=True)
            if getattr(result, "returncode", 1) == 0:
                out("Extras installed.")
            else:
                out("Install did not complete; run the command above manually.")

    profile = parse_corpus(ask("Corpus: [n]one, [e]ssential, [s]tandard, [a]ll [n]: "))
    if profile:
        out(f"Installing the {profile} corpus...")
        try:
            install_corpus(root, profile=profile, out=out)
        except Exception as exc:  # installation should never crash setup
            out(f"Corpus install failed: {exc}")
            out(f"Run later: upwell install corpus --{profile}")
    else:
        out("Corpus skipped; run `upwell install corpus --essential` when needed.")

    skills_answer = ask("Skills: install bundled skills into this project? [y/N] ")
    skills_installed: list[str] = []
    if skills_answer.strip().lower() in {"y", "yes", "s"}:
        out("Installing bundled skills...")
        try:
            result = install_skills(root, out=out)
            skills_installed = list(result["installed"])
            if result["skipped"]:
                out(
                    "Some skills were already installed; "
                    "use `upwell install skills --force` to replace."
                )
        except Exception as exc:  # installation should never crash setup
            out(f"Skills install failed: {exc}")
            out("Run later: upwell install skills")
    else:
        out("Skills skipped; run `upwell install skills` when needed.")

    state = {
        "version": __version__,
        "extras": extras,
        "corpus": profile,
        "skills": skills_installed,
        "completed_at": SystemClock().iso(),
    }
    path = Path(state_file or state_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    out("")
    out("Setup complete. Next: `upwell demo`, `upwell tui`, or `upwell --help`.")
    return state


def corpus_choices() -> list[str]:
    return list(CORPUS_PROFILES)


def is_interactive() -> bool:
    return bool(
        getattr(sys.stdin, "isatty", lambda: False)()
        and getattr(sys.stdout, "isatty", lambda: False)()
    )
