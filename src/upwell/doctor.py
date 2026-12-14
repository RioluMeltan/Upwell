"""Environment diagnostics: required pieces, optional extras, config and corpus."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from upwell.agent.keys import KeyStore
from upwell.agent.llm import ModelSettings
from upwell.assets.demo_data import DEMO_ROOT
from upwell.config import Config
from upwell.setup import EXTRAS, installed, is_first_run, state_path

MIN_PYTHON = (3, 11)
DATA_MODULES = ("numpy", "pyarrow", "httpx")
DEMO_FILES = ("instruments.json", "bars_SPY.csv", "bars_BTC-USD.csv")
OPTIONAL_EXTRA_KEYS = ("tui", "agent", "mcp", "models", "sentiment", "sources")


def _check(name: str, ok: bool, required: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "required": required, "detail": detail}


def _has_module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _check_python() -> dict[str, Any]:
    version = sys.version_info
    ok = (version.major, version.minor) >= MIN_PYTHON
    detail = f"{version.major}.{version.minor}.{version.micro} (need >= 3.11)"
    return _check("python", ok, True, detail)


def _check_data_deps() -> dict[str, Any]:
    available = [module for module in DATA_MODULES if _has_module(module)]
    missing = [module for module in DATA_MODULES if module not in available]
    if missing:
        detail = f'missing {", ".join(missing)}; pip install "upwell[data]"'
    else:
        detail = f"installed {', '.join(available)}"
    return _check("data_deps", not missing, True, detail)


def _check_demo_fixture() -> dict[str, Any]:
    missing = [name for name in DEMO_FILES if not (DEMO_ROOT / name).is_file()]
    if missing:
        detail = f"missing {', '.join(missing)} under {DEMO_ROOT}"
    else:
        detail = f"fixture present at {DEMO_ROOT}"
    return _check("demo_assets", not missing, True, detail)


def _check_writable(root: Path) -> dict[str, Any]:
    temp_path: str | None = None
    ok = False
    detail = ""
    try:
        handle, temp_path = tempfile.mkstemp(prefix=".upwell-doctor-", dir=root)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write("ok")
        ok = True
        detail = f"{root} is writable"
    except OSError as exc:
        detail = f"{root} is not writable: {exc}"
    finally:
        if temp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(temp_path)
    return _check("writable", ok, True, detail)


def _check_extras() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for extra in EXTRAS:
        if extra.key not in OPTIONAL_EXTRA_KEYS:
            continue
        try:
            available = installed(extra)
        except Exception as exc:  # a broken module finder should not crash doctor
            available = False
            detail = f"{extra.label}: could not check ({exc})"
        else:
            if available:
                detail = f"{extra.label} installed"
            else:
                detail = f'{extra.label} not installed; pip install "upwell[{extra.key}]"'
        checks.append(_check(f"extra.{extra.key}", available, False, detail))
    return checks


def _check_config(
    root: Path, environ: Mapping[str, str] | None
) -> tuple[list[dict[str, Any]], Config | None]:
    checks: list[dict[str, Any]] = []
    config_file = root / "upwell.toml"
    present = config_file.is_file()
    checks.append(
        _check(
            "config_file",
            present,
            False,
            str(config_file) if present else "not found; using defaults",
        )
    )

    env = dict(environ) if environ is not None else None
    config: Config | None = None
    try:
        config = Config.load(root, env=env)
        settings = ModelSettings.from_config(config)
    except Exception as exc:
        checks.append(_check("model", False, False, str(exc)))
        checks.append(_check("key_source", False, False, "not checked: model configuration failed"))
        return checks, config

    detail = f"provider={settings.provider} model={settings.model}"
    if settings.base_url:
        detail += f" base_url={settings.base_url}"
    checks.append(_check("model", True, False, detail))

    try:
        source = KeyStore(environ=environ).source(settings.provider, settings.api_key_env)
    except Exception as exc:
        source = None
        key_error = f" ({exc})"
    else:
        key_error = ""

    if source:
        checks.append(_check("key_source", True, False, f"key from {source}"))
    elif not settings.requires_key:
        checks.append(_check("key_source", True, False, f"no key required for {settings.provider}"))
    else:
        variable = settings.api_key_env or "the provider's API key"
        checks.append(
            _check(
                "key_source",
                False,
                False,
                f"no API key for {settings.provider}; set {variable}{key_error}",
            )
        )
    return checks, config


def _count_chunks(path: Path) -> int | None:
    try:
        with path.open(encoding="utf-8") as stream:
            return sum(1 for line in stream if line.strip())
    except OSError:
        return None


def _index_meta(path: Path) -> str:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "index metadata present"
    if not isinstance(meta, dict):
        return "index metadata present"
    parts: list[str] = []
    if "n" in meta:
        parts.append(f"n={meta['n']}")
    if meta.get("backend"):
        parts.append(f"backend={meta['backend']}")
    return ", ".join(parts) if parts else "index metadata present"


def _check_corpus(root: Path, config: Config | None) -> dict[str, Any]:
    rag_value = "rag"
    if config is not None:
        with contextlib.suppress(Exception):
            rag_value = str(config.get("rag.root") or "rag")
    rag_root = Path(rag_value)
    if not rag_root.is_absolute():
        rag_root = root / rag_root
    chunks_path = rag_root / "corpus" / "chunks.jsonl"
    meta_path = rag_root / "index" / "meta.json"
    chunks_present = chunks_path.is_file()
    meta_present = meta_path.is_file()
    count = _count_chunks(chunks_path) if chunks_present else None
    count_text = str(count) if count is not None else "unknown"

    if chunks_present and meta_present:
        detail = f"{count_text} chunks; {_index_meta(meta_path)}"
        ok = True
    elif chunks_present:
        detail = (
            f"{count_text} chunks; index metadata missing at {meta_path}; "
            "run `upwell install corpus --essential`"
        )
        ok = False
    else:
        detail = f"corpus missing at {chunks_path}; run `upwell install corpus --essential`"
        ok = False
    return _check("corpus", ok, False, detail)


def _check_setup_state(environ: Mapping[str, str] | None) -> dict[str, Any]:
    path = state_path()
    try:
        first_run = is_first_run(path, environ=environ)
    except Exception as exc:
        return _check("setup_state", False, False, f"could not check setup state: {exc}")
    if first_run:
        detail = f"first run; setup not completed ({path})"
    else:
        detail = f"setup completed ({path})"
    return _check("setup_state", not first_run, False, detail)


def run_doctor(root: str | Path = ".", environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    root_path = Path(root)
    checks: list[dict[str, Any]] = [
        _check_python(),
        _check_data_deps(),
        _check_demo_fixture(),
        _check_writable(root_path),
        *_check_extras(),
    ]
    config_checks, config = _check_config(root_path, environ)
    checks.extend(config_checks)
    checks.append(_check_corpus(root_path, config))
    checks.append(_check_setup_state(environ))

    required = [check for check in checks if check["required"]]
    required_failed = [check["name"] for check in required if not check["ok"]]
    passed = sum(1 for check in checks if check["ok"])
    ok = not required_failed
    summary = (
        f"{len(required) - len(required_failed)}/{len(required)} required checks passed; "
        f"{passed}/{len(checks)} checks passed"
    )
    if required_failed:
        summary += f"; required failed: {', '.join(required_failed)}"
    return {"ok": ok, "checks": checks, "summary": summary}
