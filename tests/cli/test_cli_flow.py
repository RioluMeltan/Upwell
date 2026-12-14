"""The CLI as a user runs it: demo → repro, bars → backtest, config explain."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _clean_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if not any(token in key.upper() for token in ("API_KEY", "SECRET", "TOKEN"))
    }


def cli(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "upwell", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_clean_env(),
        check=False,
    )


def test_demo_then_repro_matches(tmp_path) -> None:
    demo = cli(tmp_path, "demo")
    assert demo.returncode == 0, demo.stderr
    assert "annualisation 252" in demo.stdout
    assert "annualisation 365" in demo.stdout
    run_id = re.search(r"run_[0-9a-f]+", demo.stdout).group(0)
    repro = cli(tmp_path, "repro", run_id)
    assert repro.returncode == 0, repro.stderr
    assert "MATCH" in repro.stdout


def test_config_explains_its_source(tmp_path) -> None:
    result = cli(tmp_path, "config", "explain", "costs.spread_bps")
    assert result.returncode == 0
    explained = json.loads(result.stdout)
    assert explained["source"] == "default"
    assert explained["value"] == 1.0


def test_bars_then_artifact_then_backtest(tmp_path) -> None:
    bars = cli(
        tmp_path,
        "bars",
        "--symbols",
        "SPY",
        "--start",
        "2024-01-01",
        "--end",
        "2024-01-31",
        "--as-of",
        "2024-01-31T21:00:00Z",
    )
    assert bars.returncode == 0, bars.stderr
    handle = json.loads(bars.stdout)
    assert handle["rows"] > 0

    meta = cli(tmp_path, "artifact", handle["id"], "--as", "meta")
    assert meta.returncode == 0
    assert json.loads(meta.stdout)["id"] == handle["id"]

    backtest = cli(
        tmp_path,
        "backtest",
        "--data",
        handle["id"],
        "--params",
        '{"lookback": 10}',
    )
    assert backtest.returncode == 0, backtest.stderr
    result = json.loads(backtest.stdout)["result"]
    assert result["schema"] == "upwell.result.v1"
    assert result["metrics"]["n_trials"] == 1

    sweep = cli(
        tmp_path,
        "sweep",
        "--data",
        handle["id"],
        "--params",
        '{"lookback": [10, 20]}',
    )
    assert sweep.returncode == 0, sweep.stderr
    swept = json.loads(sweep.stdout)
    assert swept["n_trials"] == 2
    assert swept["best"]["metrics"]["n_trials"] == 2
    assert swept["best"]["metrics"]["dsr"] is not None


def test_an_unknown_key_is_a_clean_error(tmp_path) -> None:
    result = cli(tmp_path, "config", "explain", "nope.nothing")
    assert result.returncode == 2
    assert "unknown config key" in result.stderr


def test_config_set_writes_a_toml_override(tmp_path) -> None:
    result = cli(tmp_path, "config", "set", "model.provider", "ollama")
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "upwell.toml").read_text(encoding="utf-8")
    assert 'provider = "ollama"' in text
    explained = cli(tmp_path, "config", "explain", "model.provider")
    assert json.loads(explained.stdout)["source"] == "upwell.toml"


def test_models_list_includes_local_and_custom(tmp_path) -> None:
    result = cli(tmp_path, "models", "list")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    ids = {preset["id"] for preset in payload["presets"]}
    assert {"openai", "ollama", "lmstudio", "custom"} <= ids
    assert payload["configured"]["provider"] == "openai"


def test_agent_without_a_key_names_the_env_var(tmp_path) -> None:
    result = cli(
        tmp_path,
        "agent",
        "--as-of",
        "2024-12-31T21:00:00Z",
        "summarise SPY",
    )
    assert result.returncode == 2
    assert "OPENAI_API_KEY" in result.stderr


def test_sources_list_includes_the_free_live_feed(tmp_path) -> None:
    result = cli(tmp_path, "sources", "list")
    assert result.returncode == 0, result.stderr
    sources = {source["name"]: source for source in json.loads(result.stdout)["sources"]}
    assert sources["demo"]["live"] is False
    assert sources["binance"]["live"] is True
    assert sources["binance"]["requires_key"] is False
