"""The CLI as a user runs it: demo → repro, bars → backtest, config explain."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path


def cli(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "upwell", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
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


def test_an_unknown_key_is_a_clean_error(tmp_path) -> None:
    result = cli(tmp_path, "config", "explain", "nope.nothing")
    assert result.returncode == 2
    assert "unknown config key" in result.stderr
