"""The phase-1 exit test, offline: demo, then repro with matching hashes."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from upwell.demo import run_demo, sparkline
from upwell.domain.core.clock import FixedClock
from upwell.mcp.toolbox import Toolbox
from upwell.repro import run_repro

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


def test_demo_runs_both_asset_classes_offline(tmp_path) -> None:
    lines: list[str] = []
    output = run_demo(tmp_path, toolbox=Toolbox(tmp_path, clock=FIXED), out=lines.append)
    assert len(output["results"]) == 2
    annualisations = [item["result"]["spec"]["annualisation"] for item in output["results"]]
    assert annualisations == [252, 365]
    assert output["results"][0]["symbol"] == "SPY"
    assert output["results"][1]["symbol"] == "BTC-USD"
    text = "\n".join(lines)
    assert "upwell demo" in text
    assert "repro: upwell repro" in text
    assert any(character in text for character in "▁▂▃▄▅▆▇█")
    assert len(output["steps"]) == 4


def test_demo_ledger_manifest_carries_the_steps(tmp_path) -> None:
    output = run_demo(tmp_path, toolbox=Toolbox(tmp_path, clock=FIXED), out=lambda _: None)
    manifest = json.loads(
        (tmp_path / "runs" / output["run_id"] / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["steps"] == output["steps"]
    assert manifest["status"] == "ok"


def test_repro_matches_every_recorded_hash(tmp_path) -> None:
    demo = run_demo(tmp_path, toolbox=Toolbox(tmp_path, clock=FIXED), out=lambda _: None)
    result = run_repro(demo["run_id"], tmp_path, out=lambda _: None)
    assert result["match"] is True
    assert result["mismatches"] == []


def test_repro_reports_a_mismatch_instead_of_pretending(tmp_path) -> None:
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("tamper")
    bad_steps = [
        {
            "tool": "bars",
            "args": {
                "symbols": ["SPY"],
                "start": "2024-01-01",
                "end": "2024-01-31",
                "as_of": "2024-01-31T21:00:00Z",
            },
            "sha256": "0" * 64,
        }
    ]
    finished = box.finish("ok", steps=bad_steps)
    result = run_repro(finished.run_id, tmp_path, out=lambda _: None)
    assert result["match"] is False
    assert "sha256" in result["mismatches"][0]


def test_sparkline_is_bounded() -> None:
    line = sparkline([1.0, 2.0, 3.0], width=3)
    assert len(line) == 3
    assert sparkline([], width=3) == ""
