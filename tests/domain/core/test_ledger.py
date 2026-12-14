"""The ledger is append-only; the manifest is the per-run summary."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from upwell.domain.core.clock import FixedClock
from upwell.domain.core.ledger import Ledger

START = datetime(2026, 12, 13, 4, 42, 11, tzinfo=UTC)


def make_ledger(tmp_path) -> Ledger:
    return Ledger(root=tmp_path, clock=FixedClock(START))


def read_lines(tmp_path) -> list[dict]:
    path = tmp_path / "runs" / "ledger.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_start_creates_the_run_directory_and_appends_a_line(tmp_path) -> None:
    run = make_ledger(tmp_path).start(task="momentum", run_id="run_91ab")
    assert run.status == "running"
    assert run.started_at == "2026-12-13T04:42:11.000000Z"
    assert (tmp_path / "runs" / "run_91ab" / "artifacts").is_dir()
    lines = read_lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["run_id"] == "run_91ab"
    assert lines[0]["task"] == "momentum"


def test_finish_writes_a_manifest_and_updates_the_ledger(tmp_path) -> None:
    ledger = make_ledger(tmp_path)
    run = ledger.start(task="momentum", run_id="run_91ab")
    finished = ledger.finish(
        run,
        status="ok",
        clock=FixedClock(START + timedelta(seconds=90)),
        spend_usd=0.041,
        calls=4,
    )
    manifest = json.loads(
        (tmp_path / "runs" / "run_91ab" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "ok"
    assert manifest["finished_at"] == "2026-12-13T04:43:41.000000Z"
    assert manifest["spend_usd"] == 0.041
    assert manifest["calls"] == 4
    assert manifest["repro"]["manifest"] == "runs/run_91ab/manifest.json"
    assert manifest["repro"]["match"] is None
    assert finished == ledger.get("run_91ab")
    assert len(read_lines(tmp_path)) == 2


def test_get_returns_the_latest_state(tmp_path) -> None:
    ledger = make_ledger(tmp_path)
    run = ledger.start(run_id="run_91ab")
    ledger.finish(run, status="aborted")
    assert ledger.get("run_91ab").status == "aborted"


def test_list_returns_runs_in_start_order(tmp_path) -> None:
    ledger = make_ledger(tmp_path)
    ledger.start(run_id="run_aaaa")
    ledger.start(run_id="run_bbbb")
    assert [run.run_id for run in ledger.list()] == ["run_aaaa", "run_bbbb"]


def test_ledger_is_append_only(tmp_path) -> None:
    ledger = make_ledger(tmp_path)
    run = ledger.start(run_id="run_91ab")
    ledger.finish(run, status="ok")
    ledger.finish(run, status="error")
    assert len(read_lines(tmp_path)) == 3
    assert ledger.get("run_91ab").status == "error"


def test_steps_are_carried_into_the_manifest_for_repro(tmp_path) -> None:
    ledger = make_ledger(tmp_path)
    run = ledger.start(run_id="run_91ab")
    steps = [{"tool": "bars", "args": {"symbols": ["SPY"]}, "sha256": "abc"}]
    finished = ledger.finish(run, status="ok", steps=steps)
    assert finished.steps == steps
    manifest = json.loads(
        (tmp_path / "runs" / "run_91ab" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["steps"] == steps
