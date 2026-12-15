"""Memory register: evidence guard, adjudication, duplicates, decay and verify."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from upwell.domain.core.clock import FixedClock
from upwell.domain.core.errors import SchemaError
from upwell.domain.memory import (
    DuplicateClaimError,
    MemoryRegister,
    RecordNotFound,
    estimate_tokens,
    verify,
)
from upwell.domain.records import compute_record_hash, verify_chain

CLOCK = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


@pytest.fixture()
def memory(tmp_path) -> MemoryRegister:
    return MemoryRegister(tmp_path, clock=CLOCK)


def _prereg_body() -> dict:
    return {
        "hypothesis": "20d momentum predicts 5d forward returns net of 10bps",
        "grid": {"lookback": [10, 20, 40]},
        "acceptance": {"metric": "dsr", "threshold": 0.5, "min_obs": 2000},
    }


def test_claim_without_evidence_is_rejected(memory: MemoryRegister, tmp_path) -> None:
    with pytest.raises(SchemaError, match="evidence"):
        memory.remember("claim", {"statement": "momentum works"}, [])
    result = memory.recall()
    assert result["records"] == []
    assert memory.verify().count == 0


def test_remember_hashes_and_records_chain(memory: MemoryRegister, tmp_path) -> None:
    record = memory.remember(
        "prereg",
        _prereg_body(),
        ["art_0010"],
        id="pre_7b21",
        run_id="run_1",
    )
    assert record["id"] == "pre_7b21"
    assert record["kind"] == "prereg"
    assert record["schema"] == "upwell.record.v1"
    assert record["evidence"] == ["art_0010"]
    assert record["scope"]["run_id"] == "run_1"
    assert record["body"]["written"] == record["created"]
    payload = record.copy()
    stored_hash = payload.pop("hash")
    assert stored_hash == compute_record_hash(record)
    assert verify_chain([record]).ok is True
    check = memory.verify()
    assert check.ok is True
    assert check.count == 1
    assert memory.db_path == tmp_path / ".upwell" / "memory.db"

    # Pre-registrations are immutable: the register refuses to adjudicate them.
    with pytest.raises(SchemaError, match="not a claim"):
        memory.adjudicate("pre_7b21", "supported", "dsr 0.61", ["art_0011"])


def test_negative_result_uses_closed_cause_of_death(memory: MemoryRegister) -> None:
    with pytest.raises(SchemaError, match="cause_of_death"):
        memory.remember(
            "negative",
            {"attempt": "ETH/BTC 1h pairs", "cause_of_death": "bad luck"},
            ["run_7e11"],
        )
    record = memory.remember(
        "negative",
        {
            "attempt": "ETH/BTC 1h pairs",
            "cause_of_death": "cost",
            "repro": "upwell repro run_7e11",
            "revisit_if": "maker rebate below 1bps",
        },
        ["run_7e11", "art_dd21"],
    )
    assert record["body"]["cause_of_death"] == "cost"
    recalled = memory.recall("ETH/BTC pairs", kind="negative")
    assert [row["id"] for row in recalled["records"]] == [record["id"]]


def test_adjudicate_appends_versions_and_duplicate_falsified_claim_is_refused(
    memory: MemoryRegister,
) -> None:
    claim = memory.remember(
        "claim",
        {
            "statement": "20d cross-sectional momentum on top-30 crypto predicts 5d returns",
            "status": "preregistered",
            "prereg": "pre_7b21",
        },
        ["art_9f3a", "run_c3f0"],
        id="clm_9f3a",
    )
    adjudicated = memory.adjudicate(
        "clm_9f3a",
        "falsified",
        "cost_kill gate failed at 10bps",
        ["art_cost"],
    )
    assert adjudicated["id"] == claim["id"]
    assert adjudicated["body"]["status"] == "falsified"
    assert adjudicated["body"]["verdict_basis"] == "cost_kill gate failed at 10bps"
    assert adjudicated["body"]["version"] == 2
    assert adjudicated["body"]["supersedes"] == claim["hash"]
    assert adjudicated["evidence"] == ["art_9f3a", "run_c3f0", "art_cost"]

    # The old version is intact and still retrievable.
    original = memory.get("clm_9f3a", version=1)
    assert original["body"]["status"] == "preregistered"
    assert original["hash"] == claim["hash"]
    assert len(memory.history("clm_9f3a")) == 2

    # A re-test of the same dead idea is refused with a pointer.
    with pytest.raises(DuplicateClaimError) as exc_info:
        memory.remember(
            "claim",
            {"statement": "20d cross-sectional momentum on top-30 crypto predicts 5d returns"},
            ["art_new"],
        )
    error = exc_info.value
    assert error.existing_id == "clm_9f3a"
    assert error.status == "falsified"
    assert "art_cost" in str(error)
    assert len(memory.recall(kind="claim")["records"]) == 1


def test_forget_marks_retired_and_never_deletes(memory: MemoryRegister) -> None:
    lesson = memory.remember(
        "lesson",
        {"statement": "binance archive daily files have gaps before 2019-08"},
        ["art_c31d"],
        id="lsn_4c0d",
    )
    retired = memory.forget("lsn_4c0d", "superseded by REST backfill")
    assert retired["body"]["status"] == "retired"
    assert retired["body"]["retired_reason"] == "superseded by REST backfill"
    assert retired["body"]["version"] == 2
    assert retired["body"]["supersedes"] == lesson["hash"]
    assert len(memory.history("lsn_4c0d")) == 2
    with pytest.raises(RecordNotFound):
        memory.get("lsn_missing")

    assert memory.recall()["records"] == []
    retired_rows = memory.recall(status="retired")["records"]
    assert [row["id"] for row in retired_rows] == ["lsn_4c0d"]
    assert memory.verify().ok is True


def test_recall_filters_budget_and_decay(memory: MemoryRegister) -> None:
    memory.remember(
        "lesson",
        {"statement": "binance archive daily files have gaps before 2019-08; page REST"},
        ["art_c31d"],
    )
    memory.remember(
        "negative",
        {"attempt": "ETH/BTC 1h pairs", "cause_of_death": "cost"},
        ["run_7e11"],
    )
    claim = memory.remember(
        "claim",
        {
            "statement": "funding rate carry works in Asia hours",
            "decay": {"checked_at": "2026-12-01", "next_check": "2027-03-01"},
        },
        ["art_1111"],
    )
    due_claim = memory.remember(
        "claim",
        {
            "statement": "basis trade carry survives costs",
            "decay": {"checked_at": "2026-06-01", "next_check": "2026-12-01"},
        },
        ["art_2222"],
    )

    found = memory.recall("binance archive gaps REST")
    assert found["records"][0]["kind"] == "lesson"
    assert found["count"] == 1
    assert memory.recall("ETH/BTC", kind="negative")["count"] == 1

    claims = memory.recall(kind="claim")
    assert {row["id"] for row in claims["records"]} == {claim["id"], due_claim["id"]}
    assert claims["decay_due"] == [due_claim["id"]]

    budget = estimate_tokens(due_claim)
    limited = memory.recall(kind="claim", budget_tokens=budget)
    assert limited["count"] == 1
    assert limited["records"][0]["id"] == due_claim["id"]
    assert limited["truncated"] is True
    assert limited["tokens_used"] <= budget


def test_verify_detects_tampered_record_in_sqlite(memory: MemoryRegister, tmp_path) -> None:
    first = memory.remember(
        "lesson",
        {"statement": "first lesson"},
        ["art_0001"],
    )
    memory.remember("lesson", {"statement": "second lesson"}, ["art_0002"])
    assert memory.verify().ok is True
    assert verify(tmp_path).ok is True

    db_path = tmp_path / ".upwell" / "memory.db"
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT record FROM records WHERE hash = ?", (first["hash"],)).fetchone()
        assert row is not None
        import json

        payload = json.loads(row[0])
        payload["body"]["statement"] = "tampered lesson"
        conn.execute(
            "UPDATE records SET record = ? WHERE hash = ?",
            (json.dumps(payload, sort_keys=True, separators=(",", ":")), first["hash"]),
        )
        conn.commit()
    finally:
        conn.close()

    check = memory.verify()
    assert check.ok is False
    assert "hash mismatch" in (check.error or "")
    assert verify(tmp_path).ok is False
