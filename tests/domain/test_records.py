"""Shared record envelope: hashing, evidence guard, versions and chain verify."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from upwell.domain.core.clock import FixedClock
from upwell.domain.core.hashing import hash_value
from upwell.domain.records import (
    RECORD_SCHEMA,
    RecordError,
    body_schema,
    compute_record_hash,
    create_record,
    supersede_record,
    verify_chain,
    verify_record,
)

CLOCK = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))


def _record(kind: str = "claim", body: dict | None = None, evidence: list[str] | None = None):
    return create_record(
        kind,
        body or {"statement": "momentum works"},
        evidence if evidence is not None else ["art_0001"],
        id="rec_test",
        scope={"run_id": "run_1", "agent_id": "agent_1"},
        created=CLOCK.now(),
    )


def test_hash_is_canonical_over_the_envelope() -> None:
    record = _record()
    assert record.schema == RECORD_SCHEMA
    assert record.kind == "claim"
    assert body_schema("claim") == "upwell.record.v1.claim"
    payload = record.to_dict()
    stored_hash = payload.pop("hash")
    assert stored_hash == hash_value(payload)
    assert compute_record_hash(record) == stored_hash
    assert verify_record(record) is True


def test_evidence_is_required_and_non_empty() -> None:
    with pytest.raises(RecordError, match="evidence"):
        _record(evidence=[])
    with pytest.raises(RecordError, match="evidence"):
        _record(evidence=[" "])
    with pytest.raises(RecordError, match="kind"):
        _record(kind="diary")
    with pytest.raises(RecordError, match="schema"):
        bad = _record().to_dict()
        bad["schema"] = "upwell.record.v0"
        from upwell.domain.records import Record

        Record.from_dict(bad)


def test_chain_verify_passes_and_detects_tamper() -> None:
    first = _record()
    second = create_record(
        "lesson",
        {"statement": "page the REST API before 2019-08"},
        ["art_0002"],
        id="rec_two",
        prev_hash=first.hash,
        created=CLOCK.now(),
    )
    third = create_record(
        "negative",
        {"cause_of_death": "cost"},
        ["art_0003"],
        id="rec_three",
        prev_hash=second.hash,
        created=CLOCK.now(),
    )
    check = verify_chain([first, second, third])
    assert check.ok is True
    assert check.count == 3
    assert check.head == third.hash

    tampered = first.to_dict()
    tampered["body"]["statement"] = "edited after the fact"
    bad = verify_chain([tampered, second, third])
    assert bad.ok is False
    assert bad.index == 0
    assert "hash mismatch" in (bad.error or "")

    # Re-hashing the edited record still breaks the next prev_hash link.
    from upwell.domain.records import Record

    rehashed_payload = dict(tampered)
    rehashed_payload["hash"] = compute_record_hash(rehashed_payload)
    rehashed = Record.from_dict(rehashed_payload).to_dict()
    broken_link = verify_chain([rehashed, second, third])
    assert broken_link.ok is False
    assert broken_link.index == 1
    assert "prev_hash mismatch" in (broken_link.error or "")


def test_supersede_appends_a_linked_version_without_mutating_previous() -> None:
    first = _record()
    second = supersede_record(
        first,
        body={"status": "falsified", "verdict_basis": "cost kill"},
        evidence=["art_0001", "art_0004"],
        created=CLOCK.now(),
    )
    assert second.id == first.id
    assert second.kind == first.kind
    assert second.hash != first.hash
    assert second.body["version"] == 2
    assert second.body["supersedes"] == first.hash
    assert second.prev_hash == first.hash
    assert second.evidence == ["art_0001", "art_0004"]
    assert first.body == {"statement": "momentum works"}
    assert first.body.get("version") is None or first.body.get("version") == 1
    assert verify_chain([first, second]).ok is True
