"""The single ``upwell.record.v1`` envelope shared by memory and panel records.

Rules encoded here:

* ``kind`` is a closed, versioned list.
* Every record cites at least one evidence artifact id.
* The hash covers the canonical envelope (everything except ``hash`` itself)
  through :func:`upwell.domain.core.hashing.hash_value`.
* Records are append-only: superseding produces a new envelope carrying the
  same logical id, ``version`` and ``supersedes`` metadata in its body, and a
  ``prev_hash`` that links it into the chain.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast, get_args

from upwell.domain.core.clock import Clock, SystemClock, to_iso
from upwell.domain.core.errors import SchemaError
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.ids import new_record_id

RECORD_SCHEMA = "upwell.record.v1"

RecordKind = Literal[
    "claim",
    "prereg",
    "negative",
    "lesson",
    "argument",
    "verdict",
    "metric",
    "flow_node",
]
RECORD_KINDS: tuple[str, ...] = get_args(RecordKind)

SCOPE_KEYS: tuple[str, ...] = ("run_id", "agent_id", "node_id")

_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "id",
        "kind",
        "scope",
        "evidence",
        "body",
        "prev_hash",
        "hash",
        "created",
    }
)


class RecordError(SchemaError):
    """A record envelope is malformed or fails an invariant."""


def body_schema(kind: str) -> str:
    """Return the body schema identifier for an envelope kind."""
    checked = _check_kind(kind)
    return f"{RECORD_SCHEMA}.{checked}"


def _check_kind(kind: str) -> RecordKind:
    if not isinstance(kind, str) or kind not in RECORD_KINDS:
        raise RecordError(f"unknown record kind {kind!r}; expected one of {RECORD_KINDS}")
    return cast(RecordKind, kind)


def _normalise_evidence(evidence: Sequence[str] | None) -> list[str]:
    if evidence is None or isinstance(evidence, (str, bytes, bytearray)):
        raise RecordError("evidence is empty; add at least one artifact id")
    items = list(evidence)
    if not items:
        raise RecordError("evidence is empty; cite at least one artifact id")
    result: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise RecordError(
                "evidence contains an empty or non-string entry; use non-empty artifact id strings"
            )
        result.append(item.strip())
    return result


def _normalise_body(body: Mapping[str, Any] | None) -> dict[str, Any]:
    if body is None:
        return {}
    if not isinstance(body, Mapping):
        raise RecordError("record body is not a mapping; pass a dict of body fields")
    result = dict(body)
    try:
        hash_value(result)
    except (TypeError, ValueError) as exc:
        raise RecordError(f"record body is not canonically serialisable: {exc}") from exc
    return result


def normalise_scope(
    scope: Mapping[str, Any] | None = None,
    *,
    run_id: str | None = None,
    agent_id: str | None = None,
    node_id: str | None = None,
) -> dict[str, Any]:
    """Copy a scope mapping and merge explicit convenience fields."""
    result: dict[str, Any] = {}
    if scope is not None:
        if not isinstance(scope, Mapping):
            raise RecordError("record scope is not a mapping; pass a dict of scope fields")
        for key, value in scope.items():
            if not isinstance(key, str):
                raise RecordError("record scope has a non-string key; use string keys only")
            result[key] = value
    for key, value in (("run_id", run_id), ("agent_id", agent_id), ("node_id", node_id)):
        if value is not None:
            result[key] = value
    return result


def _normalise_created(created: str | datetime | None, clock: Clock | None) -> str:
    if isinstance(created, datetime):
        return to_iso(created)
    if created is not None:
        if not isinstance(created, str) or not created.strip():
            raise RecordError(
                "record created field is not an ISO timestamp; pass an ISO-8601 string"
            )
        return created
    return to_iso((clock or SystemClock()).now())


def _validate_prev_hash(prev_hash: str | None) -> str | None:
    if prev_hash is None:
        return None
    if not isinstance(prev_hash, str) or not prev_hash.strip():
        raise RecordError("prev_hash is invalid; pass a non-empty record hash or None")
    return prev_hash


@dataclass(frozen=True, slots=True)
class Record:
    """One immutable version in the record chain."""

    schema: str
    id: str
    kind: RecordKind
    scope: dict[str, Any]
    evidence: list[str]
    body: dict[str, Any]
    prev_hash: str | None
    hash: str
    created: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "id": self.id,
            "kind": self.kind,
            "scope": dict(self.scope),
            "evidence": list(self.evidence),
            "body": dict(self.body),
            "prev_hash": self.prev_hash,
            "hash": self.hash,
            "created": self.created,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Record:
        if not isinstance(data, Mapping):
            raise RecordError("record is not a mapping; pass a record dict")
        missing = sorted(key for key in _ENVELOPE_KEYS if key not in data)
        if missing:
            raise RecordError(f"record envelope missing {missing[0]!r}")
        extra = sorted(set(data) - _ENVELOPE_KEYS)
        if extra:
            raise RecordError(f"record envelope has unexpected field {extra[0]!r}")
        schema = data["schema"]
        if schema != RECORD_SCHEMA:
            raise RecordError(f"unsupported record schema {schema!r}; expected {RECORD_SCHEMA!r}")
        identifier = data["id"]
        if not isinstance(identifier, str) or not identifier.strip():
            raise RecordError("record id is empty or not a string; provide a non-empty id")
        kind = _check_kind(str(data["kind"]))
        scope_raw = data["scope"]
        if not isinstance(scope_raw, Mapping):
            raise RecordError("record scope is not a mapping; pass a dict of scope fields")
        scope = normalise_scope(scope_raw)
        evidence_raw = data["evidence"]
        if not isinstance(evidence_raw, Sequence) or isinstance(
            evidence_raw, (str, bytes, bytearray)
        ):
            raise RecordError("record evidence is not a list; pass artifact ids as a list")
        evidence = _normalise_evidence(evidence_raw)
        body = _normalise_body(data["body"] if isinstance(data["body"], Mapping) else None)
        if not isinstance(data["body"], Mapping):
            raise RecordError("record body is not a mapping; pass a dict of body fields")
        prev_hash = _validate_prev_hash(cast(str | None, data["prev_hash"]))
        record_hash = data["hash"]
        if not isinstance(record_hash, str) or not record_hash.strip():
            raise RecordError("record hash is empty or not a string; provide the stored hash")
        created = data["created"]
        if not isinstance(created, str) or not created.strip():
            raise RecordError(
                "record created field is not an ISO timestamp; use an ISO-8601 string"
            )
        return cls(
            schema=RECORD_SCHEMA,
            id=identifier,
            kind=kind,
            scope=scope,
            evidence=evidence,
            body=body,
            prev_hash=prev_hash,
            hash=record_hash,
            created=created,
        )


def _payload(record: Record | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(record, Record):
        data = record.to_dict()
    elif isinstance(record, Mapping):
        data = dict(record)
    else:
        raise RecordError("record is neither a Record nor a mapping; pass one of those")
    data.pop("hash", None)
    # Hash exactly the canonical envelope fields so stray keys cannot change meaning.
    return {key: data.get(key) for key in _ENVELOPE_KEYS if key != "hash"}


def compute_record_hash(record: Record | Mapping[str, Any]) -> str:
    """Canonical hash of the envelope with the ``hash`` field removed."""
    return hash_value(_payload(record))


# Friendly alias used by callers that prefer a verb-free name.
hash_record = compute_record_hash


def create_record(
    kind: str,
    body: Mapping[str, Any] | None = None,
    evidence: Sequence[str] | None = None,
    *,
    id: str | None = None,
    scope: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    agent_id: str | None = None,
    node_id: str | None = None,
    prev_hash: str | None = None,
    created: str | datetime | None = None,
    clock: Clock | None = None,
) -> Record:
    """Build and hash a new record, enforcing the envelope invariants."""
    checked_kind = _check_kind(kind)
    normalised_evidence = _normalise_evidence(evidence)
    normalised_body = _normalise_body(body)
    normalised_scope = normalise_scope(scope, run_id=run_id, agent_id=agent_id, node_id=node_id)
    created_at = _normalise_created(created, clock)
    checked_prev = _validate_prev_hash(prev_hash)
    identifier = id
    if identifier is None:
        moment = created if isinstance(created, datetime) else None
        identifier = new_record_id(now=moment, entropy=None)
    if not isinstance(identifier, str) or not identifier.strip():
        raise RecordError("record id is empty or not a string; provide a non-empty id")
    envelope: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "id": identifier.strip(),
        "kind": checked_kind,
        "scope": normalised_scope,
        "evidence": normalised_evidence,
        "body": normalised_body,
        "prev_hash": checked_prev,
        "created": created_at,
    }
    envelope["hash"] = compute_record_hash(envelope)
    return Record.from_dict(envelope)


def version_of(record: Record | Mapping[str, Any]) -> int:
    """Return the body version (defaults to 1 for a first write)."""
    body = record.body if isinstance(record, Record) else record.get("body", {})
    if isinstance(body, Mapping):
        value = body.get("version", 1)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            return value
    return 1


def supersede_record(
    previous: Record,
    *,
    body: Mapping[str, Any] | None = None,
    evidence: Sequence[str] | None = None,
    scope: Mapping[str, Any] | None = None,
    created: str | datetime | None = None,
    prev_hash: str | None = None,
    id: str | None = None,
    clock: Clock | None = None,
) -> Record:
    """Append a new version of ``previous`` without mutating the old one.

    ``body`` is a patch merged over the previous body. The new body records
    ``version`` (previous + 1) and ``supersedes`` (previous hash). By default
    the new envelope keeps the same logical id and links its ``prev_hash`` to
    the previous version; a store with a global chain can pass the global head
    as ``prev_hash`` instead.
    """
    if not isinstance(previous, Record):
        raise RecordError("previous value is not a Record; pass a Record before superseding it")
    patch = dict(body) if body is not None else {}
    if not isinstance(body, Mapping) and body is not None:
        raise RecordError("record body patch is not a mapping; pass a dict of fields to update")
    merged_body = dict(previous.body)
    merged_body.update(patch)
    merged_body["version"] = version_of(previous) + 1
    merged_body["supersedes"] = previous.hash
    new_evidence = list(previous.evidence) if evidence is None else evidence
    merged_scope = dict(previous.scope)
    if scope is not None:
        merged_scope.update(normalise_scope(scope))
    return create_record(
        previous.kind,
        merged_body,
        new_evidence,
        id=id or previous.id,
        scope=merged_scope,
        prev_hash=previous.hash if prev_hash is None else prev_hash,
        created=created,
        clock=clock,
    )


def verify_record(record: Record | Mapping[str, Any]) -> bool:
    """True when the stored hash matches a fresh canonical hash."""
    try:
        parsed = record if isinstance(record, Record) else Record.from_dict(record)
        return parsed.hash == compute_record_hash(parsed)
    except (RecordError, TypeError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class ChainCheck:
    """Result of verifying a record chain."""

    ok: bool
    count: int
    head: str | None = None
    error: str | None = None
    index: int | None = None
    record_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "count": self.count,
            "head": self.head,
            "error": self.error,
            "index": self.index,
            "record_id": self.record_id,
        }


def verify_chain(records: Iterable[Record | Mapping[str, Any]]) -> ChainCheck:
    """Verify hashes and ``prev_hash`` links in storage order."""
    expected_prev: str | None = None
    head: str | None = None
    count = 0
    for index, item in enumerate(records):
        try:
            record = item if isinstance(item, Record) else Record.from_dict(item)
            # Re-run full validation even for already constructed Record objects.
            Record.from_dict(record.to_dict())
        except (RecordError, TypeError, ValueError) as exc:
            record_id = None
            if isinstance(item, Record):
                record_id = item.id
            elif isinstance(item, Mapping) and isinstance(item.get("id"), str):
                record_id = cast(str, item.get("id"))
            return ChainCheck(
                ok=False,
                count=count,
                head=head,
                error=f"malformed record at position {index}: {exc}",
                index=index,
                record_id=record_id,
            )
        recomputed = compute_record_hash(record)
        if recomputed != record.hash:
            return ChainCheck(
                ok=False,
                count=count,
                head=head,
                error=(
                    f"hash mismatch for record {record.id!r} at position {index}: "
                    "content was modified after hashing"
                ),
                index=index,
                record_id=record.id,
            )
        if record.prev_hash != expected_prev:
            return ChainCheck(
                ok=False,
                count=count,
                head=head,
                error=(
                    f"prev_hash mismatch for record {record.id!r} at position {index}: "
                    "chain link is broken"
                ),
                index=index,
                record_id=record.id,
            )
        expected_prev = record.hash
        head = record.hash
        count += 1
    return ChainCheck(ok=True, count=count, head=head)


# Alternative name kept for discoverability.
verify_records = verify_chain
