"""Persistent research memory: claims, pre-registrations, negatives, lessons.

Backed by stdlib ``sqlite3`` (``.upwell/memory.db`` under a project root).
The register is append-only: every change creates a new version of the same
logical record and links it into the hash chain. Nothing is ever deleted.
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from upwell.domain.core.clock import Clock, SystemClock, to_iso
from upwell.domain.core.errors import SchemaError, UpwellError
from upwell.domain.core.hashing import canonical_json
from upwell.domain.records import (
    ChainCheck,
    Record,
    create_record,
    supersede_record,
    verify_chain,
    version_of,
)

CAUSE_OF_DEATH: tuple[str, ...] = (
    "lookahead",
    "cost",
    "overfit",
    "regime",
    "sample",
    "data_quality",
    "no_edge",
    "capacity",
)

CLAIM_STATUSES: tuple[str, ...] = (
    "preregistered",
    "supported",
    "falsified",
    "expired",
    "inconclusive",
    "retired",
)

MEMORY_KINDS: tuple[str, ...] = ("claim", "prereg", "negative", "lesson")

_KIND_PREFIX: dict[str, str] = {
    "claim": "clm",
    "prereg": "pre",
    "negative": "neg",
    "lesson": "lsn",
}

_WORD = re.compile(r"[a-z0-9_]+")


class MemoryStoreError(UpwellError):
    """Base class for deliberate memory-register failures."""


class RecordNotFound(MemoryStoreError):
    """No record with that id exists in the register."""

    def __init__(self, record_id: str) -> None:
        super().__init__(f"memory record not found: {record_id}")
        self.record_id = record_id


class DuplicateClaimError(MemoryStoreError):
    """A new claim matches one already in the register."""

    def __init__(
        self,
        existing_id: str,
        status: str,
        created: str,
        evidence: Sequence[str],
        message: str,
    ) -> None:
        super().__init__(message)
        self.existing_id = existing_id
        self.status = status
        self.created = created
        self.evidence = list(evidence)


def _resolve_db_path(root: str | Path, db_path: str | Path | None = None) -> Path:
    base = Path(root)
    if db_path is not None:
        candidate = Path(db_path)
        return candidate if candidate.is_absolute() else base / candidate
    if base.name == ".upwell":
        return base / "memory.db"
    return base / ".upwell" / "memory.db"


def default_db_path(root: str | Path = ".") -> Path:
    """Location of ``memory.db`` for a project root."""
    return _resolve_db_path(root)


def _normalise_text(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _duplicate_match(left: str, right: str) -> bool:
    a = _normalise_text(left)
    b = _normalise_text(right)
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = set(a.split()), set(b.split())
    if min(len(ta), len(tb)) < 4:
        return False
    union = ta | tb
    return bool(union) and len(ta & tb) / len(union) >= 0.85


def _searchable_text(record: Mapping[str, Any]) -> str:
    body = record.get("body", {})
    parts: list[str] = [str(record.get("id", "")), str(record.get("kind", ""))]
    if isinstance(body, Mapping):
        for value in body.values():
            if isinstance(value, str):
                parts.append(value)
            elif isinstance(value, (list, tuple)):
                parts.extend(str(item) for item in value if isinstance(item, (str, int, float)))
            elif isinstance(value, Mapping):
                parts.append(json.dumps(value, sort_keys=True, default=str))
    evidence = record.get("evidence", [])
    if isinstance(evidence, Sequence) and not isinstance(evidence, str):
        parts.extend(str(item) for item in evidence)
    return " ".join(parts)


def estimate_tokens(value: Any) -> int:
    """Cheap deterministic token estimate (~4 characters per token)."""
    if isinstance(value, bytes):
        size = len(value)
    elif isinstance(value, str):
        size = len(value.encode("utf-8"))
    else:
        size = len(canonical_json(value))
    return max(1, (size + 3) // 4)


def is_due_for_recheck(record: Mapping[str, Any], as_of: str | None = None) -> bool:
    """True when a claim's decay ``next_check`` date has arrived."""
    body = record.get("body", {})
    if not isinstance(body, Mapping):
        return False
    decay = body.get("decay")
    if not isinstance(decay, Mapping):
        return False
    next_check = decay.get("next_check")
    if not isinstance(next_check, str) or len(next_check) < 10:
        return False
    today = as_of if as_of is not None else datetime.now(UTC).date().isoformat()
    return next_check[:10] <= today[:10]


def _status_for(kind: str, body: Mapping[str, Any]) -> str:
    explicit = body.get("status")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if kind == "claim":
        return "preregistered"
    if kind == "prereg":
        return "registered"
    if kind == "negative":
        return "recorded"
    return "active"


class MemoryRegister:
    """SQLite-backed, hash-chained register of research conclusions."""

    def __init__(
        self,
        root: str | Path = ".",
        *,
        clock: Clock | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.clock = clock or SystemClock()
        self.db_path = _resolve_db_path(self.root, db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._read() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    record TEXT NOT NULL,
                    hash TEXT NOT NULL UNIQUE,
                    prev_hash TEXT,
                    created TEXT NOT NULL,
                    UNIQUE(id, version)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_records_id ON records(id, version)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_records_kind_status ON records(kind, status)"
            )
            conn.commit()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _last_hash(conn: sqlite3.Connection) -> str | None:
        row = conn.execute("SELECT hash FROM records ORDER BY seq DESC LIMIT 1").fetchone()
        return cast(str, row["hash"]) if row is not None else None

    @staticmethod
    def _latest_row(conn: sqlite3.Connection, record_id: str) -> sqlite3.Row | None:
        return cast(
            sqlite3.Row | None,
            conn.execute(
                "SELECT * FROM records WHERE id = ? ORDER BY version DESC LIMIT 1",
                (record_id,),
            ).fetchone(),
        )

    @staticmethod
    def _all_latest_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
        rows = conn.execute("SELECT * FROM records ORDER BY seq ASC").fetchall()
        latest: dict[str, sqlite3.Row] = {}
        for row in rows:
            latest[str(row["id"])] = row
        return list(latest.values())

    @staticmethod
    def _insert(conn: sqlite3.Connection, record: Record, status: str) -> None:
        stored = canonical_json(record.to_dict()).decode("utf-8")
        conn.execute(
            """
            INSERT INTO records
                (id, kind, version, status, record, hash, prev_hash, created)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.kind,
                version_of(record),
                status,
                stored,
                record.hash,
                record.prev_hash,
                record.created,
            ),
        )

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> Record:
        try:
            data = json.loads(cast(str, row["record"]))
        except (json.JSONDecodeError, TypeError) as exc:
            raise MemoryStoreError(f"corrupt record row {row['id']!r}: {exc}") from exc
        if not isinstance(data, Mapping):
            raise MemoryStoreError(f"corrupt record row {row['id']!r}: not a mapping")
        return Record.from_dict(data)

    def _unique_id(self, conn: sqlite3.Connection, kind: str) -> str:
        prefix = _KIND_PREFIX[kind]
        while True:
            candidate = f"{prefix}_{secrets.token_hex(2)}"
            exists = conn.execute(
                "SELECT 1 FROM records WHERE id = ? LIMIT 1", (candidate,)
            ).fetchone()
            if exists is None:
                return candidate

    def _validate_body(self, kind: str, body: dict[str, Any], created: str) -> None:
        if kind == "claim":
            statement = body.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                raise SchemaError(
                    "claim body is missing a statement; set 'statement' to the claim text"
                )
            status = _status_for(kind, body)
            if status not in CLAIM_STATUSES:
                raise SchemaError(
                    f"unknown claim status {status!r}; expected one of {CLAIM_STATUSES}"
                )
        elif kind == "prereg":
            hypothesis = body.get("hypothesis")
            if not isinstance(hypothesis, str) or not hypothesis.strip():
                raise SchemaError(
                    "prereg body is missing a hypothesis; set 'hypothesis' to a non-empty statement"
                )
            if not isinstance(body.get("grid"), Mapping):
                raise SchemaError(
                    "prereg body is missing a grid mapping; "
                    "set 'grid' to the planned parameter grid"
                )
            if not isinstance(body.get("acceptance"), Mapping):
                raise SchemaError(
                    "prereg body is missing acceptance criteria; set 'acceptance' to a mapping"
                )
            body.setdefault("written", created)
        elif kind == "negative":
            cause = body.get("cause_of_death")
            if cause not in CAUSE_OF_DEATH:
                raise SchemaError(
                    f"negative cause_of_death {cause!r} is not in the closed list {CAUSE_OF_DEATH}"
                )
        elif kind == "lesson":
            statement = body.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                raise SchemaError(
                    "lesson body is missing a statement; set 'statement' to the lesson text"
                )
        else:  # pragma: no cover - guarded by remember()
            raise SchemaError(f"unsupported memory kind {kind!r}")

    def remember(
        self,
        kind: str,
        body: Mapping[str, Any] | None = None,
        evidence: Sequence[str] | None = None,
        *,
        id: str | None = None,
        scope: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        agent_id: str | None = None,
        node_id: str | None = None,
        **body_fields: Any,
    ) -> dict[str, Any]:
        """Validate and append a new record; returns the envelope as a dict."""
        if kind not in MEMORY_KINDS:
            raise SchemaError(f"unknown memory kind {kind!r}; expected one of {MEMORY_KINDS}")
        if body is not None and not isinstance(body, Mapping):
            raise SchemaError("memory body is not a mapping; pass a dict of memory fields")
        normalised_body = dict(body or {})
        if body_fields:
            normalised_body.update(body_fields)
        created = to_iso(self.clock.now())
        self._validate_body(kind, normalised_body, created)

        with self._tx() as conn:
            if kind == "claim":
                statement = cast(str, normalised_body["statement"])
                duplicates = self._find_duplicate_claim(conn, statement)
                if duplicates is not None:
                    raise duplicates
            if id is not None:
                existing = conn.execute(
                    "SELECT 1 FROM records WHERE id = ? LIMIT 1", (id,)
                ).fetchone()
                if existing is not None:
                    raise SchemaError(
                        f"record {id!r} already exists; append a version with adjudicate()"
                    )
                record_id = id
            else:
                record_id = self._unique_id(conn, kind)
            prev_hash = self._last_hash(conn)
            record = create_record(
                kind,
                normalised_body,
                evidence,
                id=record_id,
                scope=scope,
                run_id=run_id,
                agent_id=agent_id,
                node_id=node_id,
                prev_hash=prev_hash,
                created=created,
                clock=self.clock,
            )
            self._insert(conn, record, _status_for(kind, record.body))
            return record.to_dict()

    def _find_duplicate_claim(
        self, conn: sqlite3.Connection, statement: str
    ) -> DuplicateClaimError | None:
        for row in self._all_latest_rows(conn):
            if str(row["kind"]) != "claim" or str(row["status"]) == "retired":
                continue
            record = self._record_from_row(row)
            existing = record.body.get("statement")
            if not isinstance(existing, str):
                continue
            if _duplicate_match(statement, existing):
                status = _status_for("claim", record.body)
                evidence = ", ".join(record.evidence)
                message = (
                    f"duplicate of existing claim {record.id} "
                    f"(status {status}, created {record.created}, evidence {evidence})"
                )
                return DuplicateClaimError(
                    record.id, status, record.created, record.evidence, message
                )
        return None

    def get(self, record_id: str, *, version: int | None = None) -> dict[str, Any]:
        """Return one record version (latest by default)."""
        with self._read() as conn:
            if version is None:
                row = self._latest_row(conn, record_id)
            else:
                row = cast(
                    sqlite3.Row | None,
                    conn.execute(
                        "SELECT * FROM records WHERE id = ? AND version = ? LIMIT 1",
                        (record_id, version),
                    ).fetchone(),
                )
        if row is None:
            raise RecordNotFound(record_id)
        return self._record_from_row(row).to_dict()

    def history(self, record_id: str) -> list[dict[str, Any]]:
        """All versions of a logical record in append order."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT * FROM records WHERE id = ? ORDER BY version ASC", (record_id,)
            ).fetchall()
        if not rows:
            raise RecordNotFound(record_id)
        return [self._record_from_row(row).to_dict() for row in rows]

    def recall(
        self,
        query: str = "",
        *,
        kind: str | None = None,
        status: str | None = None,
        limit: int = 10,
        budget_tokens: int | None = None,
        include_retired: bool = False,
    ) -> dict[str, Any]:
        """Search the latest version of each record, with citations and budgets."""
        if kind is not None and kind not in MEMORY_KINDS:
            raise SchemaError(f"unknown memory kind {kind!r}; expected one of {MEMORY_KINDS}")
        if limit < 1:
            raise SchemaError("recall limit is below 1; request at least one record")
        limit = min(int(limit), 100)
        query_terms = _tokens(query)
        now_iso = to_iso(self.clock.now())

        with self._read() as conn:
            rows = self._all_latest_rows(conn)

        candidates: list[tuple[float, int, dict[str, Any], str]] = []
        for row in rows:
            record = self._record_from_row(row)
            record_kind = record.kind
            record_status = _status_for(record_kind, record.body)
            if kind is not None and record_kind != kind:
                continue
            if status is not None:
                if record_status != status:
                    continue
            elif record_status == "retired" and not include_retired:
                continue
            payload = record.to_dict()
            score = 0.0
            if query_terms:
                haystack = _searchable_text(payload)
                hay_tokens = _tokens(haystack)
                score = float(len(query_terms & hay_tokens))
                normalised_query = _normalise_text(query)
                if normalised_query and normalised_query in _normalise_text(haystack):
                    score += 0.5
                if score <= 0:
                    continue
            candidates.append((score, int(row["seq"]), payload, record_status))

        if query_terms:
            candidates.sort(key=lambda item: (-item[0], -item[1]))
        else:
            candidates.sort(key=lambda item: -item[1])

        records: list[dict[str, Any]] = []
        used_tokens = 0
        truncated = False
        for _score, _seq, payload, _status in candidates:
            if len(records) >= limit:
                truncated = True
                break
            cost = estimate_tokens(payload)
            if budget_tokens is not None and used_tokens + cost > budget_tokens:
                truncated = True
                break
            records.append(payload)
            used_tokens += cost

        due = [
            str(payload["id"])
            for payload in records
            if payload.get("kind") == "claim" and is_due_for_recheck(payload, now_iso)
        ]
        result: dict[str, Any] = {
            "query": query,
            "kind": kind,
            "status": status,
            "limit": limit,
            "records": records,
            "results": records,
            "count": len(records),
            "truncated": truncated,
            "tokens_used": used_tokens,
            "budget_tokens": budget_tokens,
            "decay_due": due,
        }
        return result

    def adjudicate(
        self,
        claim_id: str,
        status: str,
        basis: Any,
        evidence: Sequence[str] | None = None,
        *,
        scope: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a new version of a claim with a new status and verdict basis."""
        if status not in {"supported", "falsified", "expired", "inconclusive"}:
            raise SchemaError(
                "adjudicate received an unknown status; "
                "choose supported, falsified, expired or inconclusive"
            )
        if isinstance(basis, str):
            if not basis.strip():
                raise SchemaError(
                    "adjudicate is missing a verdict basis; "
                    "set verdict_basis to explain the decision"
                )
            basis_value: Any = basis.strip()
        elif basis is None or (isinstance(basis, (Mapping, list, tuple)) and not basis):
            raise SchemaError(
                "adjudicate is missing a verdict basis; set verdict_basis to explain the decision"
            )
        else:
            try:
                canonical_json(basis)
            except (TypeError, ValueError) as exc:
                raise SchemaError(f"verdict basis is not serialisable: {exc}") from exc
            basis_value = basis

        created = to_iso(self.clock.now())
        with self._tx() as conn:
            row = self._latest_row(conn, claim_id)
            if row is None:
                raise RecordNotFound(claim_id)
            if str(row["kind"]) != "claim":
                raise SchemaError(f"record {claim_id!r} is a {row['kind']}, not a claim")
            previous = self._record_from_row(row)
            if _status_for("claim", previous.body) == "retired":
                raise SchemaError(f"claim {claim_id!r} is retired and cannot be adjudicated")

            merged_evidence = list(previous.evidence)
            if evidence is not None:
                if isinstance(evidence, (str, bytes, bytearray)):
                    raise SchemaError("evidence is not a list; pass a list of artifact id strings")
                if not list(evidence):
                    raise SchemaError(
                        "adjudicate has no evidence; "
                        "cite at least one artifact id before recording a verdict"
                    )
                for item in evidence:
                    if not isinstance(item, str) or not item.strip():
                        raise SchemaError(
                            "evidence contains an empty or non-string entry; "
                            "use non-empty artifact id strings"
                        )
                    cleaned = item.strip()
                    if cleaned not in merged_evidence:
                        merged_evidence.append(cleaned)

            patch: dict[str, Any] = {
                "status": status,
                "verdict_basis": basis_value,
                "updated": created,
            }
            latest_hash = self._last_hash(conn)
            record = supersede_record(
                previous,
                body=patch,
                evidence=merged_evidence,
                scope=scope,
                created=created,
                prev_hash=latest_hash,
                clock=self.clock,
            )
            self._insert(conn, record, status)
            return record.to_dict()

    def forget(
        self,
        record_id: str,
        reason: str,
        *,
        evidence: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Mark a record retired without deleting any version."""
        if not isinstance(reason, str) or not reason.strip():
            raise SchemaError(
                "forget is missing a reason; explain why the record is being forgotten"
            )
        created = to_iso(self.clock.now())
        with self._tx() as conn:
            row = self._latest_row(conn, record_id)
            if row is None:
                raise RecordNotFound(record_id)
            previous = self._record_from_row(row)
            if _status_for(previous.kind, previous.body) == "retired":
                return previous.to_dict()

            merged_evidence = list(previous.evidence)
            if evidence is not None:
                if isinstance(evidence, (str, bytes, bytearray)):
                    raise SchemaError("evidence is not a list; pass a list of artifact id strings")
                if not list(evidence):
                    raise SchemaError(
                        "forget has no evidence; cite the artifacts that justify forgetting"
                    )
                for item in evidence:
                    if not isinstance(item, str) or not item.strip():
                        raise SchemaError(
                            "evidence contains an empty or non-string entry; "
                            "use non-empty artifact id strings"
                        )
                    cleaned = item.strip()
                    if cleaned not in merged_evidence:
                        merged_evidence.append(cleaned)

            latest_hash = self._last_hash(conn)
            record = supersede_record(
                previous,
                body={
                    "status": "retired",
                    "retired_reason": reason.strip(),
                    "retired_at": created,
                    "updated": created,
                },
                evidence=merged_evidence,
                created=created,
                prev_hash=latest_hash,
                clock=self.clock,
            )
            self._insert(conn, record, "retired")
            return record.to_dict()

    def verify(self) -> ChainCheck:
        """Verify the hash chain stored in ``memory.db``."""
        if not self.db_path.exists():
            return ChainCheck(ok=True, count=0)
        with self._read() as conn:
            rows = conn.execute(
                "SELECT seq, id, record, hash, prev_hash FROM records ORDER BY seq ASC"
            ).fetchall()
        records: list[Record] = []
        for index, row in enumerate(rows):
            try:
                record = self._record_from_row(row)
            except (MemoryStoreError, SchemaError, ValueError) as exc:
                return ChainCheck(
                    ok=False,
                    count=len(records),
                    head=records[-1].hash if records else None,
                    error=f"malformed record at position {index}: {exc}",
                    index=index,
                    record_id=str(row["id"]) if row["id"] is not None else None,
                )
            if str(row["hash"]) != record.hash:
                return ChainCheck(
                    ok=False,
                    count=len(records),
                    head=records[-1].hash if records else None,
                    error=f"stored hash column disagrees with envelope for {record.id!r}",
                    index=index,
                    record_id=record.id,
                )
            if (row["prev_hash"] is None) != (record.prev_hash is None) or (
                row["prev_hash"] is not None and str(row["prev_hash"]) != record.prev_hash
            ):
                return ChainCheck(
                    ok=False,
                    count=len(records),
                    head=records[-1].hash if records else None,
                    error=f"stored prev_hash column disagrees with envelope for {record.id!r}",
                    index=index,
                    record_id=record.id,
                )
            records.append(record)
        return verify_chain(records)


# Module-level conveniences for the CLI/toolbox.
def remember(
    root: str | Path,
    kind: str,
    body: Mapping[str, Any] | None = None,
    evidence: Sequence[str] | None = None,
    *,
    clock: Clock | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return MemoryRegister(root, clock=clock).remember(kind, body, evidence, **kwargs)


def recall(
    root: str | Path,
    query: str = "",
    *,
    clock: Clock | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return MemoryRegister(root, clock=clock).recall(query, **kwargs)


def adjudicate(
    root: str | Path,
    claim_id: str,
    status: str,
    basis: Any,
    evidence: Sequence[str] | None = None,
    *,
    clock: Clock | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return MemoryRegister(root, clock=clock).adjudicate(claim_id, status, basis, evidence, **kwargs)


def forget(
    root: str | Path,
    record_id: str,
    reason: str,
    *,
    clock: Clock | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return MemoryRegister(root, clock=clock).forget(record_id, reason, **kwargs)


def verify(root: str | Path = ".", *, db_path: str | Path | None = None) -> ChainCheck:
    """Verify the hash chain for a project root (``upwell records verify``)."""
    path = _resolve_db_path(root, db_path)
    if not path.exists():
        return ChainCheck(ok=True, count=0)
    base = root if isinstance(root, Path) else Path(root)
    return MemoryRegister(base, db_path=path).verify()
