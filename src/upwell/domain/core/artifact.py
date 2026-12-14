"""Artifacts: the only thing a tool returns. Metadata in memory, bytes on disk."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast, get_args

from .clock import Clock, SystemClock, to_iso
from .errors import ArtifactNotFound, SchemaError
from .fs import atomic_write_bytes
from .hashing import canonical_json, sha256_bytes
from .ids import new_artifact_id

ArtifactKind = Literal["table", "series", "figure", "model", "text", "report", "blob"]

ARTIFACT_SCHEMA = "upwell.artifact.v1"

_KINDS: tuple[str, ...] = get_args(ArtifactKind)

_DEFAULT_SUFFIX: dict[str, str] = {
    "table": ".parquet",
    "series": ".json",
    "figure": ".svg",
    "model": ".bin",
    "text": ".txt",
    "report": ".json",
    "blob": ".bin",
}

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_SUFFIX = re.compile(r"^\.[A-Za-z0-9]+$")


def _safe_name(name: str) -> str:
    """Keep a name, drop any directory part, replace anything shell-hostile."""
    stem = Path(name.replace("\\", "/")).name
    cleaned = _UNSAFE.sub("-", stem).strip(".-")
    return cleaned or "artifact"


def _safe_suffix(suffix: str) -> str:
    value = suffix if suffix.startswith(".") else f".{suffix}"
    if not _SUFFIX.fullmatch(value):
        raise SchemaError(f"unsafe artifact suffix: {suffix!r}")
    return value.lower()


def _check_kind(kind: str) -> ArtifactKind:
    if kind not in _KINDS:
        raise SchemaError(f"unknown artifact kind {kind!r}; expected one of {_KINDS}")
    return cast(ArtifactKind, kind)


@dataclass(frozen=True, slots=True)
class Provenance:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    data_hash: str | None = None
    code_hash: str | None = None
    lib: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "args": dict(self.args),
            "data_hash": self.data_hash,
            "code_hash": self.code_hash,
            "lib": dict(self.lib),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Provenance:
        if not data:
            return cls(tool="unknown")
        return cls(
            tool=str(data.get("tool", "unknown")),
            args=dict(data.get("args") or {}),
            data_hash=data.get("data_hash"),
            code_hash=data.get("code_hash"),
            lib={str(k): str(v) for k, v in (data.get("lib") or {}).items()},
        )


@dataclass(frozen=True, slots=True)
class Artifact:
    id: str
    kind: ArtifactKind
    path: str
    sha256: str
    bytes: int
    run_id: str
    created_at: str
    schema: str = ARTIFACT_SCHEMA
    rows: int | None = None
    columns: list[str] | None = None
    as_of: str | None = None
    provenance: Provenance = field(default_factory=lambda: Provenance(tool="unknown"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "schema": self.schema,
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "rows": self.rows,
            "columns": list(self.columns) if self.columns is not None else None,
            "created_at": self.created_at,
            "run_id": self.run_id,
            "as_of": self.as_of,
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Artifact:
        try:
            return cls(
                id=str(data["id"]),
                kind=_check_kind(str(data["kind"])),
                schema=str(data.get("schema", ARTIFACT_SCHEMA)),
                path=str(data["path"]),
                sha256=str(data["sha256"]),
                bytes=int(data["bytes"]),
                rows=int(data["rows"]) if data.get("rows") is not None else None,
                columns=list(data["columns"]) if data.get("columns") is not None else None,
                created_at=str(data["created_at"]),
                run_id=str(data["run_id"]),
                as_of=str(data["as_of"]) if data.get("as_of") is not None else None,
                provenance=Provenance.from_dict(data.get("provenance")),
            )
        except KeyError as exc:
            raise SchemaError(f"artifact record missing {exc.args[0]!r}") from exc


class ArtifactStore:
    """A run's artifact directory, with an append-only index beside the payloads."""

    def __init__(
        self,
        run_id: str,
        root: str | Path = ".",
        *,
        clock: Clock | None = None,
    ) -> None:
        self.run_id = run_id
        self.root = Path(root)
        self.clock = clock or SystemClock()
        self.run_dir = self.root / "runs" / run_id
        self.artifacts_dir = self.run_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.artifacts_dir / "index.jsonl"
        self._index = self._load_index()

    def _load_index(self) -> dict[str, Artifact]:
        index: dict[str, Artifact] = {}
        if not self._index_path.exists():
            return index
        for line in self._index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                artifact = Artifact.from_dict(record)
            except (json.JSONDecodeError, SchemaError, TypeError, ValueError):
                continue
            index[artifact.id] = artifact
        return index

    def _append_index(self, artifact: Artifact) -> None:
        with self._index_path.open("ab") as handle:
            handle.write(canonical_json(artifact.to_dict()) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _unique_filename(self, name: str, suffix: str) -> str:
        stem = _safe_name(name)
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)] or "artifact"
        candidate = f"{stem}{suffix}"
        counter = 1
        while (self.artifacts_dir / candidate).exists():
            candidate = f"{stem}-{counter}{suffix}"
            counter += 1
        return candidate

    def write_bytes(
        self,
        payload: bytes | bytearray | memoryview,
        *,
        kind: str = "blob",
        name: str = "artifact",
        suffix: str | None = None,
        as_of: datetime | str | None = None,
        rows: int | None = None,
        columns: list[str] | None = None,
        provenance: Provenance | None = None,
    ) -> Artifact:
        checked_kind = _check_kind(kind)
        data = bytes(payload)
        filename = self._unique_filename(
            name, _safe_suffix(suffix or _DEFAULT_SUFFIX[checked_kind])
        )
        target = self.artifacts_dir / filename
        atomic_write_bytes(target, data)

        moment = self.clock.now()
        artifact = Artifact(
            id=new_artifact_id(now=moment),
            kind=checked_kind,
            path=target.resolve().relative_to(self.root.resolve()).as_posix(),
            sha256=sha256_bytes(data),
            bytes=len(data),
            created_at=to_iso(moment),
            run_id=self.run_id,
            rows=rows,
            columns=list(columns) if columns is not None else None,
            as_of=self._normalise_as_of(as_of),
            provenance=provenance or Provenance(tool="unknown"),
        )
        self._append_index(artifact)
        self._index[artifact.id] = artifact
        return artifact

    def write_json(
        self,
        value: Any,
        *,
        kind: str = "report",
        name: str = "artifact",
        **kwargs: Any,
    ) -> Artifact:
        return self.write_bytes(canonical_json(value), kind=kind, name=name, **kwargs)

    def write_text(
        self,
        text: str,
        *,
        kind: str = "text",
        name: str = "artifact",
        **kwargs: Any,
    ) -> Artifact:
        return self.write_bytes(text.encode("utf-8"), kind=kind, name=name, **kwargs)

    @staticmethod
    def _normalise_as_of(as_of: datetime | str | None) -> str | None:
        if as_of is None:
            return None
        if isinstance(as_of, datetime):
            return to_iso(as_of)
        return str(as_of)

    def get(self, artifact_id: str) -> Artifact:
        artifact = self._index.get(artifact_id)
        if artifact is None:
            self._index = self._load_index()
            artifact = self._index.get(artifact_id)
        if artifact is None:
            raise ArtifactNotFound(artifact_id)
        return artifact

    def path_of(self, artifact_or_id: Artifact | str) -> Path:
        artifact = (
            artifact_or_id if isinstance(artifact_or_id, Artifact) else self.get(artifact_or_id)
        )
        return self.root / artifact.path

    def read_bytes(self, artifact_id: str) -> bytes:
        return self.path_of(artifact_id).read_bytes()

    def read_text(self, artifact_id: str) -> str:
        return self.path_of(artifact_id).read_text(encoding="utf-8")

    def read_json(self, artifact_id: str) -> Any:
        return json.loads(self.read_text(artifact_id))

    def list(self) -> list[Artifact]:
        return list(self._index.values())
