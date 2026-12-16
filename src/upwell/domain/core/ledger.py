"""The run ledger: append-only ``runs/ledger.jsonl`` plus a per-run manifest."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

from .clock import Clock, SystemClock, to_iso
from .errors import RunNotFound
from .fs import atomic_write_bytes
from .hashing import canonical_json
from .ids import new_run_id

RunStatus = Literal["running", "ok", "error", "aborted"]


@dataclass(frozen=True, slots=True)
class Run:
    run_id: str
    started_at: str
    status: RunStatus = "running"
    task: str | None = None
    finished_at: str | None = None
    agent: dict[str, Any] | None = None
    calls: int = 0
    artifacts: list[str] = field(default_factory=list)
    data_hashes: list[str] = field(default_factory=list)
    code_hashes: list[str] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})
    spend_usd: float = 0.0
    git: dict[str, Any] | None = None
    repro: dict[str, Any] | None = None
    kernel: str | None = None
    kernel_build_hash: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "agent": self.agent,
            "calls": self.calls,
            "artifacts": list(self.artifacts),
            "data_hashes": list(self.data_hashes),
            "code_hashes": list(self.code_hashes),
            "tokens": dict(self.tokens),
            "spend_usd": self.spend_usd,
            "git": self.git,
            "repro": self.repro,
            "kernel": self.kernel,
            "kernel_build_hash": self.kernel_build_hash,
            "steps": list(self.steps),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Run:
        return cls(
            run_id=str(data["run_id"]),
            task=data.get("task"),
            started_at=str(data["started_at"]),
            finished_at=data.get("finished_at"),
            status=cast(RunStatus, data.get("status", "running")),
            agent=data.get("agent"),
            calls=int(data.get("calls", 0)),
            artifacts=list(data.get("artifacts") or []),
            data_hashes=list(data.get("data_hashes") or []),
            code_hashes=list(data.get("code_hashes") or []),
            tokens=dict(data.get("tokens") or {"in": 0, "out": 0}),
            spend_usd=float(data.get("spend_usd", 0.0)),
            git=data.get("git"),
            repro=data.get("repro"),
            kernel=data.get("kernel"),
            kernel_build_hash=data.get("kernel_build_hash"),
            steps=list(data.get("steps") or []),
        )


class Ledger:
    """Append-only history. The last line for a run id wins; nothing is rewritten."""

    def __init__(self, root: str | Path = ".", *, clock: Clock | None = None) -> None:
        self.root = Path(root)
        self.clock = clock or SystemClock()
        self.runs_dir = self.root / "runs"
        self.path = self.runs_dir / "ledger.jsonl"

    def start(
        self,
        *,
        task: str | None = None,
        run_id: str | None = None,
        agent: dict[str, Any] | None = None,
    ) -> Run:
        identifier = run_id or new_run_id()
        run = Run(
            run_id=identifier,
            started_at=to_iso(self.clock.now()),
            task=task,
            agent=agent,
        )
        (self.runs_dir / identifier / "artifacts").mkdir(parents=True, exist_ok=True)
        self._append(run)
        return run

    def finish(
        self,
        run: Run,
        *,
        status: RunStatus = "ok",
        clock: Clock | None = None,
        **changes: Any,
    ) -> Run:
        finished = replace(
            run,
            status=status,
            finished_at=to_iso((clock or self.clock).now()),
            repro={
                "manifest": f"runs/{run.run_id}/manifest.json",
                "replayed_at": None,
                "match": None,
            },
            **changes,
        )
        self._write_manifest(finished)
        self._append(finished)
        return finished

    def _append(self, run: Run) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as handle:
            handle.write(canonical_json(run.to_dict()) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _write_manifest(self, run: Run) -> None:
        manifest = self.runs_dir / run.run_id / "manifest.json"
        atomic_write_bytes(manifest, canonical_json(run.to_dict()) + b"\n")

    def _iter(self) -> list[Run]:
        if not self.path.exists():
            return []
        runs: list[Run] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                runs.append(Run.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        return runs

    def get(self, run_id: str) -> Run:
        found: Run | None = None
        for run in self._iter():
            if run.run_id == run_id:
                found = run
        if found is None:
            raise RunNotFound(run_id)
        return found

    def list(self) -> list[Run]:
        latest: dict[str, Run] = {}
        for run in self._iter():
            latest[run.run_id] = run
        return list(latest.values())
