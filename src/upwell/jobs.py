"""In-process deterministic job queue for long sweep/walkforward runs.

One daemon worker consumes submissions in FIFO order, off the caller's thread.
No external scheduler, database or framework: the queue is just an ordered map
plus a condition variable, so the CLI and TUI can share it.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from upwell.domain.core.clock import Clock, SystemClock

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]
TERMINAL_STATUSES: frozenset[str] = frozenset({"done", "failed", "cancelled"})


class JobError(Exception):
    """Base class for job queue failures."""


class JobNotFound(JobError):
    def __init__(self, job_id: str) -> None:
        super().__init__(f"job not found: {job_id}")
        self.job_id = job_id


class JobFailed(JobError):
    def __init__(self, job_id: str, error: str | None) -> None:
        super().__init__(f"job {job_id} failed: {error or 'unknown error'}")
        self.job_id = job_id
        self.error = error


class JobCancelled(JobError):
    def __init__(self, job_id: str) -> None:
        super().__init__(f"job {job_id} was cancelled")
        self.job_id = job_id


@dataclass(slots=True)
class Job:
    id: str
    name: str
    status: JobStatus
    fn: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    traceback: str | None = None
    cancel_requested: bool = False
    submitted_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None


class JobQueue:
    """Thread-safe, FIFO job runner backed by one worker thread."""

    def __init__(self, *, clock: Clock | None = None) -> None:
        self.clock = clock or SystemClock()
        self._condition = threading.Condition()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._pending: deque[str] = deque()
        self._sequence = 0
        self._closed = False
        self._worker = threading.Thread(
            target=self._run,
            name="upwell-jobs",
            daemon=True,
        )
        self._worker.start()

    # ------------------------------------------------------------------ API

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        name: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Queue ``fn(*args, **kwargs)`` and return its deterministic job id."""
        if not callable(fn):
            raise TypeError("job is not callable; pass a function or callable object")
        with self._condition:
            if self._closed:
                raise RuntimeError(
                    "job queue is closed; create a new queue or submit before closing it"
                )
            self._sequence += 1
            job_id = f"job_{self._sequence:06d}"
            job = Job(
                id=job_id,
                name=name or getattr(fn, "__name__", "job"),
                status="queued",
                fn=fn,
                args=tuple(args),
                kwargs=dict(kwargs),
                submitted_at=self.clock.iso(),
            )
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._pending.append(job_id)
            self._condition.notify_all()
            return job_id

    def status(self, job_id: str) -> JobStatus:
        with self._condition:
            return self._require(job_id).status

    def error(self, job_id: str) -> str | None:
        with self._condition:
            return self._require(job_id).error

    def info(self, job_id: str) -> dict[str, Any]:
        with self._condition:
            job = self._require(job_id)
            return self._snapshot(job)

    def ids(self) -> list[str]:
        with self._condition:
            return list(self._order)

    def jobs(self) -> list[dict[str, Any]]:
        with self._condition:
            return [self._snapshot(self._jobs[job_id]) for job_id in self._order]

    def pending_ids(self) -> list[str]:
        with self._condition:
            return [job_id for job_id in self._order if self._jobs[job_id].status == "queued"]

    def wait(self, job_id: str, *, timeout: float | None = None) -> JobStatus:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            job = self._require(job_id)
            while job.status in {"queued", "running"}:
                if deadline is None:
                    self._condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")
                self._condition.wait(remaining)
            return job.status

    def result(self, job_id: str, *, timeout: float | None = None) -> Any:
        status = self.wait(job_id, timeout=timeout)
        with self._condition:
            job = self._require(job_id)
            if status == "failed":
                raise JobFailed(job.id, job.error)
            if status == "cancelled":
                raise JobCancelled(job.id)
            return job.result

    def cancel(self, job_id: str) -> bool:
        """Cancel a queued job, or flag a running one to finish as cancelled."""
        with self._condition:
            job = self._require(job_id)
            if job.status in TERMINAL_STATUSES:
                return False
            job.cancel_requested = True
            if job.status == "queued":
                job.status = "cancelled"
                job.error = "cancelled"
                job.finished_at = self.clock.iso()
            self._condition.notify_all()
            return True

    def clear(self) -> int:
        """Drop terminal jobs from the queue, preserving active jobs and order."""
        with self._condition:
            terminal = [
                job_id for job_id in self._order if self._jobs[job_id].status in TERMINAL_STATUSES
            ]
            for job_id in terminal:
                self._jobs.pop(job_id, None)
            self._order = [job_id for job_id in self._order if job_id in self._jobs]
            self._pending = deque(job_id for job_id in self._pending if job_id in self._jobs)
            return len(terminal)

    def shutdown(
        self,
        *,
        wait: bool = True,
        cancel_pending: bool = False,
        timeout: float | None = None,
    ) -> None:
        with self._condition:
            if cancel_pending:
                for job_id in list(self._pending):
                    job = self._jobs.get(job_id)
                    if job is not None and job.status == "queued":
                        job.status = "cancelled"
                        job.error = "cancelled"
                        job.finished_at = self.clock.iso()
                self._pending.clear()
            self._closed = True
            self._condition.notify_all()
        if wait and threading.current_thread() is not self._worker:
            self._worker.join(timeout=timeout)

    def __enter__(self) -> JobQueue:
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()

    def __len__(self) -> int:
        with self._condition:
            return len(self._order)

    # ------------------------------------------------------------------ worker

    def _require(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def _snapshot(self, job: Job) -> dict[str, Any]:
        return {
            "job_id": job.id,
            "id": job.id,
            "name": job.name,
            "status": job.status,
            "error": job.error,
            "traceback": job.traceback,
            "cancel_requested": job.cancel_requested,
            "submitted_at": job.submitted_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "result": job.result if job.status == "done" else None,
        }

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if not self._pending and self._closed:
                    return
                job_id = self._pending.popleft()
                job = self._jobs.get(job_id)
                if job is None:
                    continue
                if job.status != "queued":
                    continue
                if job.cancel_requested:
                    job.status = "cancelled"
                    job.error = "cancelled"
                    job.finished_at = self.clock.iso()
                    self._condition.notify_all()
                    continue
                job.status = "running"
                job.started_at = self.clock.iso()
                self._condition.notify_all()
            try:
                value = job.fn(*job.args, **job.kwargs)
            except Exception as exc:
                with self._condition:
                    if job.cancel_requested:
                        job.status = "cancelled"
                        job.error = "cancelled"
                        job.result = None
                    else:
                        job.status = "failed"
                        job.error = f"{type(exc).__name__}: {exc}"
                        job.traceback = traceback.format_exc()
                    job.finished_at = self.clock.iso()
                    self._condition.notify_all()
            else:
                with self._condition:
                    if job.cancel_requested:
                        job.status = "cancelled"
                        job.error = "cancelled"
                        job.result = None
                    else:
                        job.status = "done"
                        job.result = value
                        job.error = None
                    job.finished_at = self.clock.iso()
                    self._condition.notify_all()


__all__ = [
    "Job",
    "JobCancelled",
    "JobError",
    "JobFailed",
    "JobNotFound",
    "JobQueue",
    "JobStatus",
]
