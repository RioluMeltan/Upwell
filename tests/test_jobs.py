"""In-process job queue: off-thread, FIFO, explicit statuses and errors."""

from __future__ import annotations

import threading

import pytest

from upwell.jobs import JobCancelled, JobFailed, JobNotFound, JobQueue


def test_jobs_run_off_caller_thread_in_submission_order() -> None:
    caller = threading.get_ident()
    seen_threads: list[int] = []
    execution_order: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def first() -> str:
        seen_threads.append(threading.get_ident())
        execution_order.append("first")
        started.set()
        assert release.wait(timeout=5)
        return "one"

    def second() -> str:
        seen_threads.append(threading.get_ident())
        execution_order.append("second")
        return "two"

    with JobQueue() as queue:
        first_id = queue.submit(first, name="first")
        second_id = queue.submit(second, name="second")
        assert queue.ids() == [first_id, second_id]
        assert first_id == "job_000001"
        assert second_id == "job_000002"
        assert started.wait(timeout=5)
        assert queue.status(first_id) == "running"
        assert queue.status(second_id) == "queued"
        release.set()
        assert queue.result(first_id, timeout=5) == "one"
        assert queue.result(second_id, timeout=5) == "two"
        assert queue.status(first_id) == "done"
        assert queue.status(second_id) == "done"
        assert execution_order == ["first", "second"]
        assert all(thread_id != caller for thread_id in seen_threads)
        assert queue.info(second_id)["result"] == "two"
        assert queue.error(first_id) is None
        assert queue.jobs()[0]["name"] == "first"


def test_failed_job_exposes_error_and_later_jobs_still_run() -> None:
    queue = JobQueue()
    try:
        bad_id = queue.submit(lambda: 1 / 0, name="bad")
        assert queue.wait(bad_id, timeout=5) == "failed"
        error = queue.error(bad_id)
        assert error is not None
        assert "ZeroDivisionError" in error
        with pytest.raises(JobFailed, match="ZeroDivisionError"):
            queue.result(bad_id)
        assert queue.info(bad_id)["traceback"]

        good_id = queue.submit(lambda value: value + 1, 41)
        assert queue.result(good_id, timeout=5) == 42
        assert queue.status(good_id) == "done"
    finally:
        queue.shutdown()


def test_cancel_queued_job_and_clear_terminal_jobs() -> None:
    queue = JobQueue()
    try:
        started = threading.Event()
        release = threading.Event()

        def blocking() -> str:
            started.set()
            assert release.wait(timeout=5)
            return "done"

        first_id = queue.submit(blocking)
        second_id = queue.submit(lambda: "never")
        assert started.wait(timeout=5)
        assert queue.cancel(second_id) is True
        assert queue.cancel(second_id) is False
        assert queue.status(second_id) == "cancelled"
        with pytest.raises(JobCancelled):
            queue.result(second_id)
        release.set()
        assert queue.result(first_id, timeout=5) == "done"

        removed = queue.clear()
        assert removed == 2
        assert queue.ids() == []
        assert queue.jobs() == []
        with pytest.raises(JobNotFound):
            queue.status(first_id)
    finally:
        queue.shutdown()


def test_cancel_running_job_finishes_as_cancelled() -> None:
    queue = JobQueue()
    try:
        started = threading.Event()
        release = threading.Event()

        def blocking() -> str:
            started.set()
            assert release.wait(timeout=5)
            return "ignored"

        job_id = queue.submit(blocking)
        assert started.wait(timeout=5)
        assert queue.status(job_id) == "running"
        assert queue.cancel(job_id) is True
        release.set()
        assert queue.wait(job_id, timeout=5) == "cancelled"
        with pytest.raises(JobCancelled):
            queue.result(job_id)
        assert queue.info(job_id)["cancel_requested"] is True
    finally:
        queue.shutdown()


def test_shutdown_cancel_pending_marks_queued_jobs_cancelled() -> None:
    queue = JobQueue()
    started = threading.Event()
    release = threading.Event()

    def blocking() -> str:
        started.set()
        assert release.wait(timeout=5)
        return "done"

    first_id = queue.submit(blocking)
    second_id = queue.submit(lambda: "queued")
    assert started.wait(timeout=5)
    queue.shutdown(wait=False, cancel_pending=True)
    assert queue.status(second_id) == "cancelled"
    release.set()
    assert queue.wait(first_id, timeout=5) == "done"
    queue.shutdown()
