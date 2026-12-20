"""The CLI is a console entry point from the first commit, even when it is thin."""

from __future__ import annotations

import subprocess
import sys


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "upwell", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_version_flag() -> None:
    result = run("--version")
    assert result.returncode == 0
    assert "Upwell 1.0.0" in result.stdout


def test_no_arguments_prints_usage() -> None:
    result = run()
    assert result.returncode == 0
    assert "usage: upwell" in result.stdout.lower()
