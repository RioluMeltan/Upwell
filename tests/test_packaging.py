"""Packaging invariants: import cost and version surface."""

from __future__ import annotations

import subprocess
import sys

import upwell


def test_version_is_exposed() -> None:
    assert upwell.__version__ == "1.0.0"


def test_importing_core_pulls_in_no_heavy_frameworks() -> None:
    """Core is stdlib-only: importing it must not drag in optional extras."""
    code = (
        "import sys;"
        "import upwell.domain.core.artifact;"
        "import upwell.domain.core.hashing;"
        "heavy = ['pandas','numpy','pyarrow','textual','langgraph','fastmcp','openai'];"
        "loaded = [name for name in heavy if name in sys.modules];"
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
