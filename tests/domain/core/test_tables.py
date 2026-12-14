"""Table artifacts are parquet bytes behind an artifact handle, never raw rows."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("pyarrow")

from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.tables import read_table_rows, write_table_artifact


def test_round_trip_through_a_table_artifact(tmp_path) -> None:
    store = ArtifactStore("run_t", root=tmp_path)
    rows = [{"ts": "2024-01-01", "close": 1.0}, {"ts": "2024-01-02", "close": 2.0}]
    artifact = write_table_artifact(store, rows, name="bars")
    assert artifact.kind == "table"
    assert artifact.rows == 2
    assert artifact.columns == ["ts", "close"]
    assert read_table_rows(store, artifact) == rows


def test_importing_the_table_helper_does_not_import_pyarrow() -> None:
    code = (
        "import sys;"
        "import upwell.domain.core.tables;"
        "assert 'pyarrow' not in sys.modules, 'pyarrow imported eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
