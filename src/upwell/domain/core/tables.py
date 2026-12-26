"""Table payloads behind artifact handles. pyarrow is imported only when used."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from upwell._optional import require

from .artifact import Artifact, ArtifactStore, Provenance


def write_table_artifact(
    store: ArtifactStore,
    rows: Sequence[dict[str, Any]],
    *,
    name: str,
    as_of: str | None = None,
    provenance: Provenance | None = None,
    columns: Sequence[str] | None = None,
) -> Artifact:
    pyarrow = require("pyarrow", extra="data")
    parquet = require("pyarrow.parquet", extra="data")
    if rows:
        table = pyarrow.Table.from_pylist(list(rows))
    elif columns:
        table = pyarrow.table(
            {str(column): pyarrow.array([], type=pyarrow.string()) for column in columns}
        )
    else:
        table = pyarrow.Table.from_pylist([])
    sink = pyarrow.BufferOutputStream()
    parquet.write_table(table, sink)
    return store.write_bytes(
        sink.getvalue().to_pybytes(),
        kind="table",
        name=name,
        suffix=".parquet",
        as_of=as_of,
        rows=table.num_rows,
        columns=list(table.column_names),
        provenance=provenance,
    )


def read_table_rows(
    store: ArtifactStore,
    artifact_or_id: Artifact | str,
) -> list[dict[str, Any]]:
    pyarrow = require("pyarrow", extra="data")
    parquet = require("pyarrow.parquet", extra="data")
    artifact = artifact_or_id if isinstance(artifact_or_id, Artifact) else store.get(artifact_or_id)
    payload = store.read_bytes(artifact.id)
    table = parquet.read_table(pyarrow.BufferReader(payload), use_threads=False)
    return list(table.to_pylist())
