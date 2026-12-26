"""The parquet lake: cached-first, partitioned by source, deduplicated by timestamp.

pyarrow is imported inside the methods through ``require``: importing this
module costs nothing, and a core-only install can still import the domain.
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from upwell._optional import require

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe(value: object) -> str:
    return _UNSAFE.sub("_", str(value))


def _as_value(asset_class: object) -> str:
    return str(getattr(asset_class, "value", asset_class))


class LakeStore:
    """One parquet file per instrument, source partition and frequency."""

    def __init__(self, root: str | Path = "data") -> None:
        self.root = Path(root) / "bars"

    @staticmethod
    def _arrow() -> tuple[Any, Any]:
        pyarrow = require("pyarrow", extra="data")
        parquet = require("pyarrow.parquet", extra="data")
        return pyarrow, parquet

    def _path(self, instrument_id: str, asset_class: object, venue: str, freq: str) -> Path:
        return (
            self.root
            / f"asset_class={_safe(_as_value(asset_class))}"
            / f"venue={_safe(venue)}"
            / f"freq={_safe(freq)}"
            / f"{_safe(instrument_id)}.parquet"
        )

    def has(self, instrument_id: str, *, asset_class: object, venue: str, freq: str = "1d") -> bool:
        return self._path(instrument_id, asset_class, venue, freq).exists()

    def put(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        instrument_id: str,
        asset_class: object,
        venue: str,
        freq: str = "1d",
    ) -> Path:
        if not rows:
            raise ValueError("lake store received no rows; pass at least one row to store")
        path = self._path(instrument_id, asset_class, venue, freq)
        pyarrow, parquet = self._arrow()

        incoming = pyarrow.Table.from_pylist(list(rows))
        if path.exists():
            existing = parquet.read_table(path, use_threads=False)
            table = pyarrow.concat_tables([existing, incoming], promote_options="default")
        else:
            table = incoming

        records = table.to_pylist()
        deduplicated: dict[Any, dict[str, Any]] = {}
        for record in records:
            if "ts" not in record:
                raise ValueError(
                    "bars row is missing the 'ts' column; include a timestamp for every row"
                )
            deduplicated[record["ts"]] = record
        ordered = [deduplicated[key] for key in sorted(deduplicated, key=_sort_key)]
        table = pyarrow.Table.from_pylist(ordered)

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".parquet")
        os.close(fd)
        try:
            parquet.write_table(table, temporary)
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise
        return path

    def read(
        self,
        instrument_id: str,
        *,
        asset_class: object,
        venue: str,
        freq: str = "1d",
    ) -> Any | None:
        path = self._path(instrument_id, asset_class, venue, freq)
        if not path.exists():
            return None
        _, parquet = self._arrow()
        return parquet.read_table(path, use_threads=False)

    def coverage(
        self,
        instrument_id: str,
        *,
        asset_class: object,
        venue: str,
        freq: str = "1d",
    ) -> tuple[str, str] | None:
        table = self.read(instrument_id, asset_class=asset_class, venue=venue, freq=freq)
        if table is None:
            return None
        values = table.column("ts").to_pylist()
        if not values:
            return None
        return (_iso(min(values, key=_sort_key)), _iso(max(values, key=_sort_key)))


def _sort_key(value: Any) -> str:
    return _iso(value)


def _iso(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)
