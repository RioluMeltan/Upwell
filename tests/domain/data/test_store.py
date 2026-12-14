"""The parquet lake: cached-first, deduplicated by timestamp, partitioned by source."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("pyarrow")

from upwell.domain.data.store import LakeStore

BTC = "cx_binance_BTC-USDT"


def rows(*pairs: tuple[str, float]) -> list[dict]:
    return [{"ts": ts, "close": close} for ts, close in pairs]


def put(lake: LakeStore, data: list[dict]) -> None:
    lake.put(
        data,
        instrument_id=BTC,
        asset_class="crypto",
        venue="binance",
        freq="1d",
    )


def read(lake: LakeStore):
    return lake.read(BTC, asset_class="crypto", venue="binance", freq="1d")


def test_put_and_read_round_trip(tmp_path) -> None:
    lake = LakeStore(tmp_path)
    put(lake, rows(("2024-01-01", 1.0), ("2024-01-02", 2.0)))
    table = read(lake)
    assert table is not None
    assert table.to_pylist() == rows(("2024-01-01", 1.0), ("2024-01-02", 2.0))


def test_a_second_write_dedupes_by_ts_keeping_the_latest(tmp_path) -> None:
    lake = LakeStore(tmp_path)
    put(lake, rows(("2024-01-01", 1.0), ("2024-01-02", 2.0)))
    put(lake, rows(("2024-01-02", 9.0), ("2024-01-03", 3.0)))
    table = read(lake)
    assert table is not None
    assert table.to_pylist() == rows(("2024-01-01", 1.0), ("2024-01-02", 9.0), ("2024-01-03", 3.0))


def test_missing_partition_reads_as_none(tmp_path) -> None:
    assert read(LakeStore(tmp_path)) is None


def test_has_reports_presence(tmp_path) -> None:
    lake = LakeStore(tmp_path)
    assert lake.has(BTC, asset_class="crypto", venue="binance", freq="1d") is False
    put(lake, rows(("2024-01-01", 1.0)))
    assert lake.has(BTC, asset_class="crypto", venue="binance", freq="1d") is True


def test_coverage_reports_the_stored_window(tmp_path) -> None:
    lake = LakeStore(tmp_path)
    assert lake.coverage(BTC, asset_class="crypto", venue="binance", freq="1d") is None
    put(lake, rows(("2024-01-01", 1.0), ("2024-01-03", 3.0)))
    assert lake.coverage(BTC, asset_class="crypto", venue="binance", freq="1d") == (
        "2024-01-01",
        "2024-01-03",
    )


def test_the_lake_is_partitioned_by_asset_class_venue_and_freq(tmp_path) -> None:
    lake = LakeStore(tmp_path)
    path = lake.put(
        rows(("2024-01-01", 1.0)),
        instrument_id=BTC,
        asset_class="crypto",
        venue="binance",
        freq="1d",
    )
    text = path.as_posix()
    assert "asset_class=crypto" in text
    assert "venue=binance" in text
    assert "freq=1d" in text
    assert path.name == f"{BTC}.parquet"


def test_importing_the_lake_does_not_import_pyarrow() -> None:
    code = (
        "import sys;"
        "import upwell.domain.data.store;"
        "assert 'pyarrow' not in sys.modules, 'pyarrow imported eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
