"""Canonical hashing: same numbers hash the same, regardless of key order."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from upwell.domain.core.hashing import canonical_json, hash_value, sha256_bytes, sha256_file

CST = timezone(timedelta(hours=8))


def test_canonical_json_sorts_keys_and_strips_whitespace() -> None:
    assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'


def test_key_order_does_not_change_the_hash() -> None:
    assert hash_value({"a": 1, "b": [1, 2]}) == hash_value({"b": [1, 2], "a": 1})


def test_datetime_is_normalised_to_utc() -> None:
    dt = datetime(2026, 12, 13, 12, 42, 11, 123456, tzinfo=CST)
    assert canonical_json({"t": dt}) == b'{"t":"2026-12-13T04:42:11.123456Z"}'


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone"):
        canonical_json({"t": datetime(2026, 1, 1)})


def test_nan_is_rejected() -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": math.nan})


def test_float_repr_is_stable() -> None:
    assert canonical_json({"x": 0.1}) == b'{"x":0.1}'


def test_hash_value_is_sha256_hex() -> None:
    digest = hash_value({"a": 1})
    assert len(digest) == 64
    int(digest, 16)


def test_sha256_file_hashes_stored_bytes(tmp_path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == sha256_bytes(b"abc")


def test_paths_and_dates_are_canonicalised() -> None:
    from datetime import date
    from pathlib import Path

    assert canonical_json({"p": Path("a/b"), "d": date(2026, 1, 2)}) == (
        b'{"d":"2026-01-02","p":"a/b"}'
    )
