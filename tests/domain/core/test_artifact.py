"""Artifacts are handles: bytes on disk, metadata in memory, one hash over the bytes."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.errors import ArtifactNotFound
from upwell.domain.core.hashing import canonical_json, sha256_bytes


def make_store(tmp_path, run_id: str = "run_91ab") -> ArtifactStore:
    return ArtifactStore(run_id, root=tmp_path)


def test_write_bytes_hashes_the_stored_bytes(tmp_path) -> None:
    art = make_store(tmp_path).write_bytes(b"abc", kind="blob", name="thing")
    assert art.kind == "blob"
    assert art.schema == "upwell.artifact.v1"
    assert art.sha256 == sha256_bytes(b"abc")
    assert art.bytes == 3
    assert art.run_id == "run_91ab"
    assert art.path == "runs/run_91ab/artifacts/thing.bin"
    assert (tmp_path / art.path).read_bytes() == b"abc"
    assert art.created_at.endswith("Z")


def test_write_json_is_canonical(tmp_path) -> None:
    store = make_store(tmp_path)
    first = store.write_json({"b": 1, "a": 2}, name="meta")
    second = store.write_json({"a": 2, "b": 1}, name="meta2")
    assert first.sha256 == second.sha256
    assert (tmp_path / first.path).read_bytes() == canonical_json({"a": 2, "b": 1})


def test_get_round_trips_through_a_new_store_instance(tmp_path) -> None:
    store = make_store(tmp_path)
    art = store.write_bytes(b"abc", kind="blob", name="thing")
    reloaded = make_store(tmp_path).get(art.id)
    assert reloaded == art


def test_missing_artifact_raises(tmp_path) -> None:
    with pytest.raises(ArtifactNotFound):
        make_store(tmp_path).get("art_nope")


def test_name_collision_gets_a_suffix(tmp_path) -> None:
    store = make_store(tmp_path)
    first = store.write_bytes(b"a", name="thing")
    second = store.write_bytes(b"b", name="thing")
    assert first.path != second.path
    assert second.path.endswith("-1.bin")


def test_unsafe_names_stay_inside_the_artifact_dir(tmp_path) -> None:
    art = make_store(tmp_path).write_bytes(b"x", name="../../evil")
    assert art.path.startswith("runs/run_91ab/artifacts/")
    assert ".." not in art.path


def test_provenance_and_as_of_are_recorded(tmp_path) -> None:
    at = datetime(2026, 12, 13, 4, 42, 11, tzinfo=UTC)
    art = make_store(tmp_path).write_bytes(
        b"x",
        kind="table",
        name="bars_1d",
        as_of=at,
        rows=10,
        columns=["ts", "close"],
        provenance=Provenance(tool="bars", args={"symbols": ["BTC-USD"]}, data_hash="d1"),
    )
    assert art.as_of == "2026-12-13T04:42:11.000000Z"
    assert art.rows == 10
    assert art.columns == ["ts", "close"]
    assert art.provenance.tool == "bars"
    assert art.provenance.data_hash == "d1"


def test_artifact_dict_round_trip(tmp_path) -> None:
    art = make_store(tmp_path).write_bytes(b"x", kind="blob", name="thing")
    assert Artifact.from_dict(art.to_dict()) == art


def test_read_helpers(tmp_path) -> None:
    store = make_store(tmp_path)
    text = store.write_text("hello", name="notes")
    assert store.read_text(text.id) == "hello"
    payload = store.write_json({"a": 1}, name="meta")
    assert store.read_json(payload.id) == {"a": 1}


def test_default_suffixes_follow_kind(tmp_path) -> None:
    store = make_store(tmp_path)
    assert store.write_bytes(b"x", kind="table", name="t").path.endswith(".parquet")
    assert store.write_bytes(b"x", kind="series", name="s").path.endswith(".json")
    assert store.write_bytes(b"x", kind="text", name="t").path.endswith(".txt")
