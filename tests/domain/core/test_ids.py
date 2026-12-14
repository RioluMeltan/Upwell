"""Ids are short, prefixed, and deterministic when entropy is injected."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from upwell.domain.core.ids import new_artifact_id, new_model_id, new_record_id, new_run_id

FIXED = datetime(2026, 12, 13, 4, 42, 11, tzinfo=UTC)


def test_artifact_id_shape() -> None:
    assert new_artifact_id(now=FIXED, entropy="9f31c0") == "art_20261213T044211_9f31c0"


def test_run_id_shape() -> None:
    assert new_run_id(entropy="91ab") == "run_91ab"


def test_record_and_model_prefixes() -> None:
    assert new_record_id(now=FIXED, entropy="abc123").startswith("rec_20261213T044211_")
    assert new_model_id(entropy="deadbeef") == "mdl_deadbeef"


def test_entropy_must_be_hex() -> None:
    with pytest.raises(ValueError):
        new_run_id(entropy="zzzz")


def test_entropy_must_be_at_least_four_hex_digits() -> None:
    with pytest.raises(ValueError):
        new_run_id(entropy="abc")


def test_default_entropy_is_random_hex() -> None:
    first, second = new_run_id(), new_run_id()
    assert first != second
    assert len(first) == len("run_") + 6
