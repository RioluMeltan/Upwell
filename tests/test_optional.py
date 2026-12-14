"""The lazy-import helper is how every optional extra is reached."""

from __future__ import annotations

import sys

import pytest

import upwell._optional as optional
from upwell.domain.core.errors import OptionalDependencyError


def test_require_returns_the_requested_module() -> None:
    assert optional.require("json", extra="data").__name__ == "json"


def test_missing_module_names_the_extra() -> None:
    with pytest.raises(OptionalDependencyError) as caught:
        optional.require("definitely_not_a_real_module_xyz", extra="data")
    assert "upwell[data]" in str(caught.value)


def test_a_broken_dependency_inside_a_module_is_not_masked(monkeypatch) -> None:
    """If the module exists but its own import is broken, surface the real error."""
    monkeypatch.setitem(sys.modules, "fake_optional_module", None)

    with pytest.raises(ImportError):
        optional.require("fake_optional_module", extra="data")


def test_available_reports_presence() -> None:
    assert optional.available("json") is True
    assert optional.available("definitely_not_a_real_module_xyz") is False
