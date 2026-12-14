"""Error types: one base class, and an optional-dependency error that names the extra."""

from __future__ import annotations

import pytest

from upwell.domain.core.errors import OptionalDependencyError, UpwellError


def test_optional_dependency_error_names_module_and_extra() -> None:
    exc = OptionalDependencyError("pandas", extra="data")
    message = str(exc)
    assert "pandas" in message
    assert "upwell[data]" in message


def test_optional_dependency_error_is_an_upwell_error() -> None:
    assert issubclass(OptionalDependencyError, UpwellError)


def test_optional_dependency_error_keeps_attributes() -> None:
    exc = OptionalDependencyError("pyarrow.parquet", extra="data")
    assert exc.module == "pyarrow.parquet"
    assert exc.extra == "data"


def test_look_ahead_error_is_an_upwell_error() -> None:
    from upwell.domain.core.errors import LookAheadError

    assert issubclass(LookAheadError, UpwellError)


def test_raises_catchably() -> None:
    with pytest.raises(UpwellError):
        raise OptionalDependencyError("x", extra="data")
