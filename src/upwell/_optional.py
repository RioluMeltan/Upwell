"""Lazy access to optional extras: import the module, not the world.

Heavy dependencies are imported inside the function that needs them. This
helper turns ``ModuleNotFoundError`` into an error that names the extra:

    pa = require("pyarrow", extra="data")        # a few MB of arrow, not all of pandas
    pq = require("pyarrow.parquet", extra="data")

It imports only the submodule named, never the top-level package's full API.
"""

from __future__ import annotations

import sys
from importlib import import_module
from types import ModuleType

from upwell.domain.core.errors import OptionalDependencyError

_MISSING = object()


def require(module: str, *, extra: str, hint: str | None = None) -> ModuleType:
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        # A module explicitly set to None in sys.modules is broken, not absent;
        # masking that with "install the extra" would hide the real bug.
        if sys.modules.get(module, _MISSING) is None:
            raise
        missing = exc.name or ""
        if missing == module or module.startswith(f"{missing}."):
            raise OptionalDependencyError(module, extra=extra, hint=hint) from exc
        raise


def available(module: str) -> bool:
    try:
        import_module(module)
    except ModuleNotFoundError:
        return False
    return True
