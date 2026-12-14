"""Engines: one family, one ``Result``. No framework imports."""

from __future__ import annotations

from upwell.domain.core.result import Result

from .vector import vector_backtest

__all__ = ["Result", "vector_backtest"]
