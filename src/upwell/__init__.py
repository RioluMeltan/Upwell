"""Upwell — a quant research harness for the terminal.

Nothing heavy is imported here. The core package is stdlib-only; optional
extras (``data``, ``tui``, ``agent``, ...) are imported lazily at the point of
use so that ``import upwell`` costs milliseconds with nothing installed.
"""

from __future__ import annotations

__version__ = "1.0.2"

__all__ = ["__version__"]
