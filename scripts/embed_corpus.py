"""Compatibility wrapper: the pipeline lives in ``upwell.rag.embed``."""

from __future__ import annotations

import sys

from upwell.rag.embed import main

if __name__ == "__main__":
    sys.exit(main())
