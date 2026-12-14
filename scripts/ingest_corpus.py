"""Compatibility wrapper: the pipeline lives in ``upwell.rag.ingest``."""

from __future__ import annotations

import sys

from upwell.rag.ingest import main

if __name__ == "__main__":
    sys.exit(main())
