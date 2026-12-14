"""``python -m upwell`` — same entry point as the ``upwell`` console script."""

from __future__ import annotations

import sys

from upwell.cli import main

if __name__ == "__main__":
    sys.exit(main())
