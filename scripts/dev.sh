#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--skip-sync" ]]; then
  uv sync --group dev --extra data --extra tui --extra agent --extra mcp
fi

uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest
uv run upwell demo
