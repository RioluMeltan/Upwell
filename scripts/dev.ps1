param(
    [switch]$SkipSync
)

$ErrorActionPreference = "Stop"

if (-not $SkipSync) {
    uv sync --group dev --extra data --extra tui --extra agent --extra mcp
}

uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest
uv run upwell demo
