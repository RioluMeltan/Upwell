# Contributing to upwell

upwell is an MIT-licensed quant research harness. Contributions are welcome —
bug reports, deterministic checks, data sources, engines, estimators, skills and
docs. This guide covers setup, the rules that keep results trustworthy, and
what a pull request must contain.

## Development setup

Python 3.11–3.13 via `uv`:

```bash
uv sync --group dev --extra data --extra tui --extra agent --extra mcp
```

Core (`import upwell`) is stdlib-only. Everything heavy is an extra and must be
imported lazily at the point of use, never at module import time. `tests/`
mirrors `src/`; domain maths runs with no network, terminal or LLM, and the
agent graph runs against a scripted fake model.

## Test and lint

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run upwell demo          # offline, no keys, must stay green
```

Live Binance smoke tests are opt-in and skipped by default: set
`UPWELL_NETWORK=1` to run them. Never require the network in a default test.

## Architecture rules

These are invariants, not style preferences:

- **Domain is framework-free.** `src/upwell/domain/` is pure Python + stdlib
  unless a call actually needs an extra, and then imports it inside the
  function (`upwell._optional.require`) so missing extras name themselves.
  No terminal, HTTP, LLM or database framework code in the domain.
- **Tools return artifact handles, never DataFrames.** A tool result is an
  `Artifact`/handle (`id`, `kind`, `sha256`, `path`, `provenance`); payloads are
  fetched by id (`upwell artifact <id> --as table`). `DataView._checked`
  rejects anything that is not an `Artifact`.
- **Point-in-time only.** Every data read takes `as_of` and must fail closed:
  a read ending after `as_of` raises `LookAheadError`. No current-time or
  future peeking, and published text is filtered to `published_at <= as_of`.
  Never work around the guard.
- **One metrics implementation.** Sharpe, drawdown, turnover, deflation and
  other metrics live in one place (`upwell.domain.quant.metrics`). Engines,
  sweeps, walkforward and forecasts call it; do not copy formulas.
- **Feature order is load-bearing.** `fit` records a `FeatureContract` whose
  column order is part of the contract. `predict` must hard-fail with a
  contract error on a reordered or missing feature rather than silently
  re-aligning.
- **Results are reproducible.** Same inputs, same hashes. `upwell repro <run>`
  replays recorded steps and fails on any hash mismatch; a mismatch is a
  harness bug, not a strategy result.

## Adding a tool

A tool is wired in four places, all offline-testable:

1. **Spec** — add a `ToolSpec` to `TOOLS` in `src/upwell/mcp/registry.py`
   (name, description, group, handler name, `Param`s). One spec generates the
   CLI verb and documents the MCP tool.
2. **Handler** — add the matching method to `Toolbox` in
   `src/upwell/mcp/toolbox.py`. It returns artifact handles/dicts, opens or
   uses a run, and raises the deliberate `UpwellError` subclasses from
   `upwell.domain.core.errors`.
3. **MCP facade** — expose the tool in `src/upwell/mcp/app.py` (quant, data or
   knowledge server), calling the same `Toolbox` method so CLI, MCP and agent
   share one implementation.
4. **Tests** — add a minimal-argv entry in `tests/mcp/test_registry.py`,
   exercise the handler in `tests/mcp/test_toolbox.py`, and cover the domain
   logic under `tests/domain/`. Include a failure case (look-ahead, bad schema,
   missing extra) where relevant.

Tool outputs must remain JSON-serialisable and artifact-handle based.

## Plugins

Extend upwell without touching the core through the declared entry-point
groups in `pyproject.toml`:

- `upwell.sources` — a `MarketDataSource` (`bars`, `universe`, `calendar`)
- `upwell.engines` — an execution engine returning the canonical `Result`
- `upwell.estimators` — a model estimator with a stored feature contract

`examples/csv_source.py` is a working CSV source; `examples/README.md` explains
registration and the engine/estimator expectations. Keep plugin code stdlib +
lazy extras and never return raw DataFrames.

## First-run and corpus notes

- The first bare `upwell` in a terminal offers a setup wizard and stores
  choices in `~/.upwell/setup.json`. Rerun with `upwell setup`; skip with
  `UPWELL_SKIP_SETUP=1` or `upwell --no-setup`. Non-interactive runs and
  scripts never trigger it.
- The knowledge corpus and its index under `rag/` are **not** in git. Build
  them with `upwell install corpus --essential|--standard|--all` (runs
  `scripts/ingest_corpus.py`, then the offline hashing embedder;
  `--limit N`, `--no-embed`). Tests must not require a built corpus.
- Index only text that is free to redistribute. Anything citable-only stays
  `text_indexed: false` in `rag/citations.jsonl` and is returned as a
  reference, never as body text. Keep the licence audit in `rag/SOURCES.md`
  current.
- Do not commit `runs/`, `data/`, `rag/` corpora/indexes, `.venv/`, API keys
  or local config with secrets. Keys belong in env vars or the OS keyring.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/):
`type(scope): summary` in the imperative mood, e.g.
`feat(cli): add doctor command`, `fix(data): guard calendar reads past as_of`,
`docs(readme): document plugins`. Common types: `feat`, `fix`, `test`, `docs`,
`refactor`, `chore`, `ci`. Keep commits focused; explain *why* in the body when
the change is not obvious.

## Pull request checklist

- [ ] `uv run ruff check src tests` and `uv run ruff format --check src tests`
- [ ] `uv run mypy` clean
- [ ] `uv run pytest` passes (new behaviour has tests; network tests stay
      opt-in)
- [ ] `uv run upwell demo` still runs offline with no keys
- [ ] No new core dependency; any heavy import is lazy and names its extra
- [ ] Domain stays framework-free; tools return artifact handles, not DataFrames
- [ ] Point-in-time behaviour preserved (`as_of` guards, `LookAheadError`)
- [ ] Metrics not duplicated; feature contracts still fail closed
- [ ] Docs (`README.md`, `CONTRIBUTING.md`, examples) updated for user-facing
      changes
- [ ] No secrets, keys, `runs/`, `data/` or `rag/` artefacts committed

## Licence and disclaimer

By contributing you agree your work is released under the repository's MIT
Licence (`LICENSE`). Nothing in upwell is investment advice: it is research
software with no warranty and no claim of profitability; historical backtests
are hypothetical and trading decisions are the user's own risk.
