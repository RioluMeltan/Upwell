# Upwell

A quant research harness for the terminal. The agent writes and runs code against
point-in-time data and returns artifacts that can be re-run and diffed — rather
than asking a bag of vendor tools for opinions.

MIT. `uv`-installable. No account, no telemetry.

**Status:** 1.0.1. Phases 1-4 ship: substrate + demo + CLI/TUI + agent graph, honest evaluation
(sweep, walkforward, event engine, leakage probes, null models, limits), text
(news/web/social, sentiment with publication lag, cited knowledge retrieval), and the harness
layer (records, memory register, adversarial panel, flows, skills runtime, telemetry, paper
broker, factor/portfolio/risk tools). Also shipped: the non-model access registry
(`upwell credentials`, Settings -> Access), `macro` (FRED/ALFRED) and `filings` (SEC EDGAR),
and the optional compiled rolling kernel (`upwell[kernels]`).

## Quickstart (offline, no keys)

```bash
uv tool install "upwell[data,tui]"
upwell demo
upwell repro <run_id>       # re-runs the demo and compares every hash
upwell tui                  # plate, 2×2 agent grid, Backtest/Sweep/Runs/Config
```

`upwell demo` runs an equity and a crypto momentum backtest on the bundled
fixture. The equity curve annualises on 252, crypto on 365, and both come out of
the same code path. Nothing touches the network.

## Install matrix

```bash
uv tool install upwell             # core: stdlib only, CLI verbs
uv tool install "upwell[data]"     # demo, parquet lake, live HTTP data
uv tool install "upwell[tui]"      # Textual interface
uv tool install "upwell[agent]"    # LangGraph + OpenAI-compatible models + keyring
uv tool install "upwell[kernels]"  # optional compiled rolling-kernel wheel
uv tool install "upwell[all]"
```

Core has no dependencies. Heavy work is imported lazily at the point of use, so
`import upwell` stays cheap and missing extras name themselves:

```
upwell: 'pyarrow' is required for this call but is not installed.
Install it with `pip install "upwell[data]"`.
```

## CLI

```bash
upwell bars --symbols SPY --start 2024-01-01 --end 2024-12-31 --as-of 2024-12-31
upwell calendar --venue us --start 2024-01-01 --end 2024-12-31
upwell backtest --data <artifact_id> --params '{"lookback": 20}'
upwell sweep --data <artifact_id> --params '{"lookback": [10, 20, 40]}'
upwell artifact <artifact_id> --as table
upwell exec --code "print(6*7)"
upwell config explain costs.spread_bps
upwell config set model.provider ollama
upwell models list
upwell sources list
upwell credentials list
upwell macro --series-ids DGS10 --as-of 2024-12-31
upwell filings AAPL --as-of 2024-12-31
upwell bench
upwell agent --as-of 2024-12-31 "compare momentum on SPY and BTC"
```

Every tool returns an **artifact handle**, never inline data:

```json
{"id": "art_...", "kind": "table", "rows": 1509, "sha256": "...",
 "path": "runs/run_.../artifacts/bars_1d.parquet",
 "provenance": {"tool": "bars", "args": {...}, "data_hash": "..."}}
```

`upwell repro <run>` replays the recorded steps and fails if any artifact hash
differs. A mismatch is a harness bug, not a strategy result.

## Doctor

```bash
upwell doctor          # human-readable checks
upwell doctor --json   # machine-readable report for scripts and bug reports
```

`upwell doctor` checks the Python version, installed extras, resolved config,
selected model and key availability, knowledge corpus, and whether the offline
demo can run. Missing optional pieces are reported with the exact install
command.

## Data

| Source | Asset class | Key | Notes |
|---|---|---|---|
| `demo` | equity + crypto | none | bundled fixture, offline |
| `binance` | crypto | none | public market data, `BTCUSDT` style pairs |
| `fred` | macro | `FRED_API_KEY` | FRED/ALFRED vintage-aware series |
| `edgar` | filings | `SEC_USER_AGENT` | SEC submissions, acceptance-datetime aware |
| Alpaca | equity | free key | credential entry exists in Settings -> Access; adapter not yet shipped |

Use `--feed binance` (or `data.feed = "binance"` / `UPWELL_FEED=binance`) for
live crypto. Reads are cached in `data/bars/` and served from the lake on the
second request. All reads require `as_of`; a read that ends after it raises
`LookAheadError`.

## Models

`upwell/agent/providers.py` ships OpenAI, DeepSeek, Groq, Mistral, OpenRouter,
Together, Ollama, LM Studio and a **custom** OpenAI-compatible endpoint. Settings
live in `upwell.toml`; keys come from an env var or the OS keyring, never the
file.

```toml
[model]
provider = "openai"
name = "gpt-4o-mini"
base_url = ""
api_key_env = "OPENAI_API_KEY"
temperature = 0.2
max_tokens = 1200
```

Change it in the TUI (`7` → Models) or with `upwell config set`. A local
Ollama/LM Studio endpoint needs no key. `upwell models list` shows every preset
and where the current key came from.

## TUI

`upwell tui` — fixed branding plate with the animated castle, one-line status
strips, a 2×2 delegation grid, and workspaces:

- `1`–`9`, `0` — the ten workspaces: grid, research, data, backtest, sweep, models, runs,
  config, claims, stats, flows
- `Esc` back - `q` quit - `Tab` to Ask Upwell (Grid workspace only)

Every number is a door: run ids, artifact hashes and the call that produced them
are one keypress apart.

## Sweep and deflation

`upwell sweep` records every trial, writes the trials table, and reports the
winner deflated for the whole grid (`n_trials` is in the result). A 3.1 Sharpe
that was the best of 400 is not a 3.1 Sharpe.

Every backtest also carries null models (buy-and-hold, lagged signal, shuffled
entry). `upwell walkforward` re-optimises per window and stitches one
out-of-sample curve. `upwell leakage_check` runs the future-read and clean-run
probes; the event engine refuses a strategy that tries to read past `as_of`.
`upwell limits` and `upwell bench` report the measured floor and the refusals.

## First run

The first time you run bare `upwell` in a terminal, a setup wizard asks what to
install, offers to run the exact `uv tool install "upwell[...]"` command, can
install an essential/standard/all corpus, and can copy the bundled skills into
the project's `.upwell/skills/` directory. It records the choices in
`~/.upwell/setup.json`; rerun it with `upwell setup`, or skip it with
`UPWELL_SKIP_SETUP=1` / `upwell --no-setup`. Non-interactive runs and scripts
never trigger it.

## Install profiles

```bash
upwell install skills               # bundled skills into .upwell/skills/ (also --user, --force)
upwell install corpus --essential   # statsmodels + NIST: the core maths/stats set
upwell install corpus --standard    # + scikit-learn user guide
upwell install corpus --all         # + SEC EDGAR access docs
upwell install corpus --source nist --source statsmodels   # custom set
```

The installer runs `scripts/ingest_corpus.py` and then the hashing embedder; the
corpus and index stay out of git. `--no-embed` skips vectorisation, `--limit N`
caps documents per source.

## Text and knowledge

```bash
upwell news --query "SPY earnings" --limit 20
upwell web_fetch --url https://example.com
upwell social --query SPY --sites reddit bluesky
upwell sentiment --items <news_artifact_id> --as-of 2024-12-31T23:59:59Z
upwell backtest --data <bars_id> --strategy news_signal \
  --params '{"scores": "<sentiment_id>", "lag_sessions": 1}'
upwell knowledge --query "robust standard errors"
```

News, web and social items are timestamped (undated items are dropped).
Sentiment is batched and filtered to `published_at <= as_of`; the default
`lexicon` model is offline, `finbert` is optional via the `[sentiment]` extra.
The `news_signal` backtest takes an explicit publication lag, so the honest and
misaligned runs can be reported side by side.

`knowledge` retrieves from the corpus under `rag/` with hybrid hashing + BM25
scoring, cites `[source §section]`, caps `k` at 10, and never returns text for
sources marked `text_indexed: false` (they are returned only as references).
Build the corpus with the install profiles above; the corpus and index stay out
of git.

## Models

```bash
upwell fit --data <bars_id> --features open high low volume --target close
upwell predict --model-id <mdl_id> --data <bars_id>
upwell forecast --data <bars_id> --horizon 20
```

`fit` records a feature contract whose **column order is load-bearing**.
`predict` validates the incoming artifact against it and raises a contract error
on a reorder or a missing feature instead of returning confident wrong numbers.
`forecast` returns the one `upwell.forecast.v1` envelope with rolling-origin
metrics and 0.1/0.5/0.9 quantiles. Workspace `5` shows the model registry.

## Skills and knowledge

Eight skills ship in `skills/`, each a judgement procedure rather than advice: `split-hygiene`,
`leakage-audit`, `multiple-testing`, `text-signal-lag`, `research-memory`,
`consequential-decision`, `research-feasibility`, and `compiled-kernels`. Only `name` +
`description` are loaded by default (~25 tokens each); the body loads on match, and `gates` are
copied into the run manifest so a result that skipped one is visibly incomplete.

Install the bundled skills into the current project with `upwell install skills` (written to
`.upwell/skills/`), or anywhere for your user with `upwell install skills --user` (written to
`~/.config/upwell/skills/`). Pass skill names to install only a subset, or `--force` to replace an
existing copy. From a source checkout, the repository `skills/` directory is also discovered
directly.

Everything that is a deterministic check is **not** a skill - it belongs in a schema or a tool
default.

The knowledge corpus holds only text that is free to redistribute: statsmodels docs, scikit-learn
docs, NIST e-Handbook sections, SEC EDGAR documentation. Everything else — FRED methodology, factor
metadata, exchange API docs — is citable but never indexed (`rag/citations.jsonl`,
`text_indexed: false`). Licence audit in `rag/SOURCES.md`.

```bash
uv run python scripts/ingest_corpus.py                  # fetch + chunk
uv run python scripts/embed_corpus.py                   # vectorise (offline, no install)
uv run python scripts/embed_corpus.py --query "time series split" -k 5
```

The default backend is feature hashing plus BM25 — no model download, no network. `--backend
fastembed` (bge-small, ONNX) swaps in a semantic retriever behind the same contract.

## Compiled kernels (optional)

The rolling mean/std kernel is optional and never required for correctness: without it, Upwell
uses the numpy implementation. Install the separate `upwell-kernels` distribution with
`uv tool install "upwell[kernels]"` (or `uv sync --extra kernels` in a checkout). As of the 1.0
release the published prebuilt wheel is Linux-only; on macOS/Windows build it locally with
`python scripts/build_kernels.py` (requires Rust + maturin), or use the numpy fallback.

`upwell bench` reports the active `kernel_path`, `python_ms`, `numpy_ms`, optional `rust_ms`, and
the speedup ratio; run manifests record `kernel` and `kernel_build_hash`.

## Development

```bash
uv sync --group dev --extra data --extra tui --extra agent --extra mcp
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

`tests/` mirrors `src/`: domain maths runs with no network, terminal or LLM;
the agent graph runs against a scripted fake model. Live Binance smoke tests are
opt-in: set `UPWELL_NETWORK=1`.

## Contributing and plugins

See `CONTRIBUTING.md` for dev setup, architecture rules and how to add a tool.
`examples/` holds a working CSV data source implementing `MarketDataSource`
(`examples/csv_source.py`, runnable as an offline self-test) plus
`examples/README.md` showing how to register it under
`[project.entry-points."upwell.sources"]` and what engine/estimator plugins
(`upwell.engines`, `upwell.estimators`) must return.

## Publishing

Pushing a `v*` tag (e.g. `v1.0.1`) runs two workflows using trusted publishing
(OIDC, `environment: pypi`) with no stored tokens:

- `.github/workflows/publish.yml` runs lint, format, types, tests and the offline
  demo, then builds and uploads the `upwell` sdist and wheel.
- `.github/workflows/publish-kernels.yml` builds and uploads the optional
  `upwell-kernels` wheel.

Maintainers configure PyPI trusted publishers for `upwell` with workflow
`publish.yml` and for `upwell-kernels` with workflow `publish-kernels.yml`, both
for this repo and environment `pypi`.

## Not investment advice

This is research software. It comes with no warranty, no support and no claim of
profitability. Every backtest is hypothetical: historical results do not predict
live performance, simulated costs are a model rather than a quote, and nothing
here is a recommendation to buy or sell anything. If you trade on it, that is
your decision and your risk.
