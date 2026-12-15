# Upwell examples

This directory holds runnable plugin skeletons. They stay outside the package
so `import upwell` never pays for them.

## CSV data source

`csv_source.py` implements the `MarketDataSource` protocol (`bars`, `universe`,
`calendar` from `upwell.domain.data.view`) over a single CSV file with columns:

```csv
instrument_id,ts,open,high,low,close,volume
SPY,2024-01-02T00:00:00Z,472.5,474.0,471.2,473.1,1000
```

Every method returns an `Artifact` handle via `ArtifactStore` and
`write_table_artifact` — never inline rows or a DataFrame. Bars reads guard
`end <= as_of` and raise `LookAheadError` otherwise. The module is stdlib-only
at import time; `pyarrow` is pulled in lazily by `write_table_artifact` (the
`[data]` extra). No network.

Run the offline self-test (writes to a temporary directory):

```bash
uv run --no-sync python examples/csv_source.py
```

### Registering the source

Point the `upwell.sources` entry-point group at a zero-argument factory that
returns your `MarketDataSource` (for a real plugin, package the module and read
its CSV path/store from config or an env var; `examples/pyproject.example.toml`
is a full package example):

```toml
[project.entry-points."upwell.sources"]
csv = "my_upwell_csv:source"
```

```python
# my_upwell_csv/__init__.py
from pathlib import Path

from upwell.domain.core.artifact import ArtifactStore
from examples.csv_source import CsvSource


def source() -> CsvSource:
    root = Path(".")
    store = ArtifactStore("csv_run", root=root)
    return CsvSource(Path("data/bars.csv"), store)
```

Install your plugin editable (`uv pip install -e .`) and confirm it shows up
with `upwell sources list`. `upwell doctor` reports whether the plugin's
dependencies are installed.

## Engine and estimator plugins

The same entry-point pattern covers the other two extension points declared in
`pyproject.toml`:

```toml
[project.entry-points."upwell.engines"]
my_engine = "my_upwell_engine:engine"

[project.entry-points."upwell.estimators"]
my_model = "my_upwell_estimator:estimator"
```

- **Engines** (`upwell.engines`) mirror `upwell.domain.engines.vector`: given
  bar rows and parameters they return the canonical `Result` (equity, trades
  and positions artifact ids, plus metrics). Reuse the single metrics
  implementation in `upwell.domain.quant.metrics` rather than computing Sharpe,
  drawdown or deflation yourself, and preserve one-bar decision lag and
  point-in-time discipline.
- **Estimators** (`upwell.estimators`) mirror the linear/ridge estimator in
  `upwell.domain.models`: fit on the declared feature list, record a
  `FeatureContract` whose column order is load-bearing, and reject prediction
  inputs whose feature order or set does not match.

Both kinds must stay framework-free in `upwell.domain` terms (heavy libraries
imported lazily at call time), return artifact handles instead of DataFrames,
and never read past `as_of`.
