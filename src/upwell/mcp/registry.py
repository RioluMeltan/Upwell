"""One tool spec generates the CLI verb (and documents the MCP tool)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any

from upwell.mcp.toolbox import Toolbox


def _json(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Param:
    dest: str
    option: str | None = None
    kind: str = "str"
    required: bool = False
    default: Any = None
    nargs: str | None = None
    help: str = ""

    def add(self, parser: argparse.ArgumentParser) -> None:
        kwargs: dict[str, Any] = {"help": self.help}
        if self.option is None:
            kwargs["metavar"] = self.dest
        else:
            kwargs["dest"] = self.dest
        if self.kind == "json":
            kwargs["type"] = _json
        elif self.kind == "int":
            kwargs["type"] = int
        elif self.kind == "float":
            kwargs["type"] = float
        elif self.kind == "bool":
            kwargs["action"] = "store_true"
        if self.nargs:
            kwargs["nargs"] = self.nargs
        if self.required and self.option is not None:
            kwargs["required"] = True
        if not self.required and self.option is not None:
            kwargs["default"] = self.default
        parser.add_argument(self.option or self.dest, **kwargs)

    def value(self, namespace: argparse.Namespace) -> tuple[bool, Any]:
        value = getattr(namespace, self.dest)
        if self.option is None:
            return True, value
        if self.required:
            return True, value
        return value is not None, value


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    group: str
    handler: str
    params: tuple[Param, ...] = field(default_factory=tuple)

    def add_to(self, subparsers: argparse._SubParsersAction) -> None:
        parser = subparsers.add_parser(
            self.name, help=self.description, description=self.description
        )
        for param in self.params:
            param.add(parser)
        parser.set_defaults(tool=self)

    def dispatch(self, toolbox: Toolbox, namespace: argparse.Namespace) -> Any:
        kwargs = {}
        for param in self.params:
            include, value = param.value(namespace)
            if include:
                kwargs[param.dest] = value
        return getattr(toolbox, self.handler)(**kwargs)


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "bars",
        "Point-in-time OHLCV for one or more instruments, cached in the parquet lake.",
        "data",
        "bars",
        (
            Param(
                "symbols", "--symbols", required=True, nargs="+", help="tickers or instrument ids"
            ),
            Param("start", "--start", required=True),
            Param("end", "--end", required=True),
            Param("as_of", "--as-of", required=True, help="the point-in-time cursor"),
            Param("freq", "--freq", default="1d"),
            Param("adjustment", "--adjustment", default="none"),
            Param("fields", "--fields", nargs="+", default=None),
            Param("feed", "--feed", default=None, help="demo|binance|auto"),
        ),
    ),
    ToolSpec(
        "calendar",
        "Sessions, half-days and the annualisation count for a venue.",
        "data",
        "calendar",
        (
            Param("venue", "--venue", required=True),
            Param("start", "--start", required=True),
            Param("end", "--end", required=True),
        ),
    ),
    ToolSpec(
        "universe",
        "Constituents valid at a date, delisted names included.",
        "data",
        "universe",
        (
            Param("spec", "--spec", default="all"),
            Param("as_of", "--as-of", required=True),
        ),
    ),
    ToolSpec(
        "artifact",
        "Fetch an artifact by id: metadata, json, table rows, text or its path.",
        "quant",
        "artifact",
        (
            Param("artifact_id", help="artifact id"),
            Param("as_", "--as", default="meta", help="meta|json|table|text|path"),
        ),
    ),
    ToolSpec(
        "exec",
        "Run Python or a shell command in the run's scratch directory, with a timeout.",
        "quant",
        "execute",
        (
            Param("code", "--code", required=True),
            Param("lang", "--lang", default="python", help="python|shell"),
            Param("timeout_s", "--timeout", kind="int", default=60),
        ),
    ),
    ToolSpec(
        "backtest",
        "Run a strategy over a bars artifact; returns one canonical Result.",
        "quant",
        "backtest",
        (
            Param("data", "--data", required=True, help="bars artifact id"),
            Param("strategy", "--strategy", default="momentum"),
            Param("params", "--params", kind="json", default=None, help="JSON object"),
            Param("costs", "--costs", kind="json", default=None, help="JSON CostModel"),
            Param("engine", "--engine", default="vector"),
            Param("seed", "--seed", kind="int", default=None),
        ),
    ),
    ToolSpec(
        "sweep",
        "Run a parameter grid and deflate the winner for every trial it tried.",
        "quant",
        "sweep",
        (
            Param("data", "--data", required=True, help="bars artifact id"),
            Param(
                "param_space",
                "--params",
                kind="json",
                required=True,
                help='e.g. {"lookback":[10,20]}',
            ),
            Param("strategy", "--strategy", default="momentum"),
            Param("costs", "--costs", kind="json", default=None),
            Param("objective", "--objective", default="sharpe"),
            Param("seed", "--seed", kind="int", default=None),
        ),
    ),
    ToolSpec(
        "walkforward",
        "Optimise in-sample, trade out-of-sample and stitch one OOS curve.",
        "quant",
        "walkforward",
        (
            Param("data", "--data", required=True, help="bars artifact id"),
            Param("param_space", "--params", kind="json", required=True),
            Param("strategy", "--strategy", default="momentum"),
            Param("windows", "--windows", kind="int", default=4),
            Param("costs", "--costs", kind="json", default=None),
            Param("seed", "--seed", kind="int", default=None),
        ),
    ),
    ToolSpec(
        "leakage_check",
        "Run the future-read and clean-event probes; a failing probe blocks the result.",
        "quant",
        "leakage_check",
        (
            Param("data", "--data", required=True, help="bars artifact id"),
            Param("strategy", "--strategy", default="momentum"),
            Param("params", "--params", kind="json", default=None),
        ),
    ),
    ToolSpec(
        "limits",
        "The measured floor, data depth and the strategy classes this install refuses.",
        "knowledge",
        "limits",
        (),
    ),
    ToolSpec(
        "news",
        "Timestamped news items merged and deduplicated; every item has published_at.",
        "data",
        "news",
        (
            Param("query", "--query", required=True),
            Param("since", "--since", default=None),
            Param("until", "--until", default=None),
            Param("sources", "--sources", nargs="+", default=None),
            Param("limit", "--limit", kind="int", default=20),
        ),
    ),
    ToolSpec(
        "web_fetch",
        "Clean text out of a web page for following a trail.",
        "data",
        "web_fetch",
        (
            Param("url", "--url", required=True),
            Param("extract", "--extract", default="main"),
        ),
    ),
    ToolSpec(
        "social",
        "Timestamped public posts per site (reddit, bluesky), rate-limited.",
        "data",
        "social",
        (
            Param("query", "--query", required=True),
            Param("sites", "--sites", nargs="+", default=None),
            Param("since", "--since", default=None),
            Param("limit", "--limit", kind="int", default=20),
        ),
    ),
    ToolSpec(
        "knowledge",
        "Cited retrieval over the indexed corpus; citable-only sources are references.",
        "knowledge",
        "knowledge",
        (
            Param("query", "--query", required=True),
            Param("k", "--k", kind="int", default=6),
            Param("filters", "--filters", kind="json", default=None),
        ),
    ),
    ToolSpec(
        "sentiment",
        "Batched sentiment over a news artifact, filtered to published_at <= as_of.",
        "quant",
        "sentiment",
        (
            Param("items", "--items", required=True, help="news artifact id"),
            Param("model", "--model", default="lexicon"),
            Param("relevance", "--relevance", default="none"),
            Param("threshold", "--threshold", kind="float", default=0.0),
            Param("as_of", "--as-of", required=True),
        ),
    ),
    ToolSpec(
        "fit",
        "Fit an estimator and record the feature contract that predictions must match.",
        "quant",
        "fit",
        (
            Param("data", "--data", required=True, help="table artifact id"),
            Param("features", "--features", required=True, nargs="+"),
            Param("target", "--target", default="close"),
            Param("estimator", "--estimator", default="ridge"),
            Param("params", "--params", kind="json", default=None),
            Param("seed", "--seed", kind="int", default=None),
        ),
    ),
    ToolSpec(
        "predict",
        "Predict from a model; a feature-order mismatch is a hard error.",
        "quant",
        "predict",
        (
            Param("model_id", "--model-id", required=True),
            Param("data", "--data", required=True),
        ),
    ),
    ToolSpec(
        "forecast",
        "One Forecast contract: naive drift with rolling-origin evaluation and quantiles.",
        "quant",
        "forecast",
        (
            Param("data", "--data", required=True),
            Param("column", "--column", default="close"),
            Param("horizon", "--horizon", kind="int", default=20),
            Param("model", "--model", default="naive"),
            Param("mode", "--mode", default="rolling"),
        ),
    ),
    ToolSpec(
        "macro",
        "Vintage-aware FRED/ALFRED macro series; realtime_start=realtime_end=as_of.",
        "data",
        "macro",
        (
            Param("series_ids", "--series-ids", required=True, nargs="+"),
            Param("provider", "--provider", default="fred"),
            Param("vintage", "--vintage", default=None),
            Param("as_of", "--as-of", required=True),
        ),
    ),
    ToolSpec(
        "filings",
        "SEC EDGAR filings filtered on acceptance datetime, never period end.",
        "data",
        "filings",
        (
            Param("identifier", nargs="?", default=None, help="ticker or CIK"),
            Param("ticker", "--ticker", default=None),
            Param("cik", "--cik", default=None),
            Param("forms", "--forms", nargs="+", default=None),
            Param("since", "--since", default=None),
            Param("as_of", "--as-of", required=True),
        ),
    ),
)

BY_NAME = {tool.name: tool for tool in TOOLS}

from .phase4_registry import phase4_tools  # noqa: E402

TOOLS = TOOLS + phase4_tools(Param, ToolSpec)
BY_NAME = {tool.name: tool for tool in TOOLS}
