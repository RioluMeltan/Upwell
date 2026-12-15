"""One spec, one CLI verb: parse and dispatch without a toolbox in the test."""

from __future__ import annotations

import pytest

from upwell.cli import build_parser
from upwell.mcp.registry import TOOLS


class FakeToolbox:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def bars(self, **kwargs):
        self.calls.append(("bars", kwargs))
        return {"ok": True}

    def backtest(self, **kwargs):
        self.calls.append(("backtest", kwargs))
        return {"ok": True}


def test_every_tool_has_a_cli_verb() -> None:
    parser = build_parser()
    for spec in TOOLS:
        args = parser.parse_args(_minimal_argv(spec.name))
        assert args.tool.name == spec.name


def _minimal_argv(name: str) -> list[str]:
    return {
        "bars": [
            "bars",
            "--symbols",
            "SPY",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-31",
            "--as-of",
            "2024-01-31",
        ],
        "calendar": ["calendar", "--venue", "us", "--start", "2024-01-01", "--end", "2024-01-31"],
        "universe": ["universe", "--as-of", "2024-01-31"],
        "artifact": ["artifact", "art_x"],
        "exec": ["exec", "--code", "print(1)"],
        "backtest": ["backtest", "--data", "art_x"],
        "sweep": ["sweep", "--data", "art_x", "--params", '{"lookback":[10,20]}'],
        "walkforward": ["walkforward", "--data", "art_x", "--params", '{"lookback":[10,20]}'],
        "leakage_check": ["leakage_check", "--data", "art_x"],
        "limits": ["limits"],
        "news": ["news", "--query", "SPY"],
        "web_fetch": ["web_fetch", "--url", "https://example.com"],
        "social": ["social", "--query", "SPY"],
        "knowledge": ["knowledge", "--query", "OLS"],
        "sentiment": ["sentiment", "--items", "art_x", "--as-of", "2024-12-31T21:00:00Z"],
        "fit": ["fit", "--data", "art_x", "--features", "open", "high"],
        "predict": ["predict", "--model-id", "mdl_x", "--data", "art_x"],
        "forecast": ["forecast", "--data", "art_x"],
        "macro": ["macro", "--series-ids", "DGS10", "--as-of", "2024-12-31T21:00:00Z"],
        "filings": ["filings", "AAPL", "--as-of", "2024-12-31T21:00:00Z"],
        "memory": ["memory", "--action", "recall"],
        "skill": ["skill", "--action", "list"],
        "flow": ["flow", "--action", "list"],
        "debate": ["debate", "--question", "does momentum work"],
        "stats": ["stats", "--json"],
        "factors": ["factors", "--action", "list"],
        "factor_eval": ["factor_eval", "--factor", "rank(close)", "--panel", "{}"],
        "optimize": ["optimize"],
        "rebalance": ["rebalance", "--weights", "{}", "--positions", "{}"],
        "risk": ["risk", "--portfolio", "{}"],
        "monte_carlo": ["monte_carlo"],
        "order": ["order", "--action", "place"],
        "account": ["account"],
        "delegate": ["delegate", "--tasks", "[]"],
    }[name]


def test_dispatch_passes_parsed_values() -> None:
    parser = build_parser()
    args = parser.parse_args(_minimal_argv("backtest"))
    args.params = {"lookback": 20}
    fake = FakeToolbox()
    args.tool.dispatch(fake, args)
    name, kwargs = fake.calls[0]
    assert name == "backtest"
    assert kwargs["data"] == "art_x"
    assert kwargs["params"] == {"lookback": 20}
    assert kwargs["engine"] == "vector"


def test_json_parameters_are_parsed() -> None:
    parser = build_parser()
    args = parser.parse_args(["backtest", "--data", "art_x", "--params", '{"lookback": 10}'])
    assert args.params == {"lookback": 10}


def test_bad_json_is_an_argument_error() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["backtest", "--data", "art_x", "--params", "not json"])
