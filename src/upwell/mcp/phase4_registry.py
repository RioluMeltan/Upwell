"""ToolSpec definitions for the phase-4 tools (built after registry classes exist)."""

from __future__ import annotations

from typing import Any


def phase4_tools(Param: Any, ToolSpec: Any) -> tuple[Any, ...]:
    return (
        ToolSpec(
            "memory",
            "Persistent register: claims, pre-registrations, negative results, lessons.",
            "knowledge",
            "memory",
            (
                Param(
                    "action",
                    "--action",
                    default="recall",
                    help="remember|recall|adjudicate|forget|verify",
                ),
                Param("kind", "--kind", default=None),
                Param("body", "--body", kind="json", default=None),
                Param("evidence", "--evidence", nargs="+", default=None),
                Param("query", "--query", default=""),
                Param("claim_id", "--claim-id", default=None),
                Param("status", "--status", default=None),
                Param("reason", "--reason", default=""),
                Param("limit", "--limit", kind="int", default=10),
                Param("as_of", "--as-of", default=None),
            ),
        ),
        ToolSpec(
            "skill",
            "Skill index and progressive disclosure; requires checked before loading.",
            "knowledge",
            "skill",
            (
                Param("action", "--action", default="list", help="list|search|load|check"),
                Param("name", "--name", default=None),
                Param("query", "--query", default=""),
                Param("limit", "--limit", kind="int", default=10),
            ),
        ),
        ToolSpec(
            "flow",
            "Deterministic flow graphs: run, save, validate, compile, list.",
            "knowledge",
            "flow",
            (
                Param("action", "--action", default="list"),
                Param("name", "--name", default=None),
                Param("graph", "--graph", kind="json", default=None),
                Param("params", "--params", kind="json", default=None),
                Param("run_id", "--run-id", default=None),
            ),
        ),
        ToolSpec(
            "debate",
            "Adversarial bull/bear/judge panel; uncited sides report no_case_made.",
            "knowledge",
            "debate",
            (
                Param("question", "--question", required=True),
                Param("rounds", "--rounds", kind="int", default=3),
                Param("max_args", "--max-args", kind="int", default=4),
                Param("evidence", "--evidence", nargs="+", default=None),
            ),
        ),
        ToolSpec(
            "stats",
            "Telemetry metrics, ledger reconciliation and export.",
            "knowledge",
            "stats",
            (
                Param("scope", "--scope", default=None),
                Param("run_id", "--run-id", default=None),
                Param("by", "--by", default="run_id"),
                Param("json", "--json", kind="bool", default=False),
            ),
        ),
        ToolSpec(
            "factors",
            "Restricted factor DSL: define, list, show compiled factor ids.",
            "quant",
            "factors",
            (
                Param("action", "--action", default="list"),
                Param("name", "--name", default=None),
                Param("expr", "--expr", default=None),
            ),
        ),
        ToolSpec(
            "factor_eval",
            "Cross-sectional factor evaluation: RankIC, ICIR, HAC t, decay, turnover.",
            "quant",
            "factor_eval",
            (
                Param("factor", "--factor", required=True),
                Param("panel", "--panel", kind="json", required=True),
                Param("horizon", "--horizon", kind="int", default=1),
                Param("groups", "--groups", kind="int", default=5),
                Param("as_of", "--as-of", default=None),
            ),
        ),
        ToolSpec(
            "optimize",
            "Portfolio weights: min_var, max_sharpe, risk_parity, black_litterman.",
            "quant",
            "optimize",
            (
                Param("method", "--method", default="min_var"),
                Param("returns", "--returns", kind="json", default=None),
                Param("constraints", "--constraints", kind="json", default=None),
                Param("views", "--views", kind="json", default=None),
            ),
        ),
        ToolSpec(
            "rebalance",
            "Weights -> lot-rounded trade list with drift band and estimated cost.",
            "quant",
            "rebalance",
            (
                Param("weights", "--weights", kind="json", required=True),
                Param("positions", "--positions", kind="json", required=True),
                Param("lots", "--lots", kind="json", default=None),
                Param("drift_band", "--drift-band", kind="float", default=0.02),
                Param("costs", "--costs", kind="json", default=None),
                Param("prices", "--prices", kind="json", default=None),
                Param("equity", "--equity", kind="float", default=None),
            ),
        ),
        ToolSpec(
            "risk",
            "VaR/CVaR, Kelly fraction and stress scenarios.",
            "quant",
            "risk",
            (
                Param("portfolio", "--portfolio", kind="json", required=True),
                Param("as_of", "--as-of", default=None),
                Param("what", "--what", default="var", help="var|cvar|kelly|stress"),
            ),
        ),
        ToolSpec(
            "monte_carlo",
            "Block-bootstrap or iid Monte Carlo over a finished run's returns.",
            "quant",
            "monte_carlo",
            (
                Param("run_id", "--run-id", default=None),
                Param("method", "--method", default="block_bootstrap"),
                Param("n", "--n", kind="int", default=1000),
                Param("seed", "--seed", kind="int", default=8123),
            ),
        ),
        ToolSpec(
            "order",
            "Paper order gate: place, cancel or flatten; refusals name their gate.",
            "quant",
            "order",
            (
                Param("action", "--action", default="place"),
                Param("symbol", "--symbol", default=None),
                Param("qty", "--qty", kind="float", default=0.0),
                Param("type", "--type", default="market"),
                Param("tif", "--tif", default="day"),
                Param("limit", "--limit", kind="float", default=None),
                Param("order_id", "--order-id", default=None),
                Param("side", "--side", default="buy"),
            ),
        ),
        ToolSpec(
            "account",
            "Paper account snapshot: positions, pnl or orders.",
            "quant",
            "account",
            (Param("what", "--what", default="positions"),),
        ),
        ToolSpec(
            "delegate",
            "Delegate tasks to a bounded worker set (depth 1, max_workers=4).",
            "knowledge",
            "delegate",
            (
                Param("tasks", "--tasks", kind="json", required=True),
                Param("max_workers", "--max-workers", kind="int", default=4),
            ),
        ),
    )
