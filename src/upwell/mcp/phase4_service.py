"""Phase-4 tool implementations: the toolbox mixin behind CLI, MCP and agent."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from upwell.domain.core.errors import ConfigError, UpwellError
from upwell.domain.core.tables import read_table_rows


class Phase4Mixin:
    def _phase4_report(self, name: str, payload: Any) -> dict[str, Any]:
        artifact = self.store.write_json(payload, kind="report", name=name)
        self.calls += 1
        self.artifact_ids.append(artifact.id)
        return {"artifact": artifact.to_dict()}

    # -- memory / records --------------------------------------------------

    def memory(
        self,
        action: str = "recall",
        kind: str | None = None,
        body: dict[str, Any] | None = None,
        evidence: list[str] | None = None,
        query: str = "",
        claim_id: str | None = None,
        status: str | None = None,
        reason: str = "",
        limit: int = 10,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        from upwell.domain import memory as mem

        action = action.lower()
        if action == "remember":
            record = mem.remember(
                self.root, kind or "claim", body or {}, evidence or [], clock=self.clock
            )
            return {**record, **self._phase4_report("memory_record", record)}
        if action == "recall":
            result = mem.recall(
                self.root, query, clock=self.clock, kind=kind, status=status, limit=limit
            )
            if as_of:
                result = {
                    **result,
                    "records": [
                        record
                        for record in result.get("records", [])
                        if str(record.get("created", ""))[:10] <= as_of[:10]
                    ],
                }
            return {**result, **self._phase4_report("memory_recall", result)}
        if action == "adjudicate":
            if not claim_id or not status:
                raise ConfigError("memory adjudicate is missing claim_id or status; pass both")
            record = mem.adjudicate(
                self.root,
                claim_id,
                status,
                basis=body or {},
                evidence=evidence or [],
                clock=self.clock,
            )
            return {**record, **self._phase4_report("memory_adjudicate", record)}
        if action == "forget":
            if not claim_id:
                raise ConfigError("memory forget is missing claim_id; pass the claim to forget")
            record = mem.forget(self.root, claim_id, reason, clock=self.clock)
            return {**record, **self._phase4_report("memory_forget", record)}
        if action == "verify":
            check = mem.verify(self.root)
            data = check.to_dict() if hasattr(check, "to_dict") else {"ok": bool(check)}
            return {**data, **self._phase4_report("memory_verify", data)}
        raise ConfigError(
            "memory action is unknown; choose remember, recall, adjudicate, forget or verify"
        )

    def records_verify(self) -> dict[str, Any]:
        return self.memory(action="verify")

    # -- skills -----------------------------------------------------------

    def skill(
        self,
        action: str = "list",
        name: str | None = None,
        query: str = "",
        limit: int = 10,
    ) -> dict[str, Any]:
        from upwell.domain import skills

        action = action.lower()
        if action == "list":
            data = {"skills": skills.list_skills(self.root)}
        elif action == "search":
            data = {"skills": skills.search(query or name or "", self.root, limit=limit)}
        elif action == "load":
            if not name:
                raise ConfigError("skill load is missing a name; pass the skill name to load")
            loaded = skills.load(name, self.root)
            data = loaded.to_dict() if hasattr(loaded, "to_dict") else {"skill": loaded}
        elif action == "check":
            data = skills.check(self.root)
        else:
            raise ConfigError("skill action is unknown; choose list, search, load or check")
        return {**data, **self._phase4_report(f"skill_{action}", data)}

    # -- flows ------------------------------------------------------------

    def _flow_tools(self) -> dict[str, Any]:
        return {
            "bars": self.bars,
            "calendar": self.calendar,
            "universe": self.universe,
            "artifact": self.artifact,
            "backtest": self.backtest,
            "sweep": self.sweep,
            "walkforward": self.walkforward,
            "sentiment": self.sentiment,
        }

    def flow(
        self,
        action: str = "list",
        name: str | None = None,
        graph: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        from upwell.domain import flows

        action = action.lower()
        if action == "list":
            data: dict[str, Any] = {"flows": flows.list_flows(self.root)}
        elif action in {"validate", "save"}:
            if graph is None:
                if not name:
                    raise ConfigError(f"flow {action} requires graph or name")
                graph = flows.load_flow(name, self.root).to_dict()
            flow_graph = flows.FlowGraph.from_dict(graph)
            issues = flow_graph.validate()
            if action == "validate":
                data = {"valid": not issues, "issues": issues, "graph_hash": flow_graph.graph_hash}
            else:
                if issues:
                    raise ConfigError(f"flow invalid: {issues}")
                path = flows.save_flow(flow_graph, self.root)
                data = {"saved": str(path), "graph_hash": flow_graph.graph_hash}
        elif action == "run":
            flow_graph = (
                flows.FlowGraph.from_dict(graph)
                if graph is not None
                else flows.load_flow(name or "", self.root)
            )
            options = dict(params or {})
            context = {"as_of": options.get("as_of") or self.clock.iso()}
            run = flows.run_flow(
                flow_graph,
                tools=self._flow_tools(),
                config=self.config.as_dict(),
                run_context=context,
            )
            data = run.to_dict() if hasattr(run, "to_dict") else {"run": run}
        elif action == "compile":
            if not run_id:
                raise ConfigError(
                    "flow compile is missing run_id; pass the run to compile into a flow"
                )
            record = self.ledger.get(run_id).to_dict()
            compiled = flows.compile_from_run(
                record, tools=self._flow_tools(), config=self.config.as_dict()
            )
            data = compiled.to_dict() if hasattr(compiled, "to_dict") else {"compiled": compiled}
        else:
            raise ConfigError("flow action is unknown; choose run, save, validate, compile or list")
        return {**data, **self._phase4_report(f"flow_{action}", data)}

    # -- debate -----------------------------------------------------------

    def debate(
        self,
        question: str,
        rounds: int = 3,
        max_args: int = 4,
        evidence: list[str] | None = None,
    ) -> dict[str, Any]:
        from upwell.domain.panel import debate

        result = debate(
            question,
            model=None,
            evidence_pool=evidence or None,
            max_rounds=int(rounds),
            max_args_per_side=int(max_args),
        )
        return {**result, **self._phase4_report("debate", result)}

    # -- stats / limits ---------------------------------------------------

    def stats(
        self,
        scope: str | None = None,
        run_id: str | None = None,
        by: str = "run_id",
        json: bool = False,
    ) -> dict[str, Any]:
        from upwell.domain import telemetry

        telemetry.sync_ledger(self.root)
        report = telemetry.stats_report(self.root, run_id=run_id, by=by)
        reconcile = telemetry.reconcile_ledger(self.root)
        data = {"report": report, "reconcile": reconcile, "scope": scope, "json": bool(json)}
        return {**data, **self._phase4_report("stats", data)}

    # -- L5 quant ---------------------------------------------------------

    def factors(
        self,
        action: str = "list",
        name: str | None = None,
        expr: str | None = None,
    ) -> dict[str, Any]:
        from upwell.domain import factors

        action = action.lower()
        if action == "define":
            if not name or not expr:
                raise ConfigError(
                    "factors define is missing name or expr; pass both to define a factor"
                )
            factor = factors.define_factor(name, expr)
            data: dict[str, Any] = factor.to_dict()
        elif action == "show":
            if not name:
                raise ConfigError("factors show is missing a factor name; pass name or factor_id")
            data = {"factor": factors.show_factor(name)}
        elif action == "list":
            data = {"factors": factors.list_factors()}
        else:
            raise ConfigError("factors action is unknown; choose define, list or show")
        return {**data, **self._phase4_report(f"factors_{action}", data)}

    def factor_eval(
        self,
        factor: str,
        panel: dict[str, Any],
        horizon: int = 1,
        groups: int = 5,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        from upwell.domain import factors

        result = factors.factor_eval(
            factor, panel, horizon=int(horizon), groups=int(groups), as_of=as_of
        )
        return {**result, **self._phase4_report("factor_eval", result)}

    def optimize(
        self,
        method: str = "min_var",
        returns: Any = None,
        constraints: dict[str, Any] | None = None,
        views: Any = None,
        **extra: Any,
    ) -> dict[str, Any]:
        from upwell.domain import portfolio

        result = portfolio.optimize(
            returns, method=method, constraints=constraints, views=views, **extra
        )
        return {**result, **self._phase4_report("optimize", result)}

    def rebalance(
        self,
        weights: dict[str, float] | str,
        positions: dict[str, Any] | str,
        lots: Any = None,
        drift_band: float = 0.02,
        costs: dict[str, Any] | None = None,
        prices: dict[str, float] | None = None,
        equity: float | None = None,
    ) -> dict[str, Any]:
        from upwell.domain import portfolio

        if isinstance(weights, str):
            weights = json.loads(weights)
        if isinstance(positions, str):
            positions = json.loads(positions)
        model = self._cost_model(costs)
        result = portfolio.rebalance(
            weights=weights,
            positions=positions,
            lots=lots,
            drift_band=float(drift_band),
            costs=model,
            prices=prices,
            equity=equity,
        )
        return {**result, **self._phase4_report("rebalance", result)}

    def risk(
        self,
        portfolio: dict[str, Any] | str,
        as_of: str | None = None,
        what: str = "var",
    ) -> dict[str, Any]:
        from upwell.domain.quant import risk as risk_mod

        if isinstance(portfolio, str):
            portfolio = json.loads(portfolio)
        returns = portfolio.get("returns") if isinstance(portfolio, dict) else list(portfolio)
        if not returns:
            if isinstance(portfolio, str):
                store, artifact = self._find(portfolio)
                rows = read_table_rows(store, artifact)
                column = "return" if rows and "return" in rows[0] else "close"
                returns = [float(row[column]) for row in rows]
            else:
                raise ConfigError(
                    "risk request has no returns; include a returns field in the portfolio payload"
                )
        what = what.lower()
        if what in {"var", "cvar"}:
            data = risk_mod.var_cvar(
                returns,
                confidence=float((portfolio or {}).get("confidence", 0.95))
                if isinstance(portfolio, dict)
                else 0.95,
            )
        elif what == "kelly":
            data = {"kelly": risk_mod.kelly_fraction(returns)}
        elif what == "stress":
            weights = portfolio.get("weights", {}) if isinstance(portfolio, dict) else {}
            scenarios = portfolio.get("scenarios", {}) if isinstance(portfolio, dict) else {}
            data = risk_mod.stress_test(weights, scenarios)
        else:
            raise ConfigError("risk metric is unknown; choose var, cvar, kelly or stress")
        data["as_of"] = as_of
        return {**data, **self._phase4_report(f"risk_{what}", data)}

    def monte_carlo(
        self,
        run_id: str | None = None,
        method: str = "block_bootstrap",
        n: int = 1000,
        seed: int = 8123,
    ) -> dict[str, Any]:
        from upwell.domain.engines.montecarlo import monte_carlo as run_mc

        if not run_id:
            runs = [run for run in self.ledger.list() if run.status == "ok"]
            if not runs:
                raise ConfigError(
                    "monte_carlo needs a completed run with returns; "
                    "finish a run or pass its run_id"
                )
            run_id = runs[-1].run_id
        store, artifact = None, None
        for candidate in reversed(self.ledger.list()):
            if candidate.run_id != run_id:
                continue
            from upwell.domain.core.artifact import ArtifactStore

            store = ArtifactStore(run_id, self.root, clock=self.clock)
            for item in reversed(store.list()):
                if Path(item.path).name == "result.json":
                    artifact = item
                    break
        if store is None or artifact is None:
            raise ConfigError(f"run {run_id} has no result.json artifact")
        result = store.read_json(artifact.id)
        curve = [float(row["equity"]) for row in read_table_rows(store, result["equity"])]
        returns = [curve[i] / curve[i - 1] - 1.0 for i in range(1, len(curve))]
        data = run_mc(returns, method=method, n=int(n), seed=int(seed))
        data["run_id"] = run_id
        return {**data, **self._phase4_report("monte_carlo", data)}

    # -- paper broker -----------------------------------------------------

    def _paper_broker(self) -> Any:
        from upwell.domain.engines.base import ExecutionModel
        from upwell.domain.engines.paper import PaperBroker

        return PaperBroker(
            self.root,
            execution=ExecutionModel(self._cost_model(None)),
        )

    def _quote_for(self, symbol: str) -> tuple[str, dict[str, Any] | None]:
        try:
            instrument = self._instrument(symbol, self.clock.iso())
        except Exception:
            return symbol, None
        table = self.lake.read(
            instrument.instrument_id,
            asset_class=instrument.asset_class,
            venue=instrument.venue,
            freq="1d",
        )
        if table is None or table.num_rows == 0:
            return instrument.instrument_id, None
        return instrument.instrument_id, table.to_pylist()[-1]

    def order(
        self,
        action: str = "place",
        symbol: str | None = None,
        qty: float = 0.0,
        type: str = "market",
        tif: str = "day",
        limit: float | None = None,
        order_id: str | None = None,
        side: str = "buy",
    ) -> dict[str, Any]:
        broker = self._paper_broker()
        action = action.lower()
        if action == "place":
            if not symbol:
                raise ConfigError("order place is missing symbol; pass the instrument symbol")
            instrument_id, bar = self._quote_for(symbol)
            if bar is not None:
                broker.set_bar(instrument_id, bar, adv=float(bar.get("volume") or 0.0) or None)
            result = broker.order(
                "place",
                instrument_id,
                float(qty),
                side=side,
                type=type,
                tif=tif,
                limit=limit,
                ts=self.clock.iso(),
            )
        elif action == "cancel":
            result = broker.order("cancel", order_id=order_id)
        elif action == "flatten":
            instrument_id, bar = self._quote_for(symbol) if symbol else (None, None)
            if symbol and bar is not None and instrument_id:
                broker.set_bar(instrument_id, bar, adv=float(bar.get("volume") or 0.0) or None)
            result = broker.order("flatten", instrument_id if symbol else None, ts=self.clock.iso())
        else:
            raise ConfigError("order action is unknown; choose place, cancel or flatten")
        return {**result, **self._phase4_report("order", result)}

    def account(self, what: str = "positions") -> dict[str, Any]:
        broker = self._paper_broker()
        result = broker.account(what)
        return {**result, **self._phase4_report("account", result)}

    # -- delegate (MCP surface) -------------------------------------------

    def delegate(
        self,
        tasks: list[dict[str, Any]],
        max_workers: int = 4,
    ) -> dict[str, Any]:
        if not tasks:
            raise ConfigError("delegate received no tasks; pass at least one task mapping")
        admitted = tasks[: max(1, int(max_workers))]

        def run_task(task: dict[str, Any]) -> dict[str, Any]:
            if task.get("delegate") or task.get("tasks"):
                raise UpwellError(
                    "delegation depth is already 1; let the worker finish without delegating again"
                )
            tool = task.get("tool")
            if not tool:
                raise ConfigError(
                    "delegate task is missing a tool name; add a 'tool' field to each task"
                )
            handler = getattr(self, str(tool), None)
            if handler is None:
                raise ConfigError(f"unknown worker tool: {tool}")
            return {
                "id": task.get("id"),
                "goal": task.get("goal", ""),
                "output": handler(**dict(task.get("args") or {})),
            }

        with ThreadPoolExecutor(max_workers=min(len(admitted), int(max_workers))) as pool:
            results = list(pool.map(run_task, admitted))
        data = {"results": results, "n_workers": len(results)}
        return {**data, **self._phase4_report("delegate", data)}
