"""The phase-1 Textual app: plate, strips, 2×2 grid, Backtest, Runs, Config."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.containers import Grid, Horizontal, Vertical
from textual.widgets import (
    ContentSwitcher,
    DataTable,
    Footer,
    Input,
    RichLog,
    Sparkline,
    Static,
)

from upwell.agent.graph import Agent
from upwell.agent.keys import KeyStore
from upwell.agent.llm import ModelSettings, build_model
from upwell.agent.stream import EventStream, RunEvent
from upwell.config import Config
from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.clock import SystemClock
from upwell.domain.core.errors import UpwellError
from upwell.domain.core.ledger import Ledger
from upwell.domain.core.tables import read_table_rows
from upwell.mcp.toolbox import Toolbox

from .widgets import AgentTile, ModelForm, Plate, StatusStrip, TileState

_PERCENT = {"cagr", "max_dd", "cost_drag_ann", "vol_ann", "total_return"}


def _fmt(metric: str, value: Any) -> str:
    if value is None:
        return "n/a"
    if metric in _PERCENT:
        return f"{float(value) * 100:+.2f}%"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


class GridView(Vertical):
    def compose(self) -> ComposeResult:
        yield RichLog(id="transcript", markup=True)
        yield Grid(*[AgentTile(id=f"tile-{index}") for index in range(4)], id="tiles")


class BacktestView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("no backtest yet — run `upwell demo`", id="bt-title")
        yield Sparkline([0.0], id="bt-spark")
        yield DataTable(id="bt-metrics")


class RunsView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("runs", id="view-title")
        yield DataTable(id="runs-table")


class ModelsView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("models — registry, feature contract, metrics", id="view-title")
        yield DataTable(id="models-table")


class ResearchView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("research — latest news and sentiment", id="view-title")
        yield DataTable(id="research-table")


class SweepView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("sweep — trials, deflated winner", id="view-title")
        yield DataTable(id="sweep-table")


class ConfigView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("config — every value names its winning layer", id="view-title")
        yield DataTable(id="config-table")
        yield ModelForm(id="model-form")


class UpwellApp(App[None]):
    CSS_PATH = "theme.tcss"
    TITLE = "upwell"
    BINDINGS = [
        ("1", "show_research", "research"),
        ("2", "show_grid", "grid"),
        ("3", "show_backtest", "backtest"),
        ("4", "show_sweep", "sweep"),
        ("5", "show_models", "models"),
        ("6", "show_runs", "runs"),
        ("7", "show_config", "config"),
        ("escape", "show_grid", "back"),
        ("q", "quit", "quit"),
    ]

    def __init__(
        self,
        root: str | Path = ".",
        *,
        model_factory: Callable[[Config], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.root = Path(root)
        self.config = Config.load(self.root)
        self.ledger = Ledger(self.root)
        self._model_factory = model_factory
        self._agent_running = False
        self._live_states: dict[str, TileState] = {}
        self._live_run_id: str | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="frame"):
            yield Plate(id="plate")
            with Vertical(id="right"):
                yield StatusStrip("no run", id="top-strip")
                with ContentSwitcher(initial="grid", id="switcher"):
                    yield ResearchView(id="research")
                    yield GridView(id="grid")
                    yield BacktestView(id="backtest")
                    yield SweepView(id="sweep")
                    yield ModelsView(id="models")
                    yield RunsView(id="runs")
                    yield ConfigView(id="config")
                yield Input(placeholder="> ask upwell…   (Tab to focus)", id="prompt")
                yield Footer()

    def on_mount(self) -> None:
        self._populate_config()
        self._populate_runs()
        self._populate_backtest()
        self._populate_sweep()
        self._populate_models()
        self._populate_research()
        self._populate_tiles()

    def _show(self, name: str) -> None:
        self.query_one("#switcher", ContentSwitcher).current = name
        # Leaving focus inside a hidden workspace traps keystrokes in that form.
        self.screen.set_focus(None)

    def action_show_grid(self) -> None:
        self._show("grid")

    def action_show_research(self) -> None:
        self._show("research")

    def action_show_backtest(self) -> None:
        self._show("backtest")

    def action_show_sweep(self) -> None:
        self._show("sweep")

    def action_show_models(self) -> None:
        self._show("models")

    def action_show_runs(self) -> None:
        self._show("runs")

    def action_show_config(self) -> None:
        self._show("config")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        transcript = self.query_one("#transcript", RichLog)
        transcript.write(f"[#e0a458]▸ you[/] {text}")
        if self._agent_running:
            transcript.write("[dim]an agent run is already in flight[/]")
            return
        try:
            if self._model_factory is not None:
                model = self._model_factory(self.config)
            else:
                settings = ModelSettings.from_config(self.config)
                key = KeyStore().get(settings.provider, settings.api_key_env)
                if settings.requires_key and not key:
                    raise UpwellError(
                        f"no API key for {settings.provider}; set "
                        f"{settings.api_key_env} or add it in Config → Models"
                    )
                model = build_model(self.config)
        except UpwellError as exc:
            transcript.write(f"[red]model not ready:[/] {exc}")
            return
        self._agent_running = True
        transcript.write("[dim]delegating…[/]")
        self.run_worker(
            partial(self._agent_work, text, model),
            thread=True,
            exclusive=True,
            name="agent",
        )

    # -- live agent worker (thread) ---------------------------------------

    def _agent_work(self, prompt: str, model: Any) -> None:
        try:
            box = Toolbox(self.root)
            run = box.open_run("tui agent")
            self.call_from_thread(self._begin_live_run, run.run_id)
            stream = EventStream(run.run_id, root=self.root)
            stream.subscribe(lambda event: self.call_from_thread(self._on_live_event, event))
            agent = Agent(
                model,
                box,
                stream,
                max_workers=int(self.config.get("agent.max_workers")),
            )
            result = agent.run(prompt, as_of=SystemClock().iso(), run_id=run.run_id)
            box.finish("ok")
            self.call_from_thread(self._agent_finished, result)
        except Exception as exc:  # report in the transcript, never crash the TUI
            self.call_from_thread(self._agent_failed, str(exc))
        finally:
            self.call_from_thread(self._agent_idle)

    def _begin_live_run(self, run_id: str) -> None:
        self._live_run_id = run_id
        self._live_states = {}
        self.query_one("#top-strip", StatusStrip).set_state(run_id=run_id, agents=0)
        for tile in self.query(AgentTile):
            tile.update_state(TileState())

    def _on_live_event(self, event: RunEvent) -> None:
        transcript = self.query_one("#transcript", RichLog)
        if event.kind in {"token", "node.start", "node.end", "merge", "error"}:
            transcript.write(_event_line(event))
        if event.agent_id and event.agent_id != "principal":
            state = self._live_states.setdefault(
                event.agent_id,
                TileState(agent_id=event.agent_id, role=event.name or ""),
            )
            if event.kind == "node.start":
                state.status = "running"
            elif event.kind == "node.end":
                state.status = "done"
            elif event.kind == "error":
                state.status = "failed"
            state.lines.append(_event_line(event))
            if event.kind == "artifact" and event.payload.get("id"):
                state.artifacts.append(str(event.payload["id"]))
        tiles = list(self.query(AgentTile))
        ordered = list(self._live_states.values())
        for index, tile in enumerate(tiles):
            tile.update_state(ordered[index] if index < len(ordered) else TileState())
        self.query_one("#top-strip", StatusStrip).set_state(
            run_id=self._live_run_id,
            agents=len(self._live_states),
        )

    def _agent_finished(self, result: dict[str, Any]) -> None:
        transcript = self.query_one("#transcript", RichLog)
        transcript.write(
            f"[#e0a458]✓ run {result.get('run_id')}[/] · {len(result.get('results', []))} worker(s)"
        )
        self._populate_runs()
        self._populate_backtest()
        self._populate_sweep()
        self._populate_models()

    def _agent_failed(self, message: str) -> None:
        self.query_one("#transcript", RichLog).write(f"[red]agent failed:[/] {message}")

    def _agent_idle(self) -> None:
        self._agent_running = False

    # -- data --------------------------------------------------------------

    def _populate_config(self) -> None:
        table = self.query_one("#config-table", DataTable)
        table.add_columns("key", "value", "source")
        for key in self.config.as_dict():
            explained = self.config.explain(key)
            table.add_row(key, str(explained["value"]), explained["source"])

    def _populate_runs(self) -> None:
        table = self.query_one("#runs-table", DataTable)
        table.add_columns("run", "status", "task", "finished", "calls")
        for run in self.ledger.list()[-20:]:
            table.add_row(
                run.run_id,
                run.status,
                run.task or "",
                run.finished_at or "—",
                str(run.calls),
            )

    def _latest_result(self) -> tuple[str, dict[str, Any]] | None:
        for run in reversed(self.ledger.list()):
            if run.status != "ok":
                continue
            store = ArtifactStore(run.run_id, self.root)
            for artifact in reversed(store.list()):
                if Path(artifact.path).name == "result.json":
                    return run.run_id, store.read_json(artifact.id)
        return None

    def _populate_backtest(self) -> None:
        found = self._latest_result()
        if found is None:
            return
        run_id, result = found
        title = self.query_one("#bt-title", Static)
        spec = result["spec"]
        title.update(
            f"{', '.join(spec['symbols'])} · {result['strategy']['name']} · "
            f"annualisation {spec['annualisation']} · run {run_id}"
        )
        table = self.query_one("#bt-metrics", DataTable)
        table.add_columns("metric", "value")
        for key in ("sharpe", "cagr", "vol_ann", "max_dd", "cost_drag_ann", "psr", "n_trades"):
            table.add_row(key, _fmt(key, result["metrics"].get(key)))
        store = ArtifactStore(run_id, self.root)
        curve = [float(row["equity"]) for row in read_table_rows(store, result["equity"])]
        self.query_one("#bt-spark", Sparkline).data = curve

    def _populate_sweep(self) -> None:
        table = self.query_one("#sweep-table", DataTable)
        table.add_columns("trial", "params", "sharpe", "dsr", "max_dd", "cost_drag")
        for run in reversed(self.ledger.list()):
            if run.status != "ok":
                continue
            store = ArtifactStore(run.run_id, self.root)
            for artifact in reversed(store.list()):
                if Path(artifact.path).name != "sweep_trials.parquet":
                    continue
                for row in read_table_rows(store, artifact)[:20]:
                    table.add_row(
                        str(row.get("trial")),
                        str(row.get("params")),
                        _fmt("sharpe", row.get("sharpe")),
                        _fmt("dsr", row.get("dsr")),
                        _fmt("max_dd", row.get("max_dd")),
                        _fmt("cost_drag_ann", row.get("cost_drag_ann")),
                    )
                return

    def _populate_models(self) -> None:
        table = self.query_one("#models-table", DataTable)
        table.add_columns("model_id", "estimator", "target", "features", "ic", "mse", "train")
        for run in reversed(self.ledger.list()):
            if run.status != "ok":
                continue
            store = ArtifactStore(run.run_id, self.root)
            for artifact in reversed(store.list()):
                if not artifact.path.endswith(".json"):
                    continue
                payload = store.read_json(artifact.id)
                if not isinstance(payload, dict) or "model_id" not in payload:
                    continue
                contract = payload.get("feature_contract", {})
                train = payload.get("train", {})
                table.add_row(
                    str(payload.get("model_id")),
                    str(payload.get("estimator")),
                    str((payload.get("target") or {}).get("name")),
                    ",".join(contract.get("names") or []),
                    _fmt("ic", (payload.get("metrics") or {}).get("ic")),
                    _fmt("mse", (payload.get("metrics") or {}).get("mse")),
                    f"{train.get('start', '?')}..{train.get('end', '?')}",
                )
                return

    def _populate_research(self) -> None:
        table = self.query_one("#research-table", DataTable)
        for run in reversed(self.ledger.list()):
            if run.status != "ok":
                continue
            store = ArtifactStore(run.run_id, self.root)
            for artifact in reversed(store.list()):
                name = Path(artifact.path).name
                if name not in {"sentiment.parquet", "news.parquet"}:
                    continue
                rows = read_table_rows(store, artifact)[:25]
                if name == "sentiment.parquet":
                    table.add_columns("published_at", "label", "score", "model", "text")
                    for row in rows:
                        table.add_row(
                            str(row.get("published_at")),
                            str(row.get("label")),
                            f"{float(row.get('score') or 0.0):+.2f}",
                            str(row.get("model")),
                            str(row.get("text", ""))[:60],
                        )
                else:
                    table.add_columns("published_at", "source", "title", "url")
                    for row in rows:
                        table.add_row(
                            str(row.get("published_at")),
                            str(row.get("source")),
                            str(row.get("title", ""))[:60],
                            str(row.get("url", ""))[:50],
                        )
                return

    def _populate_tiles(self) -> None:
        runs = [run for run in self.ledger.list() if run.status == "ok"]
        tiles = list(self.query(AgentTile))
        if not runs:
            for tile in tiles:
                tile.update_state(TileState())
            return
        run = runs[-1]
        events = EventStream(run.run_id, root=self.root).events()
        states: dict[str, TileState] = {}
        transcript = self.query_one("#transcript", RichLog)
        for event in events:
            if event.agent_id and event.agent_id != "principal":
                state = states.setdefault(
                    event.agent_id,
                    TileState(agent_id=event.agent_id, role=event.name or ""),
                )
                if event.kind == "node.start":
                    state.status = "running"
                elif event.kind == "node.end":
                    state.status = "done"
                elif event.kind == "error":
                    state.status = "failed"
                state.lines.append(_event_line(event))
                artifact_id = (event.payload or {}).get("id")
                if event.kind == "artifact" and artifact_id:
                    state.artifacts.append(str(artifact_id))
            if event.kind in {"token", "node.start", "node.end", "merge", "error"}:
                transcript.write(_event_line(event))
        for index, tile in enumerate(tiles):
            ordered = list(states.values())
            tile.update_state(ordered[index] if index < len(ordered) else TileState())
        self.query_one("#top-strip", StatusStrip).set_state(
            run_id=run.run_id,
            agents=len(states),
        )


def _event_line(event: RunEvent) -> str:
    if event.kind == "token":
        return f"{event.agent_id}: {event.payload.get('text', '')}"
    if event.kind == "merge":
        return f"merge · used {', '.join(event.payload.get('used', []))}"
    if event.kind == "error":
        return f"! {event.payload.get('reason', 'error')}"
    return f"{event.agent_id} {event.name or ''} {event.kind}"


def run_tui(root: str | Path = ".") -> int:
    UpwellApp(root).run()
    return 0
