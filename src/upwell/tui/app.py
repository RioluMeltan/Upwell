"""The Textual app: plate, strips, workspaces, live agents and modals."""

from __future__ import annotations

import contextlib
import json
import os
import tomllib
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical
from textual.widgets import (
    ContentSwitcher,
    DataTable,
    Footer,
    Input,
    OptionList,
    RichLog,
    Sparkline,
    Static,
)
from textual.widgets.option_list import Option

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

from .screens import (
    CommandLineScreen,
    CommandPalette,
    InspectorScreen,
    SweepActionScreen,
)
from .theme import ACCENT, DOWN, MUTED, UP, UPWELL_THEME
from .widgets import (
    AccessForm,
    AgentForm,
    AgentTile,
    CostsForm,
    DataForm,
    KeysForm,
    ModelForm,
    Plate,
    SourcesView,
    StatusStrip,
    TileState,
)

_PERCENT = {"cagr", "max_dd", "cost_drag_ann", "vol_ann", "total_return"}


_WORKSPACES: dict[str, tuple[str, str]] = {
    "1": ("research", "Research"),
    "2": ("grid", "Grid"),
    "3": ("backtest", "Backtest"),
    "4": ("sweep", "Sweep"),
    "5": ("models", "Models"),
    "6": ("runs", "Runs"),
    "7": ("config", "Config"),
    "8": ("claims", "Claims"),
    "9": ("stats", "Stats"),
    "0": ("flows", "Flows"),
}


def _fmt(metric: str, value: Any) -> str:
    if value is None:
        return "n/a"
    if metric in _PERCENT:
        return f"{float(value) * 100:+.2f}%"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _parse_value(raw: str, current: object) -> object:
    """Mirror ``upwell.cli._parse_value`` for the in-app command line."""
    if isinstance(current, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return json.loads(raw)
    return raw


class DoorTable(DataTable):
    """A table whose Enter opens the inspector/sweep door instead of selecting a cell."""

    def action_select_cursor(self) -> None:
        self.app.action_inspect_selected()


class GridView(Vertical):
    def compose(self) -> ComposeResult:
        yield Grid(*[AgentTile(id=f"tile-{index}") for index in range(4)], id="tiles")
        yield Static("─" * 400, id="chat-separator")
        yield RichLog(id="transcript", markup=True)


class BacktestView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("no backtest yet — run `upwell demo`", id="bt-title")
        yield Sparkline([0.0], id="bt-spark")
        yield DoorTable(id="bt-metrics")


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
        yield DoorTable(id="sweep-table")


class StatsView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("stats — ledger totals", id="view-title")
        yield DataTable(id="stats-table")


class FlowsView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("flows — committed decision traces", id="view-title")
        yield Static("", id="flows-message")
        yield DataTable(id="flows-table")


class ClaimsView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("claims — persistent register", id="view-title")
        yield Static(
            "The claims register ships in the phase 6 migration.\n"
            "Claims, pre-registrations, negative results and lessons will share "
            "the hash-chained record envelope and require evidence artifacts.",
            id="claims-message",
        )


class ConfigView(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("settings", id="view-title")
        yield Static("", id="config-summary")
        with Horizontal(id="config-body"):
            yield OptionList(
                Option("Models · provider, model id, endpoint", id="models"),
                Option("Costs · commission, spread, slippage, impact", id="costs"),
                Option("Keys · OS keyring credentials", id="keys"),
                Option("Access · provider keys, extras, services", id="access"),
                Option("Data · feed and corpus", id="data"),
                Option("Agent · workers and animation", id="agent"),
                Option("Sources · venues and capabilities", id="sources"),
                id="config-menu",
            )
            with ContentSwitcher(initial="models", id="config-pane"):
                with Vertical(id="models"):
                    yield ModelForm(id="model-form")
                with Vertical(id="costs"):
                    yield CostsForm(id="costs-form")
                with Vertical(id="keys"):
                    yield KeysForm(id="keys-form")
                with Vertical(id="access"):
                    yield AccessForm(id="access-form")
                with Vertical(id="data"):
                    yield DataForm(id="data-form")
                with Vertical(id="agent"):
                    yield AgentForm(id="agent-form")
                with Vertical(id="sources"):
                    yield SourcesView(id="sources-view")

    def on_mount(self) -> None:
        self.query_one("#config-menu", OptionList).highlighted = 0

    def _select(self, pane_id: str | None) -> None:
        if pane_id:
            self.query_one("#config-pane", ContentSwitcher).current = str(pane_id)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self._select(event.option.id)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self._select(event.option.id)


class UpwellApp(App[None]):
    CSS_PATH = "theme.tcss"
    TITLE = "Upwell"
    AUTO_FOCUS = None
    BINDINGS = [
        Binding("1", "show_research", "research"),
        Binding("2", "show_grid", "grid"),
        Binding("3", "show_backtest", "backtest"),
        Binding("4", "show_sweep", "sweep"),
        Binding("5", "show_models", "models"),
        Binding("6", "show_runs", "runs"),
        Binding("7", "show_config", "config"),
        Binding("8", "show_claims", "claims"),
        Binding("9", "show_stats", "stats"),
        Binding("0", "show_flows", "flows"),
        Binding("ctrl+k", "command_palette", "palette"),
        Binding("colon", "command_line", "command", show=False),
        Binding("enter", "inspect_selected", "inspect", show=False),
        Binding("escape", "show_grid", "back"),
        Binding("q", "quit", "quit"),
    ]

    def __init__(
        self,
        root: str | Path = ".",
        *,
        model_factory: Callable[[Config], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.register_theme(UPWELL_THEME)
        self.theme = "upwell"
        self.root = Path(root)
        self.config = Config.load(self.root)
        self.ledger = Ledger(self.root)
        self._model_factory = model_factory
        self._agent_running = False
        self._pending_prompts: list[str] = []
        self._live_states: dict[str, TileState] = {}
        self._live_run_id: str | None = None
        self._sweep_rows: list[dict[str, Any]] = []
        self.selected_params: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="frame"):
            yield Plate(id="plate", animated=self._animations_enabled())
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
                    yield ClaimsView(id="claims")
                    yield StatsView(id="stats")
                    yield FlowsView(id="flows")
                yield Input(placeholder="❯  Ask Upwell…   (Tab to focus)", id="prompt")
                yield Footer()

    def on_mount(self) -> None:
        self._apply_plate_layout(self.size.width, self.size.height)
        self.refresh_config()
        self._populate_runs()
        self._populate_backtest()
        self._populate_sweep()
        self._populate_models()
        self._populate_research()
        self._populate_stats()
        self._populate_flows()
        self._populate_sources()
        self._populate_plate()
        self._populate_tiles()

    def _animations_enabled(self) -> bool:
        value = self.config.as_dict().get("ui.animations")
        if value is None:
            try:
                table = tomllib.loads((self.root / "upwell.toml").read_text(encoding="utf-8"))
                value = (table.get("ui") or {}).get("animations")
            except Exception:
                value = None
        if value is None:
            env = os.environ.get("UPWELL_ANIMATIONS")
            value = True if env is None else env.strip().lower() not in {"0", "false", "no", "off"}
        return bool(value)

    def on_resize(self, event: Any) -> None:
        self._apply_plate_layout(event.size.width, event.size.height)

    def _apply_plate_layout(self, width: int, height: int) -> None:
        try:
            plate = self.query_one("#plate", Plate)
        except Exception:
            return
        plate.set_class(width < 100, "compact")
        plate.set_class(width < 80 or height < 24, "hidden")
        plate._tick()
        try:
            transcript = self.query_one("#transcript", RichLog)
            # Keep two 2x2 rows at >=14 lines each when the terminal allows it.
            grid_height = max(1, height - 4)
            transcript.styles.height = max(2, min(10, grid_height - 30))
        except Exception:
            pass

    # -- workspaces and config ---------------------------------------------

    def _show(self, name: str) -> None:
        self.query_one("#switcher", ContentSwitcher).current = name
        # Ask Upwell belongs to the Grid workspace only.
        self.query_one("#prompt", Input).display = name == "grid"
        # Leaving focus inside a hidden workspace traps keystrokes in that form.
        self.screen.set_focus(None)

    def _show_workspace(self, key: str) -> None:
        target = _WORKSPACES.get(key)
        if target is None:
            self._write_transcript(f"[red]unknown workspace:[/] {key}")
            return
        self._show(target[0])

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

    def action_show_claims(self) -> None:
        self._show("claims")

    def action_show_stats(self) -> None:
        self._show("stats")

    def action_show_flows(self) -> None:
        self._show("flows")

    def refresh_config(self) -> None:
        self._populate_config()

    def on_config_changed(self, config: Any) -> None:
        """A form saved: apply immediately to the app, plate and every pane."""
        self.config = config
        self._populate_config()
        self._populate_plate()
        self._populate_sources()
        with contextlib.suppress(Exception):
            self.query_one("#plate", Plate).set_animated(self._animations_enabled())

    def reload_config(self) -> None:
        self.config = Config.load(self.root)
        self.refresh_config()
        self._populate_sources()
        self._populate_plate()
        self._write_transcript("[dim]config reloaded from upwell.toml[/]")

    def refresh_workspaces(self) -> None:
        self.refresh_config()
        self._populate_runs()
        self._populate_backtest()
        self._populate_sweep()
        self._populate_models()
        self._populate_research()
        self._populate_stats()
        self._populate_flows()
        self._populate_sources()
        self._populate_plate()

    def _populate_plate(self) -> None:
        runs = self.ledger.list()
        artifacts = sum(len(run.artifacts) for run in runs)
        rag_root = Path(str(self.config.get("rag.root")))
        if not rag_root.is_absolute():
            rag_root = self.root / rag_root
        chunks = rag_root / "corpus" / "chunks.jsonl"
        corpus = "—"
        if chunks.exists():
            line_count = sum(
                1 for line in chunks.read_text(encoding="utf-8").splitlines() if line.strip()
            )
            corpus = f"{line_count:,}"
        self.query_one("#plate", Plate).set_stats(
            {
                "Runs": str(len(runs)),
                "Artifacts": str(artifacts),
                "Feed": str(self.config.get("data.feed")),
                "Model": str(self.config.get("model.provider")),
                "Corpus": corpus,
            }
        )

    # -- command palette and command line ----------------------------------

    def palette_commands(self) -> list[tuple[str, str]]:
        commands = [
            (f"workspace-{key}", f"Switch to {label} ({key})")
            for key, (_, label) in _WORKSPACES.items()
        ]
        commands.extend(
            [
                ("demo-message", "Run demo message"),
                ("reload-config", "Reload config from upwell.toml"),
                ("refresh", "Refresh workspaces"),
            ]
        )
        return commands

    def action_command_palette(self) -> None:
        if len(self.screen_stack) > 1:
            return
        self.push_screen(CommandPalette(self.palette_commands()))

    def action_command_line(self) -> None:
        if len(self.screen_stack) > 1:
            return
        self.push_screen(CommandLineScreen())

    def run_palette_command(self, command_id: str) -> None:
        if command_id.startswith("workspace-"):
            self._show_workspace(command_id.split("-", 1)[1])
            return
        if command_id == "demo-message":
            self._write_transcript(
                f"[{ACCENT}]demo[/] run `upwell demo` to seed offline backtests; "
                "Backtest, Sweep and Stats update from the ledger"
            )
            return
        if command_id == "reload-config":
            self.reload_config()
            return
        if command_id == "refresh":
            self.refresh_workspaces()
            self._write_transcript("[dim]workspaces refreshed[/]")
            return
        self._write_transcript(f"[red]unknown palette command:[/] {command_id}")

    def run_command_line(self, text: str) -> None:
        command = text.strip()
        if command.startswith(":"):
            command = command[1:].strip()
        if not command:
            return
        if command in _WORKSPACES:
            self._show_workspace(command)
            return
        parts = command.split()
        if parts[:2] == ["config", "set"]:
            if len(parts) < 4:
                self._write_transcript("[red]usage:[/] config set <key> <value>")
                return
            key = parts[2]
            raw = " ".join(parts[3:])
            try:
                current = self.config.get(key)
                parsed = _parse_value(raw, current)
                updated = self.config.with_value(key, parsed)
                path = updated.save(self.root)
            except (UpwellError, ValueError, OSError) as exc:
                self._write_transcript(f"[red]config set failed:[/] {exc}")
                return
            self.config = updated
            self.refresh_config()
            self._write_transcript(f"[{ACCENT}]saved[/] {key} = {parsed!r} → {path.name}")
            return
        if command in {"config reload", "reload", "reload config"}:
            self.reload_config()
            return
        self._write_transcript(f"[red]unknown command:[/] {command}")

    # -- prompt / live agent worker ----------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        transcript = self._transcript()
        transcript.write(f"[{ACCENT}]▸ you[/] {text}")
        if self._agent_running:
            self._pending_prompts.append(text)
            transcript.write(f"[dim]queued — {len(self._pending_prompts)} waiting[/]")
            return
        self._dispatch_prompt(text)

    def _dispatch_prompt(self, text: str) -> None:
        transcript = self._transcript()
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
            self._start_next_prompt()
            return
        self._agent_running = True
        transcript.write("[dim]delegating…[/]")
        self.run_worker(
            partial(self._agent_work, text, model),
            thread=True,
            name="agent",
        )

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

    def _start_next_prompt(self) -> None:
        if self._pending_prompts and not self._agent_running:
            text = self._pending_prompts.pop(0)
            self._dispatch_prompt(text)

    def _agent_idle(self) -> None:
        self._agent_running = False
        self._start_next_prompt()

    # -- modal actions ------------------------------------------------------

    def action_inspect_selected(self) -> None:
        if len(self.screen_stack) > 1:
            return
        current = self.query_one("#switcher", ContentSwitcher).current
        if current == "backtest":
            self.push_screen(InspectorScreen(self._latest_result_details()))
        elif current == "sweep":
            self.push_screen(SweepActionScreen(self._sweep_row_at_cursor()))

    def _sweep_row_at_cursor(self) -> dict[str, Any] | None:
        if not self._sweep_rows:
            return None
        table = self.query_one("#sweep-table", DataTable)
        index = getattr(table, "cursor_row", 0)
        if not isinstance(index, int) or index < 0 or index >= len(self._sweep_rows):
            index = 0
        return self._sweep_rows[index]

    def use_sweep_params(self, row: dict[str, Any]) -> None:
        raw = row.get("params")
        if isinstance(raw, str):
            try:
                parsed: Any = json.loads(raw)
            except json.JSONDecodeError:
                parsed = raw
        else:
            parsed = raw
        self.selected_params = parsed if isinstance(parsed, dict) else {"params": parsed}
        self._write_transcript(
            f"[{ACCENT}]sweep[/] trial {row.get('trial')} params selected: "
            f"{json.dumps(self.selected_params, sort_keys=True, default=str)}"
        )

    def _begin_live_run(self, run_id: str) -> None:
        self._live_run_id = run_id
        self._live_states = {}
        self.query_one("#top-strip", StatusStrip).set_state(run_id=run_id, agents=0)
        for tile in self.query(AgentTile):
            tile.update_state(TileState())

    def _on_live_event(self, event: RunEvent) -> None:
        transcript = self._transcript()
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
        transcript = self._transcript()
        transcript.write(
            f"[{ACCENT}]✓ run {result.get('run_id')}[/] · "
            f"{len(result.get('results', []))} worker(s)"
        )
        self._populate_runs()
        self._populate_backtest()
        self._populate_sweep()
        self._populate_models()
        self._populate_plate()
        self._populate_stats()
        self._populate_flows()

    def _agent_failed(self, message: str) -> None:
        self._transcript().write(f"[red]agent failed:[/] {message}")

    # -- data --------------------------------------------------------------

    def _transcript(self) -> RichLog:
        return self.query_one("#transcript", RichLog)

    def _write_transcript(self, text: str) -> None:
        self._transcript().write(text)

    def _populate_config(self) -> None:
        summary = self.query_one("#config-summary", Static)
        summary.update(
            f"model: {self.config.get('model.provider')} · {self.config.get('model.name')}"
            f"   feed: {self.config.get('data.feed')}"
            f"   workers: {self.config.get('agent.max_workers')}"
        )
        for form_type in (ModelForm, CostsForm, KeysForm, AccessForm, DataForm, AgentForm):
            try:
                self.query_one(form_type).sync_from_config()
            except Exception:
                continue

    def _populate_sources(self) -> None:
        try:
            sources = Toolbox(self.root).sources()
        except Exception:
            sources = []
        self.query_one(SourcesView).set_sources(sources)

    def _populate_runs(self) -> None:
        table = self.query_one("#runs-table", DataTable)
        table.clear(columns=True)
        table.add_columns("run", "status", "task", "finished", "calls")
        for run in self.ledger.list()[-20:]:
            table.add_row(
                run.run_id,
                run.status,
                run.task or "",
                run.finished_at or "—",
                str(run.calls),
            )

    def _latest_result_details(self) -> dict[str, Any] | None:
        for run in reversed(self.ledger.list()):
            if run.status != "ok":
                continue
            store = ArtifactStore(run.run_id, self.root)
            for artifact in reversed(store.list()):
                if Path(artifact.path).name == "result.json":
                    result = store.read_json(artifact.id)
                    return {
                        "run_id": run.run_id,
                        "artifact_id": artifact.id,
                        "path": artifact.path,
                        "sha256": artifact.sha256,
                        "metrics": result.get("metrics", {}),
                        "provenance": artifact.provenance.to_dict(),
                        "result": result,
                    }
        return None

    def _latest_result(self) -> tuple[str, dict[str, Any]] | None:
        details = self._latest_result_details()
        if details is None:
            return None
        return details["run_id"], details["result"]

    def _populate_backtest(self) -> None:
        table = self.query_one("#bt-metrics", DataTable)
        table.clear(columns=True)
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
        table.add_columns("metric", "value")
        for key in ("sharpe", "cagr", "vol_ann", "max_dd", "cost_drag_ann", "psr", "n_trades"):
            table.add_row(key, _fmt(key, result["metrics"].get(key)))
        store = ArtifactStore(run_id, self.root)
        curve = [float(row["equity"]) for row in read_table_rows(store, result["equity"])]
        spark = self.query_one("#bt-spark", Sparkline)
        spark.data = curve
        if len(curve) >= 2 and curve[-1] > curve[0]:
            spark.styles.color = UP
        elif len(curve) >= 2 and curve[-1] < curve[0]:
            spark.styles.color = DOWN
        else:
            spark.styles.color = MUTED

    def _populate_sweep(self) -> None:
        table = self.query_one("#sweep-table", DataTable)
        table.clear(columns=True)
        self._sweep_rows = []
        table.add_columns("trial", "params", "sharpe", "dsr", "max_dd", "cost_drag")
        for run in reversed(self.ledger.list()):
            if run.status != "ok":
                continue
            store = ArtifactStore(run.run_id, self.root)
            for artifact in reversed(store.list()):
                if Path(artifact.path).name != "sweep_trials.parquet":
                    continue
                for row in read_table_rows(store, artifact)[:20]:
                    self._sweep_rows.append(dict(row))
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
        table.clear(columns=True)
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
        table.clear(columns=True)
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

    def _populate_stats(self) -> None:
        table = self.query_one("#stats-table", DataTable)
        table.clear(columns=True)
        table.add_columns("metric", "value")
        runs = self.ledger.list()
        tokens = sum(
            int((run.tokens or {}).get("in", 0) or 0) + int((run.tokens or {}).get("out", 0) or 0)
            for run in runs
        )
        spend = sum(float(run.spend_usd or 0.0) for run in runs)
        rows = [
            ("runs", str(len(runs))),
            ("artifacts", str(sum(len(run.artifacts) for run in runs))),
            ("calls", str(sum(int(run.calls or 0) for run in runs))),
            ("spend", f"${spend:.4f}"),
            ("tokens", f"{tokens:,}"),
        ]
        for label, value in rows:
            table.add_row(label, value)

    def _populate_flows(self) -> None:
        table = self.query_one("#flows-table", DataTable)
        message = self.query_one("#flows-message", Static)
        table.clear(columns=True)
        table.add_columns("flow", "path", "bytes")
        flows_dir = self.root / "flows"
        files = (
            sorted(flows_dir.glob("*.json"), key=lambda path: path.name.lower())
            if flows_dir.is_dir()
            else []
        )
        if not files:
            message.update("no flows committed — add JSON decision traces under flows/")
            table.display = False
            return
        message.update(f"{len(files)} flow file(s) under flows/")
        table.display = True
        for path in files:
            table.add_row(
                path.stem,
                path.relative_to(self.root).as_posix(),
                str(path.stat().st_size),
            )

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
        transcript = self._transcript()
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
