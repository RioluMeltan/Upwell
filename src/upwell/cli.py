"""The CLI: tool verbs generated from one spec, plus demo/repro/config/tui."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path

from upwell import __version__
from upwell.config import Config
from upwell.domain.core.errors import UpwellError
from upwell.mcp.registry import TOOLS
from upwell.mcp.toolbox import Toolbox


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="upwell",
        description="A quant research harness for the terminal.",
    )
    parser.add_argument("--version", action="version", version=f"upwell {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    for spec in TOOLS:
        spec.add_to(subparsers)

    subparsers.add_parser(
        "demo",
        help="run two offline backtests on the bundled fixture",
        description="Run an equity and a crypto momentum backtest with no keys or network.",
    )
    repro = subparsers.add_parser("repro", help="replay a run and compare every hash")
    repro.add_argument("run_id")
    config = subparsers.add_parser("config", help="show config and where each value came from")
    config_actions = config.add_subparsers(dest="config_action", required=True)
    config_actions.add_parser("show", help="print every key and its winning layer")
    explain = config_actions.add_parser("explain", help="explain one key")
    explain.add_argument("key")
    set_value = config_actions.add_parser("set", help="write one key to upwell.toml")
    set_value.add_argument("key")
    set_value.add_argument("value")

    models = subparsers.add_parser("models", help="list model providers and the configured one")
    model_actions = models.add_subparsers(dest="models_action", required=True)
    model_actions.add_parser("list", help="presets, configured model and key source")

    agent = subparsers.add_parser("agent", help="plan, delegate and report with a live model")
    agent.add_argument("prompt", nargs="+")
    agent.add_argument("--as-of", required=True, help="the point-in-time cursor")
    agent.add_argument("--max-workers", type=int, default=None)

    sources = subparsers.add_parser("sources", help="list configured data sources")
    source_actions = sources.add_subparsers(dest="sources_action", required=True)
    source_actions.add_parser("list", help="show live/offline sources and their capabilities")

    subparsers.add_parser("tui", help="open the terminal UI")
    return parser


def _tui_available() -> bool:
    return find_spec("textual") is not None


def _run_tui() -> int:
    if not _tui_available():
        print('upwell: the TUI needs the [tui] extra: pip install "upwell[tui]"', file=sys.stderr)
        return 2
    from upwell.tui.app import run_tui

    return run_tui()


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command is None:
            if sys.stdout.isatty() and _tui_available():
                return _run_tui()
            parser.print_help()
            return 0
        if args.command == "demo":
            from upwell.demo import run_demo

            run_demo(Path.cwd())
            return 0
        if args.command == "repro":
            from upwell.repro import run_repro

            return 0 if run_repro(args.run_id, Path.cwd())["match"] else 1
        if args.command == "config":
            config = Config.load(Path.cwd())
            if args.config_action == "show":
                print(json.dumps(config.as_dict(), indent=2))
            elif args.config_action == "set":
                current = config.get(args.key)
                config = config.with_value(args.key, _parse_value(args.value, current))
                path = config.save(Path.cwd())
                print(json.dumps({"saved": str(path), **config.explain(args.key)}, indent=2))
            else:
                print(json.dumps(config.explain(args.key), indent=2))
            return 0
        if args.command == "models":
            from upwell.agent.keys import KeyStore
            from upwell.agent.llm import ModelSettings
            from upwell.agent.providers import PRESETS

            config = Config.load(Path.cwd())
            settings = ModelSettings.from_config(config)
            source = KeyStore().source(settings.provider, settings.api_key_env)
            payload = {
                "configured": {
                    "provider": settings.provider,
                    "model": settings.model,
                    "base_url": settings.base_url,
                    "api_key_env": settings.api_key_env,
                    "key_source": source,
                },
                "presets": [
                    {
                        "id": preset.id,
                        "label": preset.label,
                        "base_url": preset.base_url,
                        "default_model": preset.default_model,
                        "requires_key": preset.requires_key,
                        "local": preset.local,
                    }
                    for preset in PRESETS.values()
                ],
            }
            print(json.dumps(payload, indent=2))
            return 0
        if args.command == "agent":
            from upwell.agent.graph import Agent
            from upwell.agent.llm import build_model
            from upwell.agent.stream import EventStream

            toolbox = Toolbox(Path.cwd())
            run = toolbox.open_run("agent")
            stream = EventStream(run.run_id, root=Path.cwd())
            model = build_model(toolbox.config)
            workers = args.max_workers or int(toolbox.config.get("agent.max_workers"))
            agent = Agent(model, toolbox, stream, max_workers=workers)
            result = agent.run(" ".join(args.prompt), as_of=args.as_of, run_id=run.run_id)
            toolbox.finish("ok")
            print(json.dumps(result, indent=2, default=str))
            return 0
        if args.command == "sources":
            toolbox = Toolbox(Path.cwd())
            print(json.dumps({"sources": toolbox.sources()}, indent=2))
            return 0
        if args.command == "tui":
            return _run_tui()

        toolbox = Toolbox(Path.cwd())
        toolbox.open_run(f"upwell {args.command}")
        result = args.tool.dispatch(toolbox, args)
        toolbox.finish("ok")
        print(json.dumps(result, indent=2, default=str))
        return 0
    except UpwellError as exc:
        print(f"upwell: {exc}", file=sys.stderr)
        return 2


def _parse_value(raw: str, current: object) -> object:
    if isinstance(current, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return json.loads(raw)
    return raw


if __name__ == "__main__":
    raise SystemExit(main())
