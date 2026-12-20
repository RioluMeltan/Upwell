"""The CLI: tool verbs generated from one spec, plus demo/repro/config/tui."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path

from upwell import __version__
from upwell.config import Config
from upwell.domain.core.errors import ToolUnavailable, UpwellError
from upwell.mcp.registry import TOOLS
from upwell.mcp.toolbox import Toolbox
from upwell.requirements import (
    get_requirement,
    probe_requirement,
    remove_credential,
    set_credential,
    status,
    status_for_tool,
    tool_disabled_result,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="upwell",
        description="A quant research harness for the terminal.",
    )
    parser.add_argument("--version", action="version", version=f"Upwell {__version__}")
    parser.add_argument(
        "--no-setup",
        action="store_true",
        help="skip the first-run setup wizard",
    )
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

    credentials = subparsers.add_parser(
        "credentials", help="list, set, test or remove non-model access credentials"
    )
    credential_actions = credentials.add_subparsers(dest="credentials_action", required=True)
    credential_list = credential_actions.add_parser("list", help="list every access requirement")
    credential_list.add_argument("--json", action="store_true")
    for action_name, action_help in (
        ("set", "store one credential in the OS keyring (hidden prompt)"),
        ("test", "make one cheap authenticated provider call"),
        ("remove", "remove the stored keyring credential"),
    ):
        action_parser = credential_actions.add_parser(action_name, help=action_help)
        action_parser.add_argument("id", help="requirement id from `upwell credentials list`")

    agent = subparsers.add_parser("agent", help="plan, delegate and report with a live model")
    agent.add_argument("prompt", nargs="+")
    agent.add_argument("--as-of", required=True, help="the point-in-time cursor")
    agent.add_argument("--max-workers", type=int, default=None)

    sources = subparsers.add_parser("sources", help="list configured data sources")
    source_actions = sources.add_subparsers(dest="sources_action", required=True)
    source_actions.add_parser("list", help="show live/offline sources and their capabilities")

    bench_cmd = subparsers.add_parser(
        "bench", help="measure the tool, backtest and rolling-kernel latency floor"
    )
    bench_cmd.add_argument(
        "--kernel",
        action="store_true",
        default=True,
        help="time the rolling kernel paths (included by default)",
    )

    subparsers.add_parser("setup", help="run the first-run setup wizard")

    records_cmd = subparsers.add_parser("records", help="verify the persistent record chain")
    records_actions = records_cmd.add_subparsers(dest="records_action", required=True)
    records_actions.add_parser("verify", help="walk the hash chain and check every record")

    skills_cmd = subparsers.add_parser("skills", help="skill registry checks")
    skills_actions = skills_cmd.add_subparsers(dest="skills_action", required=True)
    skills_actions.add_parser("check", help="validate bundled and project skills")

    install = subparsers.add_parser(
        "install", help="install bundled skills or the retrieval corpus"
    )
    install_actions = install.add_subparsers(dest="install_action", required=True)
    skills_install = install_actions.add_parser(
        "skills", help="copy bundled skills into a project or user skills directory"
    )
    skills_install.add_argument(
        "names",
        nargs="*",
        help="skill names to install (default: all bundled skills)",
    )
    skills_install.add_argument(
        "--root",
        default=".",
        help="project root; skills are written under <root>/.upwell/skills",
    )
    skills_install.add_argument(
        "--user",
        action="store_true",
        help="install under ~/.config/upwell/skills instead of a project",
    )
    skills_install.add_argument(
        "--force",
        action="store_true",
        help="replace already installed skill directories",
    )
    corpus = install_actions.add_parser("corpus", help="fetch and embed the RAG corpus")
    profiles = corpus.add_mutually_exclusive_group()
    profiles.add_argument("--essential", action="store_const", const="essential", dest="profile")
    profiles.add_argument("--standard", action="store_const", const="standard", dest="profile")
    profiles.add_argument("--all", action="store_const", const="all", dest="profile")
    corpus.add_argument(
        "--source",
        action="append",
        choices=["statsmodels", "nist", "sklearn", "sec"],
        help="repeatable; overrides the profile",
    )
    corpus.add_argument("--limit", type=int, default=200)
    corpus.add_argument("--no-embed", action="store_true")
    corpus.add_argument(
        "--root",
        default=".",
        help="project root; corpus and index are written under <root>/rag",
    )

    doctor = subparsers.add_parser("doctor", help="check the environment and optional components")
    doctor.add_argument("--json", action="store_true", help="print the report as JSON")

    subparsers.add_parser("tui", help="open the terminal UI")
    return parser


def _tui_available() -> bool:
    return find_spec("textual") is not None


def _run_tui() -> int:
    if not _tui_available():
        print('Upwell: the TUI needs the [tui] extra: pip install "upwell[tui]"', file=sys.stderr)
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
                if not args.no_setup:
                    from upwell.setup import is_first_run, run_setup

                    if is_first_run():
                        run_setup()
                return _run_tui()
            if sys.stdout.isatty() and not args.no_setup:
                from upwell.setup import is_first_run, run_setup

                if is_first_run():
                    run_setup()
            parser.print_help()
            return 0
        if args.command == "setup":
            from upwell.setup import is_interactive, run_setup

            if not is_interactive():
                print("Upwell: setup is interactive; run it in a terminal", file=sys.stderr)
                return 2
            run_setup()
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
        if args.command == "credentials":
            return _run_credentials(args)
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
        if args.command == "bench":
            from upwell.limits import bench

            print(json.dumps(bench(Path.cwd()), indent=2))
            return 0
        if args.command == "install":
            if args.install_action == "skills":
                from upwell.install import install_skills

                result = install_skills(
                    Path(args.root),
                    names=args.names,
                    user=args.user,
                    force=args.force,
                    out=lambda _: None,
                )
                print(json.dumps(result, indent=2))
                return 0
            from upwell.install import install_corpus

            result = install_corpus(
                Path(args.root),
                profile=args.profile or "essential",
                sources=args.source,
                limit=args.limit,
                embed=not args.no_embed,
            )
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "doctor":
            try:
                from upwell.doctor import run_doctor

                report = run_doctor(Path.cwd())
            except Exception as exc:
                print(f"Upwell: doctor failed: {exc}", file=sys.stderr)
                return 2
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                for check in report["checks"]:
                    mark = "[ok]" if check["ok"] else "[--]"
                    kind = "required" if check["required"] else "optional"
                    print(f"{mark} {check['name']} ({kind}): {check['detail']}")
                print(report["summary"])
            return 0 if report["ok"] else 1
        if args.command == "tui":
            return _run_tui()
        if args.command == "records":
            toolbox = Toolbox(Path.cwd())
            toolbox.open_run("records verify")
            result = toolbox.records_verify()
            ok = bool(result.get("ok", False))
            toolbox.finish("ok" if ok else "error")
            print(json.dumps(result, indent=2, default=str))
            return 0 if ok else 1
        if args.command == "skills":
            toolbox = Toolbox(Path.cwd())
            toolbox.open_run("skills check")
            result = toolbox.skill(action="check")
            ok = bool(result.get("ok", False))
            toolbox.finish("ok" if ok else "error")
            print(json.dumps(result, indent=2, default=str))
            return 0 if ok else 1

        tool_name = args.tool.name
        gate = status_for_tool(tool_name, root=Path.cwd())
        if gate is not None and not gate[1].ready:
            print(json.dumps(tool_disabled_result(tool_name, gate), indent=2), file=sys.stderr)
            return 1
        toolbox = Toolbox(Path.cwd())
        toolbox.open_run(f"Upwell {args.command}")
        result = args.tool.dispatch(toolbox, args)
        toolbox.finish("ok")
        print(json.dumps(result, indent=2, default=str))
        return 0
    except ToolUnavailable as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1
    except UpwellError as exc:
        print(f"Upwell: {exc}", file=sys.stderr)
        return 2


def _run_credentials(args: argparse.Namespace) -> int:
    action = args.credentials_action
    root = Path.cwd()
    if action == "list":
        items = status(root)
        if args.json:
            print(json.dumps([item.to_dict() for item in items], indent=2))
        else:
            for item in items:
                mark = "✓" if item.ready else "!"
                print(f"{mark} {item.id:<16} {item.state:<15} {item.label:<30} {item.detail}")
                if not item.ready and item.setup_hint:
                    print(f"    setup: {item.setup_hint}")
        return 0
    req = get_requirement(args.id)
    if req is None:
        print(f"Upwell: unknown requirement: {args.id}", file=sys.stderr)
        return 1
    if action == "set":
        if req.kind not in {"key", "multi_key", "header"}:
            print(f"Upwell: {req.id} does not store a credential", file=sys.stderr)
            return 1
        values: dict[str, str] = {}
        for variable in req.env:
            try:
                value = getpass.getpass(f"{variable}: ")
            except Exception as exc:
                print(f"Upwell: could not read {variable}: {exc}", file=sys.stderr)
                return 1
            if not value.strip():
                print(f"Upwell: missing value for {variable}", file=sys.stderr)
                return 1
            values[variable] = value.strip()
        try:
            item = set_credential(req.id, values, root=root)
        except Exception as exc:
            print(f"Upwell: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(item.to_dict(), indent=2))
        return 0
    if action == "test":
        ok, detail = probe_requirement(req.id, root=root)
        if not ok:
            print(f"Upwell: {detail}", file=sys.stderr)
            return 1
        print(json.dumps({"id": req.id, "ok": True, "detail": detail}, indent=2))
        return 0
    if action == "remove":
        try:
            item = remove_credential(req.id, root=root)
        except Exception as exc:
            print(f"Upwell: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(item.to_dict(), indent=2))
        return 0
    return 1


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
