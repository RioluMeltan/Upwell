"""One frozen registry for every credential, extra and service outside model keys."""

from __future__ import annotations

import contextlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import wraps
from importlib.util import find_spec as import_find_spec
from pathlib import Path
from typing import Any

from upwell._optional import require
from upwell.agent.keys import KeyStore
from upwell.config import Config, remove_saved_override, saved_overrides
from upwell.domain.core.errors import ConfigError, ToolUnavailable

READY_STATES = frozenset({"ready", "keyless"})
_KEYRING_ACCOUNTS = {"sec-ua": "sec"}
_SEC_CONFIG_KEY = "sources.sec_user_agent"


@dataclass(frozen=True, slots=True)
class RequirementContext:
    root: Path
    environ: Mapping[str, str]
    config: Config | None
    key_store: KeyStore
    find_spec: Callable[[str], Any]


@dataclass(frozen=True, slots=True)
class Requirement:
    id: str
    label: str
    kind: str
    env: tuple[str, ...]
    extra: str | None
    unlocks: tuple[str, ...]
    check: Callable[[RequirementContext], tuple[str, str]]
    setup_hint: str


@dataclass(frozen=True, slots=True)
class Status:
    id: str
    label: str
    kind: str
    state: str
    detail: str
    setup_hint: str
    env: tuple[str, ...]
    extra: str | None
    unlocks: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return self.state in READY_STATES

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "state": self.state,
            "detail": self.detail,
            "setup_hint": self.setup_hint,
            "env": list(self.env),
            "extra": self.extra,
            "unlocks": list(self.unlocks),
        }


def _keyring_account(req: Requirement) -> str:
    return _KEYRING_ACCOUNTS.get(req.id, req.id)


def _keyring_get(ctx: RequirementContext, req: Requirement) -> str | None:
    try:
        value = ctx.key_store.get(_keyring_account(req), None)
    except Exception:
        return None
    if isinstance(value, str) and value.strip():
        return value
    return None


def _has_module(ctx: RequirementContext, module: str) -> bool:
    try:
        return ctx.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _rag_root(ctx: RequirementContext) -> Path:
    value = "rag"
    if ctx.config is not None:
        with contextlib.suppress(Exception):
            value = str(ctx.config.get("rag.root") or "rag")
    root = Path(value)
    return root if root.is_absolute() else ctx.root / root


def _env_or_keyring_check(
    env: tuple[str, ...],
    account: str,
    *,
    multi: bool = False,
    config_key: str | None = None,
) -> Callable[[RequirementContext], tuple[str, str]]:
    def check(ctx: RequirementContext) -> tuple[str, str]:
        if multi:
            env_values = {name: ctx.environ.get(name, "").strip() for name in env}
            if all(env_values.values()):
                return "ready", f"key from env: {' + '.join(env)}"
            if any(env_values.values()):
                return "missing_key", f"needs {' + '.join(env)} — set it in Settings → Access"
            try:
                raw = ctx.key_store.get(account, None)
            except Exception:
                raw = None
            if raw:
                try:
                    parsed = json.loads(raw)
                except (TypeError, ValueError):
                    parsed = None
                if isinstance(parsed, dict) and all(
                    str(parsed.get(name) or "").strip() for name in env
                ):
                    return "ready", f"key from keyring upwell/{account}"
            return "missing_key", f"needs {' + '.join(env)} — set it in Settings → Access"

        variable = env[0]
        if ctx.environ.get(variable, "").strip():
            return "ready", f"key from env:{variable}"
        try:
            stored = ctx.key_store.get(account, None)
        except Exception:
            stored = None
        if isinstance(stored, str) and stored.strip():
            return "ready", f"key from keyring upwell/{account}"
        if config_key and ctx.config is not None:
            with contextlib.suppress(Exception):
                value = str(ctx.config.get(config_key) or "").strip()
                if value:
                    return "ready", f"key from upwell.toml ({config_key})"
        return "missing_key", f"needs {variable} — set it in Settings → Access"

    return check


def _extra_check(modules: tuple[str, ...]) -> Callable[[RequirementContext], tuple[str, str]]:
    def check(ctx: RequirementContext) -> tuple[str, str]:
        missing = [module for module in modules if not _has_module(ctx, module)]
        if missing:
            return "missing_extra", f"not installed: {', '.join(missing)}"
        return "ready", "installed"

    return check


def _semantic_rag_check(ctx: RequirementContext) -> tuple[str, str]:
    if not _has_module(ctx, "fastembed"):
        return "missing_extra", "not installed: fastembed"
    meta_path = _rag_root(ctx) / "index" / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "missing_extra", "fastembed installed; index not built with fastembed"
    backend = str(meta.get("backend") or "") if isinstance(meta, dict) else ""
    if backend != "fastembed":
        return "missing_extra", f"index backend is {backend or 'missing'}; rebuild with fastembed"
    return "ready", "fastembed index ready"


def _corpus_check(ctx: RequirementContext) -> tuple[str, str]:
    rag_root = _rag_root(ctx)
    chunks = rag_root / "corpus" / "chunks.jsonl"
    meta = rag_root / "index" / "meta.json"
    if not chunks.is_file():
        return (
            "missing_extra",
            f"corpus missing at {chunks}; run `upwell install corpus --essential`",
        )
    try:
        count = sum(1 for line in chunks.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        count = 0
    if not meta.is_file():
        return (
            "missing_extra",
            f"{count} chunks; index metadata missing at {meta}; "
            "run `upwell install corpus --essential`",
        )
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    parts: list[str] = []
    if isinstance(data, dict):
        if "n" in data:
            parts.append(f"n={data['n']}")
        if data.get("backend"):
            parts.append(f"backend={data['backend']}")
    suffix = ", ".join(parts) if parts else "index metadata present"
    return "ready", f"{count} chunks; {suffix}"


def _keyring_check(ctx: RequirementContext) -> tuple[str, str]:
    del ctx
    try:
        keyring = require("keyring", extra="agent")
    except Exception:
        return "unreachable", "keyring unavailable; keys come from env vars"
    service = "upwell-selfcheck"
    account = "probe"
    try:
        keyring.set_password(service, account, "ok")
        read_back = keyring.get_password(service, account)
        with contextlib.suppress(Exception):
            keyring.delete_password(service, account)
    except Exception as exc:
        return "unreachable", f"keyring backend unavailable ({type(exc).__name__}); use env vars"
    if read_back != "ok":
        return "unreachable", "keyring read-back failed; use env vars"
    return "ready", "OS keyring read-back write works"


def _keyless_check(ctx: RequirementContext) -> tuple[str, str]:
    del ctx
    return "keyless", "no setup needed"


_CORE_UNLOCKS = (
    "artifact",
    "exec",
    "backtest",
    "sweep",
    "walkforward",
    "leakage_check",
    "limits",
    "knowledge",
    "sentiment",
    "fit",
    "predict",
    "forecast",
    "memory",
    "skill",
    "flow",
    "debate",
    "stats",
    "factors",
    "factor_eval",
    "optimize",
    "rebalance",
    "risk",
    "monte_carlo",
    "order",
    "account",
    "delegate",
)

REQUIREMENTS: tuple[Requirement, ...] = (
    Requirement(
        "alpaca",
        "Alpaca equity",
        "multi_key",
        ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"),
        None,
        (),
        _env_or_keyring_check(("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"), "alpaca", multi=True),
        "upwell credentials set alpaca (or set both ALPACA_* env vars)",
    ),
    Requirement(
        "fred",
        "FRED macro",
        "key",
        ("FRED_API_KEY",),
        None,
        ("macro",),
        _env_or_keyring_check(("FRED_API_KEY",), "fred"),
        "upwell credentials set fred",
    ),
    Requirement(
        "sec-ua",
        "SEC EDGAR filings",
        "header",
        ("SEC_USER_AGENT",),
        None,
        ("filings",),
        _env_or_keyring_check(("SEC_USER_AGENT",), "sec", config_key=_SEC_CONFIG_KEY),
        "set SEC_USER_AGENT or config sources.sec_user_agent",
    ),
    Requirement(
        "sources-extra",
        "Alpaca adapter",
        "extra",
        (),
        "sources",
        (),
        _extra_check(("alpaca", "ccxt")),
        'pip install "upwell[sources]"',
    ),
    Requirement(
        "sentiment-extra",
        "FinBERT sentiment",
        "extra",
        (),
        "sentiment",
        (),
        _extra_check(("transformers", "torch")),
        'pip install "upwell[sentiment]" (first call downloads the model)',
    ),
    Requirement(
        "models-extra",
        "XGBoost / LightGBM / scikit-learn",
        "extra",
        (),
        "models",
        (),
        _extra_check(("xgboost", "lightgbm", "sklearn")),
        'pip install "upwell[models]"',
    ),
    Requirement(
        "mcp-extra",
        "MCP servers",
        "extra",
        (),
        "mcp",
        (),
        _extra_check(("fastmcp",)),
        'pip install "upwell[mcp]"',
    ),
    Requirement(
        "semantic-rag",
        "Semantic retrieval",
        "extra",
        (),
        "rag",
        (),
        _semantic_rag_check,
        "uv add --optional rag fastembed; rebuild the index with --backend fastembed",
    ),
    Requirement(
        "keyring",
        "OS keyring",
        "service",
        (),
        None,
        (),
        _keyring_check,
        "install keyrings.alt on headless Linux",
    ),
    Requirement(
        "corpus",
        "Corpus build",
        "service",
        (),
        None,
        (),
        _corpus_check,
        "upwell install corpus --essential",
    ),
    Requirement(
        "market-data",
        "Demo & Binance market data",
        "none",
        (),
        None,
        ("bars", "calendar", "universe"),
        _keyless_check,
        "",
    ),
    Requirement(
        "public-text",
        "Public news, web & social",
        "none",
        (),
        None,
        ("news", "web_fetch", "social"),
        _keyless_check,
        "",
    ),
    Requirement(
        "core-tools",
        "Offline research core",
        "none",
        (),
        None,
        _CORE_UNLOCKS,
        _keyless_check,
        "",
    ),
)

BY_ID: dict[str, Requirement] = {requirement.id: requirement for requirement in REQUIREMENTS}


def _context(
    root: str | Path = ".",
    *,
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
    find_spec: Callable[[str], Any] | None = None,
) -> RequirementContext:
    root_path = Path(root)
    env = dict(environ) if environ is not None else dict(os.environ)
    if config is None:
        try:
            config = Config.load(root_path, env=env)
        except Exception:
            config = None
    store = key_store if key_store is not None else KeyStore(environ=env)
    return RequirementContext(
        root=root_path,
        environ=env,
        config=config,
        key_store=store,
        find_spec=find_spec or import_find_spec,
    )


def _evaluate(req: Requirement, ctx: RequirementContext) -> Status:
    try:
        state, detail = req.check(ctx)
    except Exception as exc:
        state, detail = "unreachable", f"check failed: {type(exc).__name__}: {exc}"
    return Status(
        id=req.id,
        label=req.label,
        kind=req.kind,
        state=state,
        detail=detail,
        setup_hint=req.setup_hint,
        env=req.env,
        extra=req.extra,
        unlocks=req.unlocks,
    )


def get_requirement(req_id: str) -> Requirement | None:
    return BY_ID.get(req_id)


def status(
    root: str | Path = ".",
    *,
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
    find_spec: Callable[[str], Any] | None = None,
) -> list[Status]:
    ctx = _context(root, environ=environ, config=config, key_store=key_store, find_spec=find_spec)
    return [_evaluate(req, ctx) for req in REQUIREMENTS]


def status_map(
    root: str | Path = ".",
    *,
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
    find_spec: Callable[[str], Any] | None = None,
) -> dict[str, Status]:
    return {
        item.id: item
        for item in status(
            root,
            environ=environ,
            config=config,
            key_store=key_store,
            find_spec=find_spec,
        )
    }


def status_for_requirement(
    req: Requirement | str,
    root: str | Path = ".",
    *,
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
    find_spec: Callable[[str], Any] | None = None,
) -> Status:
    requirement = get_requirement(req) if isinstance(req, str) else req
    if requirement is None:
        raise ConfigError(f"unknown requirement: {req}")
    ctx = _context(root, environ=environ, config=config, key_store=key_store, find_spec=find_spec)
    return _evaluate(requirement, ctx)


def _resolved_values(
    req: Requirement, ctx: RequirementContext
) -> tuple[dict[str, str] | None, str | None]:
    if req.kind == "multi_key":
        env_values = {name: ctx.environ.get(name, "").strip() for name in req.env}
        if all(env_values.values()):
            return env_values, f"env: {' + '.join(req.env)}"
        if any(env_values.values()):
            return None, None
        try:
            raw = ctx.key_store.get(_keyring_account(req), None)
        except Exception:
            raw = None
        if raw:
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                values = {name: str(parsed.get(name) or "").strip() for name in req.env}
                if all(values.values()):
                    return values, f"keyring upwell/{_keyring_account(req)}"
        return None, None
    if req.kind == "key":
        variable = req.env[0]
        if ctx.environ.get(variable, "").strip():
            return {variable: ctx.environ[variable].strip()}, f"env:{variable}"
        try:
            stored = ctx.key_store.get(_keyring_account(req), None)
        except Exception:
            stored = None
        if isinstance(stored, str) and stored.strip():
            return {variable: stored.strip()}, f"keyring upwell/{_keyring_account(req)}"
        return None, None
    if req.kind == "header":
        variable = req.env[0]
        if ctx.environ.get(variable, "").strip():
            return {variable: ctx.environ[variable].strip()}, f"env:{variable}"
        try:
            stored = ctx.key_store.get(_keyring_account(req), None)
        except Exception:
            stored = None
        if isinstance(stored, str) and stored.strip():
            return {variable: stored.strip()}, f"keyring upwell/{_keyring_account(req)}"
        if ctx.config is not None:
            with contextlib.suppress(Exception):
                value = str(ctx.config.get(_SEC_CONFIG_KEY) or "").strip()
                if value:
                    return {variable: value}, "upwell.toml"
        return None, None
    return None, None


def resolve_credential(
    req_id: str,
    *,
    root: str | Path = ".",
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
) -> tuple[dict[str, str] | None, str | None]:
    req = get_requirement(req_id)
    if req is None:
        return None, None
    ctx = _context(root, environ=environ, config=config, key_store=key_store)
    return _resolved_values(req, ctx)


def set_credential(
    req_id: str,
    values: Mapping[str, str] | str,
    *,
    root: str | Path = ".",
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
) -> Status:
    req = get_requirement(req_id)
    if req is None:
        raise ConfigError(f"unknown requirement: {req_id}")
    if req.kind not in {"key", "multi_key", "header"}:
        raise ConfigError(f"{req_id} cannot store a key")
    if isinstance(values, str):
        normalized = {req.env[0]: values.strip()}
    else:
        normalized = {name: str(values.get(name, "")).strip() for name in req.env}
    if not normalized or any(not value for value in normalized.values()):
        raise ConfigError(f"missing value for {req_id}")
    secret: str
    if req.kind == "multi_key":
        secret = json.dumps(normalized, sort_keys=True)
    else:
        secret = normalized[req.env[0]]
    store = key_store if key_store is not None else KeyStore(environ=environ)
    store.set(_keyring_account(req), secret)
    return status_for_requirement(req, root, environ=environ, config=config, key_store=store)


def remove_credential(
    req_id: str,
    *,
    root: str | Path = ".",
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
) -> Status:
    req = get_requirement(req_id)
    if req is None:
        raise ConfigError(f"unknown requirement: {req_id}")
    if req.kind not in {"key", "multi_key", "header"}:
        raise ConfigError(f"{req_id} has no stored credential")
    store = key_store if key_store is not None else KeyStore(environ=environ)
    store.delete(_keyring_account(req))
    if req.kind == "header" and _SEC_CONFIG_KEY in saved_overrides(root):
        remove_saved_override(_SEC_CONFIG_KEY, root)
        config = None
    return status_for_requirement(req, root, environ=environ, config=config, key_store=store)


def _http_get(
    url: str,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    *,
    timeout: float = 8.0,
) -> tuple[int, str]:
    if params:
        query = urllib.parse.urlencode(params)
        url = f"{url}?{query}"
    request = urllib.request.Request(url, headers=dict(headers or {}))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(getattr(response, "status", 200)), response.read().decode(
                "utf-8", errors="replace"
            )
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""
    except Exception:
        return 0, ""


def probe_requirement(
    req_id: str,
    *,
    root: str | Path = ".",
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
    http_get: Callable[..., tuple[int, str]] | None = None,
) -> tuple[bool, str]:
    req = get_requirement(req_id)
    if req is None:
        return False, f"unknown requirement: {req_id}"
    ctx = _context(root, environ=environ, config=config, key_store=key_store)
    current = _evaluate(req, ctx)
    if req.kind in {"key", "multi_key", "header"}:
        values, _source = _resolved_values(req, ctx)
        if values is None:
            return False, _disabled_message(current)
        if req.id == "alpaca":
            getter = http_get or _http_get
            status_code, _body = getter(
                "https://data.alpaca.markets/v2/stocks/bars",
                {"symbols": "SPY", "limit": 1},
                {
                    "APCA-API-KEY-ID": values["ALPACA_API_KEY_ID"],
                    "APCA-API-SECRET-KEY": values["ALPACA_API_SECRET_KEY"],
                },
            )
            return _test_response(status_code)
        if req.id == "fred":
            getter = http_get or _http_get
            status_code, _body = getter(
                "https://api.stlouisfed.org/fred/series/observations",
                {
                    "series_id": "DGS10",
                    "limit": 1,
                    "file_type": "json",
                    "api_key": values["FRED_API_KEY"],
                },
            )
            return _test_response(status_code)
        return True, f"header present ({current.detail})"
    if current.ready:
        return True, current.detail
    return False, current.detail


def _test_response(status_code: int) -> tuple[bool, str]:
    if 200 <= status_code < 300:
        return True, "provider accepted credentials"
    if status_code in {401, 403}:
        return False, f"{status_code} from provider"
    if status_code == 0:
        return False, "provider unreachable"
    return False, f"HTTP {status_code} from provider"


def _disabled_message(item: Status) -> str:
    if item.state == "missing_key":
        variables = " + ".join(item.env) if item.env else item.label
        return f"needs {variables} — set it in Settings → Access"
    if item.state == "missing_extra":
        if item.extra:
            return f"needs [{item.extra}] extra — {item.setup_hint or item.detail}"
        return f"needs setup — {item.setup_hint or item.detail}"
    return f"{item.label}: {item.detail}"


def requirement_for_tool(tool_name: str) -> Requirement | None:
    for req in REQUIREMENTS:
        if tool_name in req.unlocks:
            return req
    return None


def status_for_tool(
    tool_name: str,
    *,
    root: str | Path = ".",
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
) -> tuple[Requirement, Status] | None:
    req = requirement_for_tool(tool_name)
    if req is None:
        return None
    item = status_for_requirement(req, root, environ=environ, config=config, key_store=key_store)
    return req, item


def tool_unavailable(
    tool_name: str,
    *,
    root: str | Path = ".",
    environ: Mapping[str, str] | None = None,
    config: Config | None = None,
    key_store: KeyStore | None = None,
) -> str | None:
    pair = status_for_tool(
        tool_name, root=root, environ=environ, config=config, key_store=key_store
    )
    if pair is None or pair[1].ready:
        return None
    return _disabled_message(pair[1])


def tool_disabled_result(tool_name: str, pair: tuple[Requirement, Status]) -> dict[str, Any]:
    req, item = pair
    return {
        "error": _disabled_message(item),
        "tool": tool_name,
        "requirement": req.id,
        "state": item.state,
        "detail": item.detail,
        "setup_hint": req.setup_hint,
    }


def gate_tool(tool_name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            pair = status_for_tool(
                tool_name,
                root=getattr(self, "root", "."),
                config=getattr(self, "config", None),
            )
            if pair is not None and not pair[1].ready:
                req, item = pair
                raise ToolUnavailable(
                    _disabled_message(item),
                    tool=tool_name,
                    requirement=req.id,
                    env=req.env,
                    state=item.state,
                    setup_hint=req.setup_hint,
                )
            return fn(self, *args, **kwargs)

        return wrapper

    return decorator


_METHOD_TOOL: dict[str, str] | None = None


def _method_tool_map() -> dict[str, str]:
    global _METHOD_TOOL
    if _METHOD_TOOL is None:
        from upwell.mcp.registry import TOOLS

        _METHOD_TOOL = {spec.handler: spec.name for spec in TOOLS}
    return _METHOD_TOOL


class GatedToolbox:
    """Proxy used by MCP servers so blocked tools return structured errors."""

    def __init__(self, toolbox: Any) -> None:
        self._toolbox = toolbox

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._toolbox, name)
        if not callable(attr) or name not in _method_tool_map():
            return attr
        tool_name = _method_tool_map()[name]

        def call(*args: Any, **kwargs: Any) -> Any:
            pair = status_for_tool(
                tool_name,
                root=getattr(self._toolbox, "root", "."),
                config=getattr(self._toolbox, "config", None),
            )
            if pair is not None and not pair[1].ready:
                return tool_disabled_result(tool_name, pair)
            return attr(*args, **kwargs)

        return call


def gated_toolbox(toolbox: Any) -> GatedToolbox:
    return GatedToolbox(toolbox)
