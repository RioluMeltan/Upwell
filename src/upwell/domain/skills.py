"""Skills: SKILL.md discovery, progressive disclosure, requires checks and gates.

Standard library only: the frontmatter is YAML-ish (mappings, lists, quoted scalars)
and parsed by a small deliberate parser rather than PyYAML.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from upwell.domain.core.errors import UpwellError

MAX_LOADED_PER_TURN = 2
MAX_DESCRIPTION_CHARS = 200
MAX_BODY_LINES = 120
SKILL_FILENAME = "SKILL.md"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?(?:[-+][A-Za-z0-9.-]+)?$")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "use",
        "when",
        "with",
    }
)

_EXTRA_MODULES: dict[str, tuple[str, ...]] = {
    "tui": ("textual", "rich"),
    "data": ("numpy", "pandas", "pyarrow"),
    "mcp": ("fastmcp",),
    "sources": ("ccxt",),
    "quant": ("scipy", "statsmodels"),
    "engines": ("vectorbt",),
    "models": ("sklearn",),
    "forecast": ("prophet",),
    "sentiment": ("transformers",),
    "agent": ("langgraph", "openai"),
    # The text tools are core stdlib; the extra name is kept for older skills.
    "text": (),
}


class SkillError(UpwellError):
    """Base class for deliberate skill failures."""


class SkillNotFound(SkillError):
    """No skill with that name was discovered."""


class SkillFormatError(SkillError):
    """A SKILL.md file cannot be parsed or lacks required fields."""


class SkillRequirementError(SkillError):
    """A skill's ``requires`` block is not satisfied by live tool/config availability."""

    def __init__(self, name: str, missing: Sequence[str]) -> None:
        self.name = name
        self.missing = list(missing)
        message = f"skill {name!r} cannot load: " + "; ".join(self.missing)
        super().__init__(message)


class SkillCapError(SkillError):
    """More than two skills were requested in one turn."""


@dataclass(frozen=True, slots=True)
class Requires:
    tools: tuple[str, ...] = ()
    asset_classes: tuple[str, ...] = ()
    extras: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "tools": list(self.tools),
            "asset_classes": list(self.asset_classes),
            "extras": list(self.extras),
        }


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    version: str
    requires: Requires
    gates: tuple[str, ...]
    artifacts: tuple[str, ...]
    scope: str
    path: Path
    source: str
    shadowed_from: str | None = None
    body_line: int = 0

    @property
    def directory(self) -> Path:
        return self.path.parent

    def manifest_entry(self, *, sha256: str | None = None) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "source": self.source,
            "sha256": sha256,
            "requires": self.requires.to_dict(),
            "gates": list(self.gates),
            "artifacts": list(self.artifacts),
            "scope": self.scope,
        }


@dataclass(frozen=True, slots=True)
class LoadedSkill:
    skill: Skill
    body: str
    sha256: str
    references: tuple[str, ...] = ()
    scripts: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.skill.name

    @property
    def description(self) -> str:
        return self.skill.description

    @property
    def version(self) -> str:
        return self.skill.version

    @property
    def requires(self) -> Requires:
        return self.skill.requires

    @property
    def gates(self) -> tuple[str, ...]:
        return self.skill.gates

    @property
    def artifacts(self) -> tuple[str, ...]:
        return self.skill.artifacts

    @property
    def scope(self) -> str:
        return self.skill.scope

    @property
    def source(self) -> str:
        return self.skill.source

    @property
    def path(self) -> Path:
        return self.skill.path

    def manifest_entry(self) -> dict[str, Any]:
        entry = self.skill.manifest_entry(sha256=self.sha256)
        entry["references"] = list(self.references)
        entry["scripts"] = list(self.scripts)
        return entry

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "source": self.source,
            "requires": self.requires.to_dict(),
            "gates": list(self.gates),
            "artifacts": list(self.artifacts),
            "body": self.body,
            "sha256": self.sha256,
            "references": list(self.references),
            "scripts": list(self.scripts),
        }


@dataclass(frozen=True, slots=True)
class SkillMatch:
    skill: Skill
    score: float
    matched_terms: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.skill.name,
            "description": self.skill.description,
            "score": self.score,
            "matched_terms": list(self.matched_terms),
            "source": self.skill.source,
        }


@dataclass(frozen=True, slots=True)
class Availability:
    """Live availability checked against a skill's ``requires`` before body load."""

    tools: frozenset[str] | None = None
    asset_classes: frozenset[str] = frozenset({"equity", "crypto"})
    extras: frozenset[str] | None = None
    config: Any = None

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        tools: Iterable[str] | None = None,
        asset_classes: Iterable[str] | None = None,
        extras: Iterable[str] | None = None,
    ) -> Availability:
        configured_tools: Any = None
        configured_assets: Any = None
        if config is not None:
            if hasattr(config, "get"):
                try:
                    configured_tools = config.get("tools.enabled")
                except Exception:
                    configured_tools = None
                try:
                    configured_assets = config.get("tools.asset_classes")
                except Exception:
                    configured_assets = None
            elif isinstance(config, Mapping):
                configured_tools = config.get("tools.enabled")
                configured_assets = config.get("tools.asset_classes")
                tools_section = config.get("tools")
                if isinstance(tools_section, Mapping):
                    configured_tools = configured_tools or tools_section.get("enabled")
                    configured_assets = configured_assets or tools_section.get("asset_classes")
        tool_set = (
            frozenset(tools)
            if tools is not None
            else (
                frozenset(str(item) for item in configured_tools)
                if isinstance(configured_tools, (list, tuple, set, frozenset))
                else None
            )
        )
        asset_set = (
            frozenset(asset_classes)
            if asset_classes is not None
            else frozenset(str(item) for item in configured_assets)
            if isinstance(configured_assets, (list, tuple, set, frozenset))
            else frozenset({"equity", "crypto"})
        )
        extra_set = frozenset(extras) if extras is not None else None
        return cls(tools=tool_set, asset_classes=asset_set, extras=extra_set, config=config)


# -- YAML-ish frontmatter parser (stdlib only) ------------------------------


def _strip_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        try:
            parsed = json.loads(text)
            if isinstance(parsed, str):
                return parsed
        except json.JSONDecodeError:
            pass
        return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return text[1:-1].replace("''", "'")
    return text


def _split_inline_list(text: str) -> list[str]:
    inner = text[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    depth = 0
    escaped = False
    for char in inner:
        if escaped:
            current.append(char)
            escaped = False
            continue
        if char == "\\" and quote == '"':
            current.append(char)
            escaped = True
            continue
        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
            current.append(char)
        elif char in "[{":
            depth += 1
            current.append(char)
        elif char in "]}":
            depth = max(0, depth - 1)
            current.append(char)
        elif char == "," and depth == 0:
            items.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        items.append(tail)
    return items


def _parse_scalar(text: str) -> Any:
    value = text.strip()
    if value.startswith("[") and value.endswith("]"):
        return [_parse_scalar(item) for item in _split_inline_list(value)]
    if value.startswith("{") and value.endswith("}"):
        inner = value[1:-1].strip()
        result: dict[str, Any] = {}
        if inner:
            for chunk in _split_inline_list("[" + inner + "]"):
                key, sep, rest = chunk.partition(":")
                if sep:
                    result[str(_parse_scalar(key)).strip()] = _parse_scalar(rest)
        return result
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return _strip_quotes(value)
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "~"}:
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    return value


def _tokenise_yaml(lines: Sequence[str]) -> list[tuple[int, str]]:
    tokens: list[tuple[int, str]] = []
    for raw in lines:
        if not raw.strip():
            continue
        if raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        tokens.append((indent, raw.strip()))
    return tokens


def _parse_block(tokens: Sequence[tuple[int, str]], start: int, indent: int) -> tuple[Any, int]:
    if start >= len(tokens):
        return {}, start
    if tokens[start][1].startswith("-"):
        items: list[Any] = []
        index = start
        while index < len(tokens):
            current_indent, content = tokens[index]
            if current_indent != indent or not content.startswith("-"):
                break
            rest = content[1:].strip()
            index += 1
            if not rest:
                if index < len(tokens) and tokens[index][0] > indent:
                    child, index = _parse_block(tokens, index, tokens[index][0])
                    items.append(child)
                else:
                    items.append(None)
            elif ":" in rest and not rest.startswith(('"', "'", "[")):
                key, _, value_text = rest.partition(":")
                item_map: dict[str, Any] = {}
                key_text = key.strip()
                value_text = value_text.strip()
                if value_text:
                    item_map[str(_parse_scalar(key_text))] = _parse_scalar(value_text)
                elif index < len(tokens) and tokens[index][0] > indent:
                    child, index = _parse_block(tokens, index, tokens[index][0])
                    item_map[str(_parse_scalar(key_text))] = child
                else:
                    item_map[str(_parse_scalar(key_text))] = {}
                # Continuation keys of a list-of-maps item.
                if (
                    index < len(tokens)
                    and tokens[index][0] > indent
                    and not tokens[index][1].startswith("-")
                ):
                    extra, index = _parse_block(tokens, index, tokens[index][0])
                    if isinstance(extra, Mapping):
                        for extra_key, extra_value in extra.items():
                            item_map.setdefault(str(extra_key), extra_value)
                items.append(item_map)
            else:
                items.append(_parse_scalar(rest))
        return items, index

    mapping: dict[str, Any] = {}
    index = start
    while index < len(tokens):
        current_indent, content = tokens[index]
        if current_indent < indent:
            break
        if current_indent > indent:
            raise SkillFormatError(f"unexpected indentation in frontmatter near {content!r}")
        if content.startswith("-"):
            break
        key, separator, value_text = content.partition(":")
        if not separator:
            raise SkillFormatError(f"frontmatter line is not 'key: value': {content!r}")
        key_text = str(_parse_scalar(key.strip()))
        stripped_value = value_text.strip()
        index += 1
        if not stripped_value:
            if index < len(tokens) and tokens[index][0] > indent:
                child, index = _parse_block(tokens, index, tokens[index][0])
                mapping[key_text] = child
            else:
                mapping[key_text] = {}
        else:
            mapping[key_text] = _parse_scalar(stripped_value)
    return mapping, index


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str, int]:
    """Split ``---`` frontmatter from a SKILL.md body using stdlib only."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillFormatError(
            "SKILL.md does not start with frontmatter; "
            "begin the file with '---' and a metadata block"
        )
    closing: int | None = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing = index
            break
    if closing is None:
        raise SkillFormatError(
            "SKILL.md frontmatter has no closing '---'; "
            "add the closing delimiter after the metadata"
        )
    tokens = _tokenise_yaml(lines[1:closing])
    if not tokens:
        raise SkillFormatError(
            "SKILL.md frontmatter is empty; add name, description, version and gates"
        )
    parsed, consumed = _parse_block(tokens, 0, tokens[0][0])
    if not isinstance(parsed, Mapping):
        raise SkillFormatError("SKILL.md frontmatter is not a mapping; use 'key: value' lines")
    if consumed < len(tokens):
        raise SkillFormatError(f"could not parse frontmatter line {tokens[consumed][1]!r}")
    body_lines = lines[closing + 1 :]
    body = "\n".join(body_lines).strip("\n")
    return dict(parsed), body, closing + 1


def _as_tuple(value: Any, *, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if str(item).strip())
    raise SkillFormatError(f"skill field {field!r} must be a list or string")


def _parse_requires(raw: Any) -> Requires:
    if raw is None:
        return Requires()
    if not isinstance(raw, Mapping):
        raise SkillFormatError(
            "skill requires field is not a mapping; use tools/asset_classes/extras lists"
        )
    return Requires(
        tools=_as_tuple(raw.get("tools"), field="requires.tools"),
        asset_classes=_as_tuple(raw.get("asset_classes"), field="requires.asset_classes"),
        extras=_as_tuple(raw.get("extras"), field="requires.extras"),
    )


def parse_skill_file(path: str | Path, *, source: str = "bundled") -> tuple[Skill, str]:
    skill_path = Path(path)
    try:
        text = skill_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SkillFormatError(f"cannot read {skill_path}: {exc}") from exc
    meta, body, body_line = parse_frontmatter(text)
    name = meta.get("name")
    description = meta.get("description")
    if not isinstance(name, str) or not name.strip():
        raise SkillFormatError(f"{skill_path}: frontmatter requires 'name'")
    if not isinstance(description, str) or not description.strip():
        raise SkillFormatError(f"{skill_path}: frontmatter requires 'description'")
    skill = Skill(
        name=name.strip(),
        description=description.strip(),
        version=str(meta.get("version", "0.1.0")),
        requires=_parse_requires(meta.get("requires")),
        gates=_as_tuple(meta.get("gates"), field="gates"),
        artifacts=_as_tuple(meta.get("artifacts"), field="artifacts"),
        scope=str(meta.get("scope", "quant")),
        path=skill_path,
        source=source,
        body_line=body_line,
    )
    return skill, body


def _body_sha256(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _skill_assets(directory: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    references: list[str] = []
    refs_dir = directory / "references"
    if refs_dir.is_dir():
        references = sorted(
            f"references/{path.name}"
            for path in refs_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".md"
        )
    scripts: list[str] = []
    scripts_dir = directory / "scripts"
    if scripts_dir.is_dir():
        scripts = sorted(f"scripts/{path.name}" for path in scripts_dir.iterdir() if path.is_file())
    return tuple(references), tuple(scripts)


# -- availability and requirements ------------------------------------------


def _detect_installed_extras() -> frozenset[str]:
    installed: list[str] = []
    for extra, modules in _EXTRA_MODULES.items():
        if all(importlib.util.find_spec(module) is not None for module in modules):
            installed.append(extra)
    return frozenset(installed)


def missing_requirements(skill: Skill, availability: Availability | None = None) -> list[str]:
    """Reasons ``skill.requires`` is unmet against live availability; empty means ok."""
    current = availability or Availability()
    missing: list[str] = []
    if current.tools is not None:
        missing_tools = [tool for tool in skill.requires.tools if tool not in current.tools]
        if missing_tools:
            missing.append(f"enable {', '.join(missing_tools)} or skip this skill")
    missing_assets = [
        asset for asset in skill.requires.asset_classes if asset not in current.asset_classes
    ]
    if missing_assets:
        missing.append(f"unsupported asset class(es) {', '.join(missing_assets)}")
    if skill.requires.extras:
        installed = current.extras if current.extras is not None else _detect_installed_extras()
        missing_extras = [extra for extra in skill.requires.extras if extra not in installed]
        if missing_extras:
            missing.append(
                f"install optional extra(s) {', '.join(missing_extras)} or skip this skill"
            )
    return missing


# -- scoring ----------------------------------------------------------------


def _tokens(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS]


def score_skill(skill: Skill, query: str) -> tuple[float, tuple[str, ...]]:
    query_tokens = list(dict.fromkeys(_tokens(query)))
    if not query_tokens:
        return 0.0, ()
    description = skill.description.lower()
    name_tokens = set(_tokens(skill.name.replace("-", " ")))
    desc_tokens = set(_tokens(description))
    name_text = skill.name.lower()
    matched: list[str] = []
    score = 0.0
    lowered_query = query.lower()
    for token in query_tokens:
        hit = False
        if token in name_tokens or token in name_text:
            score += 2.0
            hit = True
        if token in desc_tokens:
            score += 1.0
            hit = True
        if token in description:
            score += 0.25
            hit = True
        if hit:
            matched.append(token)
    if name_text in lowered_query:
        score += 3.0
    if not matched:
        return 0.0, ()
    score = score / max(1.0, float(len(query_tokens)))
    return round(score, 6), tuple(matched)


# -- registry ---------------------------------------------------------------


def _default_bundled_root() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "skills",
        here.parents[2] / "skills",
        here.parents[1] / "skills",
        here.parent / "skills",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*/SKILL.md")):
            return candidate
    return candidates[0]


def _default_user_root() -> Path:
    return Path(os.path.expanduser("~")) / ".config" / "upwell" / "skills"


def _iter_skill_files(root: Path) -> Iterable[Path]:
    if not root.is_dir():
        return []
    files: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda path: path.name.lower()):
        if not child.is_dir() or child.name.startswith(("_", ".")):
            continue
        skill_file = child / SKILL_FILENAME
        if skill_file.is_file():
            files.append(skill_file)
    return files


class SkillRegistry:
    """Precedence-aware view of skills from project, user and bundled roots."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        bundled_root: str | Path | None = None,
        user_root: str | Path | None = None,
        extra_roots: Sequence[str | Path] = (),
        availability: Availability | Mapping[str, Any] | Any | None = None,
    ) -> None:
        project_root = Path(root) if root is not None else Path.cwd()
        bundled = Path(bundled_root) if bundled_root is not None else _default_bundled_root()
        user = Path(user_root) if user_root is not None else _default_user_root()
        # Lowest precedence first; later entries shadow earlier ones.
        roots: list[tuple[str, Path]] = [("bundled", bundled)]
        if user != bundled:
            roots.append(("user", user))
        for index, extra in enumerate(extra_roots):
            roots.append((f"extra-{index + 1}", Path(extra)))
        project_extra = project_root / ".upwell" / "skills"
        if project_extra != bundled:
            roots.append(("project", project_extra))
        merged: dict[str, Skill] = {}
        self.discovery_issues: list[dict[str, Any]] = []
        for label, path in roots:
            for skill_file in _iter_skill_files(path):
                try:
                    skill, _ = parse_skill_file(skill_file, source=label)
                except SkillFormatError as exc:
                    self.discovery_issues.append(
                        {
                            "skill": skill_file.parent.name,
                            "path": skill_file.as_posix(),
                            "source": label,
                            "code": "format_error",
                            "message": str(exc),
                        }
                    )
                    continue
                if skill.name in merged:
                    skill = replace(skill, shadowed_from=merged[skill.name].source)
                merged[skill.name] = skill
        self._skills = merged
        self.availability = self._coerce_availability(availability)

    @staticmethod
    def _coerce_availability(
        availability: Availability | Mapping[str, Any] | Any | None,
    ) -> Availability | None:
        if availability is None:
            return None
        if isinstance(availability, Availability):
            return availability
        if hasattr(availability, "get") and not isinstance(availability, Mapping):
            return Availability.from_config(availability)
        if isinstance(availability, Mapping):
            if {"tools", "extras", "asset_classes"} & set(availability):
                tools = availability.get("tools")
                extras = availability.get("extras")
                assets = availability.get("asset_classes")
                return Availability(
                    tools=frozenset(tools) if tools is not None else None,
                    asset_classes=frozenset(assets)
                    if assets is not None
                    else frozenset({"equity", "crypto"}),
                    extras=frozenset(extras) if extras is not None else None,
                )
            return Availability.from_config(availability)
        return Availability.from_config(availability)

    def _availability(self, availability: Availability | None) -> Availability | None:
        return availability if availability is not None else self.availability

    def names(self) -> list[str]:
        return sorted(self._skills)

    def all(self) -> list[Skill]:
        return [self._skills[name] for name in self.names()]

    def index(self) -> list[dict[str, str]]:
        """Level 0 context: name + description only, no body or gates."""
        return [{"name": skill.name, "description": skill.description} for skill in self.all()]

    def get(self, name: str) -> Skill:
        try:
            return self._skills[name]
        except KeyError as exc:
            raise SkillNotFound(f"skill not found: {name}") from exc

    def missing_requirements(
        self, name_or_skill: str | Skill | LoadedSkill, *, availability: Availability | None = None
    ) -> list[str]:
        if isinstance(name_or_skill, str):
            skill = self.get(name_or_skill)
        elif isinstance(name_or_skill, LoadedSkill):
            skill = name_or_skill.skill
        else:
            skill = name_or_skill
        return missing_requirements(skill, self._availability(availability))

    def load(self, name: str, *, availability: Availability | None = None) -> LoadedSkill:
        skill = self.get(name)
        missing = self.missing_requirements(skill, availability=availability)
        if missing:
            raise SkillRequirementError(name, missing)
        # Body is read only after requirements pass.
        parsed, body = parse_skill_file(skill.path, source=skill.source)
        if parsed.name != skill.name:
            raise SkillFormatError(
                f"{skill.path}: name changed between discovery and load "
                f"({skill.name!r} -> {parsed.name!r})"
            )
        references, scripts = _skill_assets(skill.directory)
        loaded = LoadedSkill(
            skill=replace(skill, description=parsed.description),
            body=body,
            sha256=_body_sha256(body),
            references=references,
            scripts=scripts,
        )
        return loaded

    def search(self, query: str, *, limit: int = 10) -> list[SkillMatch]:
        matches: list[SkillMatch] = []
        for skill in self.all():
            score, terms = score_skill(skill, query)
            if score > 0:
                matches.append(SkillMatch(skill=skill, score=score, matched_terms=terms))
        matches.sort(key=lambda item: (-item.score, item.skill.name))
        if limit >= 0:
            matches = matches[:limit]
        return matches

    def match(
        self,
        query: str,
        *,
        availability: Availability | None = None,
        limit: int = MAX_LOADED_PER_TURN,
    ) -> list[LoadedSkill]:
        """Router selection: load at most two matched bodies whose requires are met."""
        cap = max(0, min(limit, MAX_LOADED_PER_TURN))
        loaded: list[LoadedSkill] = []
        for match in self.search(query, limit=len(self._skills) or 1):
            if len(loaded) >= cap:
                break
            if self.missing_requirements(match.skill, availability=availability):
                continue
            loaded.append(self.load(match.skill.name, availability=availability))
        return loaded

    def session(self, *, availability: Availability | None = None) -> SkillSession:
        return SkillSession(self, availability=self._availability(availability))

    def list_skills(self, *, availability: Availability | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for skill in self.all():
            missing = self.missing_requirements(skill, availability=availability)
            rows.append(
                {
                    "name": skill.name,
                    "description": skill.description,
                    "version": skill.version,
                    "requires": skill.requires.to_dict(),
                    "requirements_met": not missing,
                    "missing": missing,
                    "gates": list(skill.gates),
                    "artifacts": list(skill.artifacts),
                    "scope": skill.scope,
                    "source": skill.source,
                    "path": skill.path.as_posix(),
                    "shadowed_from": skill.shadowed_from,
                }
            )
        return rows

    def check(self, *, availability: Availability | None = None) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        flat_issues: list[dict[str, Any]] = list(self.discovery_issues)
        for skill in self.all():
            issues: list[dict[str, str]] = []
            if skill.path.parent.name != skill.name:
                issues.append(
                    {
                        "code": "name_mismatch",
                        "message": (
                            f"frontmatter name {skill.name!r} does not match directory "
                            f"{skill.path.parent.name!r}"
                        ),
                    }
                )
            if not _NAME_RE.fullmatch(skill.name):
                issues.append(
                    {
                        "code": "bad_name",
                        "message": f"name {skill.name!r} must be lowercase-hyphen",
                    }
                )
            if len(skill.description) > MAX_DESCRIPTION_CHARS:
                issues.append(
                    {
                        "code": "description_too_long",
                        "message": (
                            f"description is {len(skill.description)} chars; "
                            f"limit is {MAX_DESCRIPTION_CHARS}"
                        ),
                    }
                )
            if not _VERSION_RE.fullmatch(skill.version):
                issues.append(
                    {
                        "code": "bad_version",
                        "message": f"version {skill.version!r} is not semver-ish",
                    }
                )
            if not skill.gates:
                issues.append(
                    {
                        "code": "missing_gates",
                        "message": "skill frontmatter must declare falsifiable gates",
                    }
                )
            try:
                _, body = parse_skill_file(skill.path, source=skill.source)
                line_count = len(body.splitlines())
                if line_count > MAX_BODY_LINES:
                    issues.append(
                        {
                            "code": "body_too_long",
                            "message": (f"body is {line_count} lines; limit is {MAX_BODY_LINES}"),
                        }
                    )
                if not body.strip():
                    issues.append({"code": "empty_body", "message": "skill body is empty"})
            except SkillFormatError as exc:
                issues.append({"code": "format_error", "message": str(exc)})
            missing = self.missing_requirements(skill, availability=availability)
            if missing:
                issues.append({"code": "requires_unmet", "message": "; ".join(missing)})
            skill_row = {
                "name": skill.name,
                "path": skill.path.as_posix(),
                "source": skill.source,
                "version": skill.version,
                "ok": not issues,
                "issues": issues,
                "requirements_met": not missing,
                "missing": missing,
            }
            rows.append(skill_row)
            for issue in issues:
                flat_issues.append({"skill": skill.name, **issue})
        return {
            "ok": not flat_issues,
            "count": len(rows),
            "skills": rows,
            "issues": flat_issues,
            "discovery_issues": list(self.discovery_issues),
        }


class SkillSession:
    """Per-turn loader enforcing progressive disclosure and the hard cap of two."""

    def __init__(
        self, registry: SkillRegistry, *, availability: Availability | None = None
    ) -> None:
        self.registry = registry
        self.availability = availability
        self._loaded: dict[str, LoadedSkill] = {}
        self._explicit: set[str] = set()

    @property
    def loaded_names(self) -> list[str]:
        return list(self._loaded)

    def begin_turn(self) -> None:
        self._loaded.clear()
        self._explicit.clear()

    def load(self, name: str, *, explicit: bool = True) -> LoadedSkill:
        if name in self._loaded:
            if explicit:
                self._explicit.add(name)
            return self._loaded[name]
        if len(self._loaded) >= MAX_LOADED_PER_TURN:
            if explicit:
                evict = next(
                    (loaded for loaded in self._loaded if loaded not in self._explicit), None
                )
                if evict is not None:
                    self._loaded.pop(evict)
                else:
                    raise SkillCapError(
                        f"at most {MAX_LOADED_PER_TURN} skills can be loaded per turn"
                    )
            else:
                raise SkillCapError(f"at most {MAX_LOADED_PER_TURN} skills can be loaded per turn")
        loaded = self.registry.load(name, availability=self.availability)
        self._loaded[name] = loaded
        if explicit:
            self._explicit.add(name)
        return loaded

    def match(self, query: str, *, limit: int = MAX_LOADED_PER_TURN) -> list[LoadedSkill]:
        loaded: list[LoadedSkill] = []
        cap = max(0, min(limit, MAX_LOADED_PER_TURN - len(self._loaded) + len(self._loaded)))
        cap = max(0, min(cap, MAX_LOADED_PER_TURN))
        candidates = self.registry.search(query, limit=len(self.registry.names()) or 1)
        for candidate in candidates:
            if len(self._loaded) >= MAX_LOADED_PER_TURN or len(loaded) >= cap:
                break
            if self.registry.missing_requirements(candidate.skill, availability=self.availability):
                continue
            name = candidate.skill.name
            if name in self._loaded:
                loaded.append(self._loaded[name])
                continue
            try:
                loaded.append(self.load(name, explicit=False))
            except (SkillCapError, SkillRequirementError):
                continue
        return loaded

    def gates(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for loaded in self._loaded.values():
            for index, gate in enumerate(loaded.gates):
                rows.append(
                    {
                        "id": f"{loaded.name}:{index}",
                        "skill": loaded.name,
                        "gate": gate,
                        "sha256": loaded.sha256,
                    }
                )
        return rows


# -- manifest gates ---------------------------------------------------------


def copy_gates_to_manifest(
    manifest: dict[str, Any],
    skills: Sequence[Skill | LoadedSkill],
) -> dict[str, Any]:
    """Copy loaded skill metadata and gates into a run manifest (never bodies)."""
    existing_skills: list[dict[str, Any]] = list(manifest.get("skills") or [])
    for item in skills:
        entry = item.manifest_entry()
        if not any(str(existing.get("name")) == entry["name"] for existing in existing_skills):
            existing_skills.append(entry)
        else:
            existing_skills = [
                entry if str(existing.get("name")) == entry["name"] else existing
                for existing in existing_skills
            ]
    manifest["skills"] = existing_skills
    existing_gates: list[dict[str, Any]] = list(manifest.get("gates") or [])
    gate_by_id = {str(entry.get("id")): entry for entry in existing_gates}
    for item in skills:
        loaded = item if isinstance(item, LoadedSkill) else None
        skill = item.skill if isinstance(item, LoadedSkill) else item
        for index, gate in enumerate(skill.gates):
            gate_id = f"{skill.name}:{index}"
            if gate_id in gate_by_id:
                continue
            gate_entry: dict[str, Any] = {
                "id": gate_id,
                "skill": skill.name,
                "gate": gate,
                "status": "pending",
                "detail": None,
            }
            if loaded is not None:
                gate_entry["sha256"] = loaded.sha256
            existing_gates.append(gate_entry)
            gate_by_id[gate_id] = gate_entry
    manifest["gates"] = existing_gates
    manifest.setdefault("incomplete", bool(manifest.get("incomplete")))
    if manifest["incomplete"]:
        manifest.setdefault("incomplete_gates", [])
    return manifest


def gates_for_manifest(skills: Sequence[Skill | LoadedSkill]) -> dict[str, Any]:
    manifest: dict[str, Any] = {}
    return copy_gates_to_manifest(manifest, skills)


def _locate_gate(manifest: dict[str, Any], gate_id: str) -> dict[str, Any]:
    for gate in manifest.get("gates") or []:
        if not isinstance(gate, dict):
            continue
        if str(gate.get("id")) == gate_id or str(gate.get("gate")) == gate_id:
            return gate
    raise SkillError(f"gate not found in manifest: {gate_id}")


def _recompute_incomplete(manifest: dict[str, Any]) -> None:
    gates = list(manifest.get("gates") or [])
    bad = [g for g in gates if str(g.get("status")) in {"skipped", "failed"}]
    reasons = [str(item) for item in manifest.get("incomplete_reasons") or []]
    manifest["incomplete"] = bool(bad) or bool(reasons)
    manifest["incomplete_gates"] = [str(g.get("id")) for g in bad]


def mark_gate(
    manifest: dict[str, Any],
    gate_id: str,
    status: str,
    *,
    detail: str | None = None,
) -> dict[str, Any]:
    if status not in {"pending", "passed", "skipped", "failed"}:
        raise SkillError(f"unknown gate status: {status!r}")
    gate = _locate_gate(manifest, gate_id)
    gate["status"] = status
    if detail is not None:
        gate["detail"] = detail
    _recompute_incomplete(manifest)
    return manifest


def mark_gate_skipped(
    manifest: dict[str, Any], gate_id: str, *, detail: str | None = None
) -> dict[str, Any]:
    return mark_gate(manifest, gate_id, "skipped", detail=detail or "skipped")


def mark_incomplete(manifest: dict[str, Any], *, reason: str) -> dict[str, Any]:
    reasons = list(manifest.get("incomplete_reasons") or [])
    if reason not in reasons:
        reasons.append(reason)
    manifest["incomplete_reasons"] = reasons
    _recompute_incomplete(manifest)
    return manifest


record_gate = mark_gate
skip_gate = mark_gate_skipped
mark_run_incomplete = mark_incomplete


# -- module-level helpers for `upwell skills check` and the `skill` tool ----


def _registry(
    root: str | Path | None = None,
    *,
    bundled_root: str | Path | None = None,
    user_root: str | Path | None = None,
    extra_roots: Sequence[str | Path] = (),
    availability: Availability | Mapping[str, Any] | Any | None = None,
) -> SkillRegistry:
    return SkillRegistry(
        root=root,
        bundled_root=bundled_root,
        user_root=user_root,
        extra_roots=extra_roots,
        availability=availability,
    )


def check(
    root: str | Path | None = None,
    *,
    availability: Availability | Mapping[str, Any] | Any | None = None,
    bundled_root: str | Path | None = None,
    user_root: str | Path | None = None,
    extra_roots: Sequence[str | Path] = (),
) -> dict[str, Any]:
    registry = _registry(
        root,
        bundled_root=bundled_root,
        user_root=user_root,
        extra_roots=extra_roots,
        availability=availability,
    )
    return registry.check(availability=registry.availability)


def list_skills(
    root: str | Path | None = None,
    *,
    availability: Availability | Mapping[str, Any] | Any | None = None,
    bundled_root: str | Path | None = None,
    user_root: str | Path | None = None,
    extra_roots: Sequence[str | Path] = (),
) -> list[dict[str, Any]]:
    registry = _registry(
        root,
        bundled_root=bundled_root,
        user_root=user_root,
        extra_roots=extra_roots,
        availability=availability,
    )
    return registry.list_skills(availability=registry.availability)


def search(
    query: str,
    root: str | Path | None = None,
    *,
    availability: Availability | Mapping[str, Any] | Any | None = None,
    limit: int = 10,
    bundled_root: str | Path | None = None,
    user_root: str | Path | None = None,
    extra_roots: Sequence[str | Path] = (),
) -> list[dict[str, Any]]:
    registry = _registry(
        root,
        bundled_root=bundled_root,
        user_root=user_root,
        extra_roots=extra_roots,
        availability=availability,
    )
    rows: list[dict[str, Any]] = []
    for match in registry.search(query, limit=len(registry.names()) or 1):
        missing = registry.missing_requirements(match.skill, availability=registry.availability)
        row = match.to_dict()
        row["requirements_met"] = not missing
        row["missing"] = missing
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def load(
    name: str,
    root: str | Path | None = None,
    *,
    availability: Availability | Mapping[str, Any] | Any | None = None,
    bundled_root: str | Path | None = None,
    user_root: str | Path | None = None,
    extra_roots: Sequence[str | Path] = (),
) -> LoadedSkill:
    registry = _registry(
        root,
        bundled_root=bundled_root,
        user_root=user_root,
        extra_roots=extra_roots,
        availability=availability,
    )
    return registry.load(name, availability=registry.availability)


def match(
    query: str,
    root: str | Path | None = None,
    *,
    availability: Availability | Mapping[str, Any] | Any | None = None,
    bundled_root: str | Path | None = None,
    user_root: str | Path | None = None,
    extra_roots: Sequence[str | Path] = (),
) -> list[LoadedSkill]:
    registry = _registry(
        root,
        bundled_root=bundled_root,
        user_root=user_root,
        extra_roots=extra_roots,
        availability=availability,
    )
    return registry.match(query, availability=registry.availability)


def index(
    root: str | Path | None = None,
    *,
    bundled_root: str | Path | None = None,
    user_root: str | Path | None = None,
    extra_roots: Sequence[str | Path] = (),
) -> list[dict[str, str]]:
    registry = _registry(
        root,
        bundled_root=bundled_root,
        user_root=user_root,
        extra_roots=extra_roots,
    )
    return registry.index()


__all__ = [
    "MAX_LOADED_PER_TURN",
    "Availability",
    "LoadedSkill",
    "Requires",
    "Skill",
    "SkillCapError",
    "SkillError",
    "SkillFormatError",
    "SkillMatch",
    "SkillNotFound",
    "SkillRegistry",
    "SkillRequirementError",
    "SkillSession",
    "check",
    "copy_gates_to_manifest",
    "gates_for_manifest",
    "index",
    "list_skills",
    "load",
    "mark_gate",
    "mark_gate_skipped",
    "mark_incomplete",
    "mark_run_incomplete",
    "match",
    "missing_requirements",
    "parse_frontmatter",
    "parse_skill_file",
    "record_gate",
    "score_skill",
    "search",
    "skip_gate",
]
