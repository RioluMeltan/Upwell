"""Corpus installation profiles: essential → standard → all available sources.

The build pipeline lives in ``upwell.rag`` so an installed wheel can fetch the
corpus without the repository's ``scripts/`` directory.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from upwell._optional import require
from upwell.domain.core.errors import ConfigError

CORPUS_SOURCES = ("statsmodels", "nist", "sklearn", "sec")

CORPUS_PROFILES: dict[str, tuple[str, ...]] = {
    "essential": ("statsmodels", "nist"),
    "standard": ("statsmodels", "nist", "sklearn"),
    "all": CORPUS_SOURCES,
}

Ingest = Callable[..., list[dict[str, Any]]]
Embed = Callable[..., dict[str, Any]]


def install_corpus(
    root: str | Path = ".",
    *,
    profile: str = "essential",
    sources: Sequence[str] | None = None,
    limit: int = 200,
    embed: bool = True,
    ingest_fn: Ingest | None = None,
    embed_fn: Embed | None = None,
    out: Callable[[str], None] = print,
) -> dict[str, Any]:
    base = Path(root)
    chosen = list(sources) if sources else list(CORPUS_PROFILES.get(profile, ()))
    if not chosen:
        raise ConfigError(f"unknown corpus profile {profile!r}; choose {sorted(CORPUS_PROFILES)}")
    unknown = [source for source in chosen if source not in CORPUS_SOURCES]
    if unknown:
        raise ConfigError(f"unknown corpus source(s): {unknown}")

    if ingest_fn is None:
        require("numpy", extra="data")
        require("httpx", extra="data")
        from upwell.rag.ingest import ingest_corpus as ingest_fn

    chunks = ingest_fn(base, sources=chosen, limit=limit, out=out)

    meta: dict[str, Any] | None = None
    if embed:
        if embed_fn is None:
            require("numpy", extra="data")
            from upwell.rag.embed import build_index as embed_fn
        meta = embed_fn(base)

    return {
        "profile": profile if not sources else "custom",
        "root": str(base.resolve()),
        "sources": chosen,
        "limit": limit,
        "chunks": len(chunks),
        "embedded": embed,
        "index": meta,
    }


SKILL_FILENAME = "SKILL.md"


def _bundled_skills_source() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "assets" / "skills",
        here.parents[2] / "skills",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob(f"*/{SKILL_FILENAME}")):
            return candidate
    raise ConfigError(
        "bundled skills could not be found; reinstall upwell or pass an explicit skills source"
    )


def _skill_directories(source: Path) -> dict[str, Path]:
    if not source.is_dir():
        raise ConfigError(f"skills source not found: {source}")
    found: dict[str, Path] = {}
    for child in sorted(source.iterdir(), key=lambda path: path.name.lower()):
        if not child.is_dir() or child.name.startswith(("_", ".")):
            continue
        if (child / SKILL_FILENAME).is_file():
            found[child.name] = child
    if not found:
        raise ConfigError(f"no bundled skills found under {source}")
    return found


def user_skills_root() -> Path:
    return Path.home() / ".config" / "upwell" / "skills"


def install_skills(
    root: str | Path = ".",
    *,
    names: Sequence[str] | None = None,
    user: bool = False,
    force: bool = False,
    source: str | Path | None = None,
    user_root: str | Path | None = None,
    out: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Copy bundled skills into a project or user skills directory."""
    skills_source = Path(source) if source is not None else _bundled_skills_source()
    available = _skill_directories(skills_source)
    requested = [str(name).strip() for name in (names or []) if str(name).strip()]
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ConfigError(f"unknown skill(s): {unknown}; available: {sorted(available)}")
    selected = requested or sorted(available)
    if user:
        destination = Path(user_root) if user_root is not None else user_skills_root()
        target = "user"
    else:
        destination = Path(root) / ".upwell" / "skills"
        target = "project"
    destination.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []
    skipped: list[str] = []
    for name in selected:
        child = available[name]
        target_dir = destination / name
        if target_dir.exists() and not force:
            skipped.append(name)
            out(f"Skipped {name} (already installed at {target_dir}); use --force to replace.")
            continue
        if target_dir.exists() and force:
            shutil.rmtree(target_dir)
        shutil.copytree(child, target_dir)
        installed.append(name)
        out(f"Installed skill {name} -> {target_dir}")
    return {
        "target": target,
        "source": str(skills_source),
        "destination": str(destination),
        "installed": installed,
        "skipped": skipped,
        "count": len(installed),
        "available": sorted(available),
    }
