"""Corpus installation profiles: essential → standard → all available sources.

The build pipeline lives in ``upwell.rag`` so an installed wheel can fetch the
corpus without the repository's ``scripts/`` directory.
"""

from __future__ import annotations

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
