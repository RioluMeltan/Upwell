"""Batched sentiment. Lexicon works offline; FinBERT is optional via [sentiment]."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from upwell._optional import require
from upwell.domain.core.errors import ConfigError, OptionalDependencyError
from upwell.domain.core.hashing import hash_value
from upwell.domain.data.view import as_datetime

_TOKEN = re.compile(r"[a-z']+")
_POSITIVE = {
    "beat": 1.0,
    "beats": 1.0,
    "growth": 0.7,
    "raise": 0.6,
    "upgrade": 0.8,
    "strong": 0.7,
    "profit": 0.6,
    "profits": 0.6,
    "surge": 0.8,
    "rally": 0.7,
    "bullish": 0.9,
    "outperform": 0.8,
    "record": 0.5,
    "expands": 0.5,
    "gain": 0.5,
    "gains": 0.5,
    "optimistic": 0.6,
    "buyback": 0.4,
    "dividend": 0.3,
}
_NEGATIVE = {
    "miss": -1.0,
    "misses": -1.0,
    "downgrade": -0.8,
    "weak": -0.7,
    "loss": -0.7,
    "losses": -0.7,
    "plunge": -0.9,
    "crash": -0.9,
    "bearish": -0.9,
    "lawsuit": -0.6,
    "probe": -0.4,
    "cuts": -0.6,
    "layoffs": -0.7,
    "default": -0.8,
    "fraud": -0.9,
    "recession": -0.7,
    "warns": -0.6,
    "warning": -0.6,
    "slump": -0.8,
    "falls": -0.5,
}


def score_text(text: str) -> float:
    tokens = _TOKEN.findall(text.lower())
    positive = sum(_POSITIVE.get(token, 0.0) for token in tokens if _POSITIVE.get(token, 0.0) > 0)
    negative = sum(-_NEGATIVE.get(token, 0.0) for token in tokens if _NEGATIVE.get(token, 0.0) < 0)
    total = positive + negative
    if total == 0:
        return 0.0
    return max(-1.0, min(1.0, (positive - negative) / total))


def _label(score: float, threshold: float) -> str:
    if score > threshold:
        return "positive"
    if score < -threshold:
        return "negative"
    return "neutral"


def score_items(
    items: Iterable[Mapping[str, Any]],
    *,
    model: str = "lexicon",
    relevance: str = "none",
    threshold: float = 0.0,
    as_of: str | None = None,
) -> list[dict[str, Any]]:
    model = model.lower()
    if model not in {"lexicon", "finbert"}:
        raise ConfigError(f"unknown sentiment model {model!r}; use lexicon or finbert")
    if relevance not in {"none", "llm"}:
        raise ConfigError("relevance is unknown; choose 'none' or 'llm'")
    cutoff = as_datetime(as_of) if as_of else None
    prompt_hash = hash_value({"model": model, "version": 1, "threshold": threshold})
    pipeline = None
    if model == "finbert":
        pipeline = _finbert_pipeline()
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        published = str(item.get("published_at") or "")
        if not published:
            continue
        if cutoff is not None and as_datetime(published) > cutoff:
            continue
        text = str(item.get("title") or item.get("text") or item.get("summary") or "")
        if model == "finbert" and pipeline is not None:
            score = _finbert_score(pipeline, text)
        else:
            score = score_text(text)
        rows.append(
            {
                "item_id": str(item.get("id") or index),
                "published_at": published,
                "score": round(score, 6),
                "label": _label(score, threshold),
                "model": model,
                "relevance": relevance,
                "prompt_hash": prompt_hash,
                "text": text[:280],
            }
        )
    return rows


def _finbert_pipeline() -> Any:
    try:
        transformers = require("transformers", extra="sentiment")
    except OptionalDependencyError as exc:
        raise OptionalDependencyError(
            'the sentiment extra is missing; install it with `uv tool install "upwell[sentiment]"`',
            extra="sentiment",
            hint="Or keep model='lexicon' for offline scoring.",
        ) from exc
    return transformers.pipeline("text-classification", model="ProsusAI/finbert", top_k=None)


def _finbert_score(pipeline: Any, text: str) -> float:
    labels = pipeline(text[:512])
    if labels and isinstance(labels[0], list):
        labels = labels[0]
    scores = {row["label"].lower(): float(row["score"]) for row in labels}
    return scores.get("positive", 0.0) - scores.get("negative", 0.0)
