"""Lexicon sentiment: deterministic, batched, and point-in-time filtered."""

from __future__ import annotations

from upwell.domain.quant.sentiment import score_items, score_text


def test_lexicon_scores_positive_and_negative_phrases() -> None:
    assert score_text("Strong earnings beat, upgrade and record profit") > 0.5
    assert score_text("Fraud probe, lawsuit and plunge") < -0.5
    assert score_text("The company held a meeting") == 0.0


def test_items_are_scored_and_labelled() -> None:
    rows = score_items(
        [
            {"id": "a", "title": "Strong growth beats", "published_at": "2024-01-15T22:00:00Z"},
            {
                "id": "b",
                "title": "Profit warning and layoffs",
                "published_at": "2024-01-16T22:00:00Z",
            },
        ],
        as_of="2024-01-16T00:00:00Z",
    )
    assert [row["item_id"] for row in rows] == ["a"]
    assert rows[0]["label"] == "positive"
    assert rows[0]["model"] == "lexicon"
    assert rows[0]["prompt_hash"]


def test_unknown_model_is_refused() -> None:
    import pytest

    from upwell.domain.core.errors import ConfigError

    with pytest.raises(ConfigError):
        score_items([], model="magic")
