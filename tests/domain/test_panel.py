"""Adversarial panel: no case without evidence, cited-only judge, disagreement map."""

from __future__ import annotations

from typing import Any

import pytest

from upwell.domain.core.errors import ConfigError, SchemaError
from upwell.domain.panel import debate, score_argument, validate_argument

CLAIM = {
    "schema": "upwell.record.v1",
    "id": "clm_9f3a",
    "kind": "claim",
    "evidence": ["art_1", "art_2"],
    "body": {"statement": "20d momentum survives 10bps costs", "status": "supported"},
}


def _citation(artifact: str, metric: str, tier: int = 1) -> dict[str, Any]:
    return {"artifact": artifact, "metric": metric, "value": 0.03, "tier": tier}


def test_argument_requires_evidence_assumptions_and_falsifier() -> None:
    base = {
        "stance": "for",
        "claim": "gross edge is positive",
        "evidence": [_citation("art_1", "gross_cagr")],
        "assumptions": ["fees stay at 10bps"],
        "falsifier": "net cagr below zero",
    }
    validated = validate_argument(base, allowed_artifacts={"art_1"})
    assert validated["evidence"][0]["tier"] == 1

    for field in ("evidence", "assumptions", "falsifier"):
        broken = dict(base)
        broken.pop(field)
        with pytest.raises(SchemaError, match=field):
            validate_argument(broken, allowed_artifacts={"art_1"})
    with pytest.raises(SchemaError, match="evidence"):
        validate_argument(
            {**base, "evidence": [_citation("art_unknown", "x")]}, allowed_artifacts={"art_1"}
        )
    with pytest.raises(SchemaError, match="T1-T3"):
        validate_argument(
            {**base, "evidence": [_citation("art_1", "news", tier=4)]},
            allowed_artifacts={"art_1"},
        )


def test_claim_with_no_evidence_returns_no_case_made() -> None:
    def should_not_be_called(request: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"model should not be called without evidence: {request}")

    result = debate(
        {"statement": "is this regime persistent?", "evidence": []},
        model=should_not_be_called,
    )
    assert result["bull"]["case"] == "no_case_made"
    assert result["bear"]["case"] == "no_case_made"
    assert result["outcome"] == "no_case_made"
    assert result["no_case_made"] is True
    assert result["verdict"] == "insufficient_evidence"
    assert result["disagreement_map"]["settled"] == []
    assert result["disagreement_map"]["contested"] == []
    assert result["disagreement_map"]["unresolved"]
    assert result["disagreement_map"]["pivot"]
    for key in ("settled", "contested", "unresolved", "pivot"):
        assert key in result

    # No model and no evidence is still an honest null, not a runtime error.
    assert debate({"statement": "no evidence here"})["outcome"] == "no_case_made"


def test_model_must_be_injected_when_there_is_evidence() -> None:
    with pytest.raises(ConfigError, match="model"):
        debate(CLAIM)


def _full_model(request: dict[str, Any]) -> dict[str, Any]:
    role = request["role"]
    round_number = request["round"]
    if role == "bull" and round_number == 1:
        return {
            "arguments": [
                {
                    "id": "arg_f1",
                    "claim": "gross edge is positive",
                    "evidence": [_citation("art_1", "gross_cagr", tier=1)],
                    "assumptions": ["taker fees stay at 10bps"],
                    "falsifier": "gross cagr below zero",
                },
                {
                    "id": "arg_f2",
                    "claim": "universe is survivorship clean",
                    "evidence": [_citation("art_1", "universe_clean", tier=1)],
                    "assumptions": ["listing dates are point-in-time"],
                    "falsifier": "delisted symbols missing",
                },
            ],
            "steel_man": {
                "claim": "cost drag consumes most of the gross edge",
                "evidence": [_citation("art_2", "cost_drag_ann", tier=1)],
                "assumptions": ["no maker rebate"],
                "falsifier": "realised slippage below 4bps",
            },
        }
    if role == "bear" and round_number == 1:
        return {
            "arguments": [
                {
                    "id": "arg_a1",
                    "claim": "cost drag consumes most of the edge",
                    "evidence": [_citation("art_2", "cost_drag_ann", tier=2)],
                    "assumptions": ["taker fees stay at 10bps"],
                    "falsifier": "realised slippage below 4bps",
                }
            ],
            "steel_man": {
                "claim": "gross edge is positive before costs",
                "evidence": [_citation("art_1", "gross_cagr", tier=1)],
                "assumptions": ["gross returns measured before fees"],
                "falsifier": "gross cagr negative",
            },
        }
    if role == "bull" and round_number == 2:
        return {
            "moves": [
                {
                    "argument_id": "arg_a1",
                    "move": "rebut",
                    "claim": "gross edge covers cost drag with maker fills",
                    "evidence": [_citation("art_1", "gross_cagr", tier=1)],
                    "assumptions": ["maker fees below 1bps"],
                    "falsifier": "slippage exceeds 6bps",
                }
            ]
        }
    if role == "bear" and round_number == 2:
        return {"moves": [{"argument_id": "arg_f2", "move": "concede"}]}
    if role in {"bull", "bear"} and round_number == 3:
        own = request.get("own_arguments", [])
        if not own:
            return {"closings": []}
        return {"closings": [{"argument_id": own[0]["id"], "text": "The cited case stands."}]}
    if role == "judge":
        return {
            "scores": {
                "arg_f1": 0.90,
                "arg_a1": 1.0,  # T2 cap is 0.85
                "arg_bogus": 1.0,
            },
            "verdict": "proceed_with_conditions",
            "confidence": 0.62,
            "decision": {"action": "paper_trade", "size_cap": "0.25x", "review_at": "2027-01-15"},
            "new_claim": "the judge must not add this",
        }
    if role == "cartographer":
        return {
            "settled": ["gross edge exists before costs"],
            "contested": [{"topic": "cost sustainability", "for": "arg_f1", "against": "arg_a1"}],
            "unresolved": ["regime persistence beyond 2024"],
            "pivot": "flips to stop if realised slippage exceeds 6bps",
        }
    return {}


def test_debate_scores_cited_arguments_and_builds_disagreement_map() -> None:
    result = debate(CLAIM, model=_full_model)
    assert result["bull"]["case"] == "made"
    assert result["bear"]["case"] == "made"
    assert result["verdict"] == "proceed_with_conditions"
    assert result["confidence"] == 0.62
    assert result["decision"]["action"] == "paper_trade"

    # Judge cannot score an uncited/unknown argument id, and T2 caps the score.
    assert "arg_bogus" in result["ignored_scores"]
    assert "arg_bogus" not in result["scores"]
    assert result["scores"]["arg_a1"] <= 0.85
    assert "new_claim" not in result

    # Round 2 concession becomes settled; rebuttal becomes contested map entry.
    assert any(arg["id"] == "arg_f2" and arg["status"] == "conceded" for arg in result["arguments"])
    assert [item["argument_id"] for item in result["concessions"]] == ["arg_f2"]
    assert "universe is survivorship clean" in result["settled"]
    assert "gross edge exists before costs" in result["settled"]
    assert result["unresolved"] == ["regime persistence beyond 2024"]
    assert result["pivot"] == "flips to stop if realised slippage exceeds 6bps"
    for entry in result["contested"]:
        assert set(entry) == {"topic", "for", "against"}
        assert entry["topic"]
        assert entry["for"].startswith("arg_f")
        assert entry["against"].startswith("arg_a")
    assert result["contested"]

    # Same inputs and model produce the same verdict and map deterministically.
    again = debate(CLAIM, model=_full_model)
    assert again["verdict"] == result["verdict"]
    assert again["disagreement_map"] == result["disagreement_map"]
    assert again["scores"] == result["scores"]
    assert again["panel_id"] == result["panel_id"]


def test_one_side_vacant_is_a_legal_verdict() -> None:
    def model(request: dict[str, Any]) -> dict[str, Any]:
        role = request["role"]
        if role == "bull":
            return {
                "arguments": [
                    {
                        "id": "arg_f1",
                        "claim": "gross edge is positive",
                        "evidence": [_citation("art_1", "gross_cagr")],
                        "assumptions": ["fees 10bps"],
                        "falsifier": "gross cagr below zero",
                    }
                ],
                "steel_man": {
                    "claim": "costs could consume the edge",
                    "evidence": [_citation("art_2", "cost_drag_ann")],
                    "assumptions": ["taker fees"],
                    "falsifier": "slippage below 4bps",
                },
            }
        if role == "bear":
            return {
                "case": "no_case_made",
                "searched": ["memory: cost", "knowledge: impact"],
                "found": [],
                "note": "no artifact supports a bear case",
            }
        return {}

    result = debate(CLAIM, model=model)
    assert result["bull"]["case"] == "made"
    assert result["bear"]["case"] == "no_case_made"
    assert result["bear"]["searched"] == ["memory: cost", "knowledge: impact"]
    assert result["verdict"] == "one_side_vacant"
    assert result["outcome"] == "one_side_vacant"
    assert result["vacant_side"] == "bear"
    assert result["unresolved"]


def test_side_that_returns_uncited_arguments_is_no_case_made() -> None:
    def model(request: dict[str, Any]) -> dict[str, Any]:
        if request["role"] == "bull":
            return {
                "arguments": [
                    {
                        "claim": "momentum works because markets trend",
                        "evidence": [],
                        "assumptions": [],
                        "falsifier": "",
                    }
                ],
                "steel_man": {"claim": "no", "evidence": []},
            }
        return {"case": "no_case_made", "searched": [], "found": [], "note": "nothing"}

    result = debate(CLAIM, model=model)
    assert result["bull"]["case"] == "no_case_made"
    assert result["bull"]["rejected"]
    assert result["outcome"] == "no_case_made"


def test_score_argument_prefers_tier_and_requires_falsifier() -> None:
    t1 = validate_argument(
        {
            "stance": "for",
            "claim": "edge",
            "evidence": [_citation("art_1", "gross_cagr", tier=1)],
            "assumptions": ["a"],
            "falsifier": "f",
        },
        allowed_artifacts={"art_1"},
    )
    t3 = validate_argument(
        {
            "stance": "for",
            "claim": "edge",
            "evidence": [_citation("art_1", "gross_cagr", tier=3)],
            "assumptions": ["a"],
            "falsifier": "f",
        },
        allowed_artifacts={"art_1"},
    )
    assert score_argument(t1) > score_argument(t3)
