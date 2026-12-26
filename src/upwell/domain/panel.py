"""Adversarial panel: bull, bear, judge and cartographer.

The protocol is deliberately mechanical:

* An argument is a claim, citations to evidence artifact ids, assumptions and a
  falsifier. Anything missing is rejected before the judge sees it.
* A side with no citable evidence reports ``no_case_made``.
* The judge only scores arguments that cite valid artifacts; unknown argument
  ids or extra free-text fields in a model response are ignored.
* The cartographer produces the disagreement map: settled, contested,
  unresolved and the pivot.

The module is framework-free and offline. Model calls go through the injected
``model(request) -> dict | JSON string`` callable; no network or API key is
touched here.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

from upwell.domain.core.errors import ConfigError, SchemaError
from upwell.domain.core.hashing import hash_value

ModelCallable = Callable[[dict[str, Any]], Any]

Stance = Literal["for", "against"]
Verdict = Literal[
    "proceed",
    "proceed_with_conditions",
    "stop",
    "insufficient_evidence",
    "one_side_vacant",
    "no_case_made",
]

NO_CASE_MADE = "no_case_made"
LEGAL_VERDICTS: tuple[str, ...] = (
    "proceed",
    "proceed_with_conditions",
    "stop",
    "insufficient_evidence",
    "one_side_vacant",
    "no_case_made",
)

_TIER_WEIGHT: dict[int, float] = {1: 1.0, 2: 0.85, 3: 0.7, 4: 0.2, 5: 0.0}
_TOKEN = re.compile(r"[a-z0-9_]+")
_SIDE_STANCE: dict[str, Stance] = {"bull": "for", "bear": "against"}
_STANCE_SIDE: dict[str, str] = {"for": "bull", "against": "bear"}


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def _normalise_stance(value: Any) -> Stance | None:
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    if lowered in {"for", "bull", "long", "pro", "support"}:
        return "for"
    if lowered in {"against", "bear", "short", "con", "oppose"}:
        return "against"
    return None


def _parse_model_response(raw: Any) -> Mapping[str, Any] | None:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
        return parsed if isinstance(parsed, Mapping) else None
    return None


def _call_model(model: ModelCallable, request: dict[str, Any]) -> Mapping[str, Any] | None:
    try:
        raw = model(request)
    except Exception:
        # A failing persona is an absent case, not a crashed debate.
        return None
    return _parse_model_response(raw)


def _normalise_claim_evidence(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise SchemaError("claim evidence is not a list; pass a list of artifact id strings")
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise SchemaError(
                "claim evidence contains an empty entry; use non-empty artifact id strings"
            )
        result.append(item.strip())
    return result


def _claim_view(claim: Any) -> dict[str, Any]:
    if isinstance(claim, str):
        return {"statement": claim.strip(), "body": {"statement": claim.strip()}, "evidence": []}
    if not isinstance(claim, Mapping):
        raise SchemaError("claim is not usable; pass a claim mapping or a plain statement string")
    if claim.get("schema") == "upwell.record.v1":
        body_raw = claim.get("body", {})
        body = dict(body_raw) if isinstance(body_raw, Mapping) else {}
        evidence = _normalise_claim_evidence(claim.get("evidence"))
    else:
        nested = claim.get("body")
        body = dict(nested) if isinstance(nested, Mapping) else dict(claim)
        if "evidence" in claim:
            evidence = _normalise_claim_evidence(claim.get("evidence"))
        else:
            evidence = _normalise_claim_evidence(body.get("evidence"))
    statement = (
        body.get("statement")
        or body.get("hypothesis")
        or claim.get("statement")
        or claim.get("hypothesis")
        or ""
    )
    if not isinstance(statement, str):
        statement = str(statement)
    statement = statement.strip()
    return {"statement": statement, "body": body, "evidence": evidence}


def _normalise_citation(item: Any, allowed: set[str]) -> dict[str, Any]:
    if isinstance(item, str):
        artifact = item.strip()
        metric: Any = None
        value: Any = None
        tier_raw: Any = 1
    elif isinstance(item, Mapping):
        artifact_raw = item.get("artifact") or item.get("artifact_id") or item.get("id")
        artifact = artifact_raw.strip() if isinstance(artifact_raw, str) else ""
        metric = item.get("metric")
        value = item.get("value")
        tier_raw = item.get("tier", 1)
    else:
        raise SchemaError(
            "evidence citation is invalid; pass an artifact id string or a citation mapping"
        )
    if not artifact:
        raise SchemaError(
            "evidence citation is missing an artifact id; provide a non-empty artifact id"
        )
    if artifact not in allowed:
        raise SchemaError(f"citation artifact {artifact!r} is not in the evidence pool")
    try:
        tier = int(tier_raw)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"citation tier {tier_raw!r} is not an integer 1..5") from exc
    if isinstance(tier_raw, bool) or tier < 1 or tier > 5:
        raise SchemaError(f"citation tier {tier_raw!r} is not an integer 1..5")
    citation: dict[str, Any] = {"artifact": artifact, "tier": tier}
    if isinstance(metric, str) and metric.strip():
        citation["metric"] = metric.strip()
    if value is not None:
        citation["value"] = value
    return citation


def validate_argument(
    argument: Mapping[str, Any],
    *,
    stance: Stance | str | None = None,
    allowed_artifacts: Sequence[str] | set[str] | None = None,
    round_number: int = 1,
) -> dict[str, Any]:
    """Validate one argument; raises :class:`SchemaError` on missing fields."""
    if not isinstance(argument, Mapping):
        raise SchemaError(
            "argument is not a mapping; "
            "pass a dict with side, claim, evidence, assumptions and falsifier"
        )
    expected = _normalise_stance(stance) if stance is not None else None
    actual = _normalise_stance(argument.get("stance"))
    if expected is not None and actual is not None and actual != expected:
        raise SchemaError(
            "argument stance does not match its side; align stance with the bull/bear side"
        )
    final_stance = expected or actual
    if final_stance is None:
        final_stance = _normalise_stance(argument.get("side"))
    if final_stance is None:
        raise SchemaError("argument has an invalid stance; set stance to 'for' or 'against'")

    claim_raw = argument.get("claim") or argument.get("statement")
    if not isinstance(claim_raw, str) or not claim_raw.strip():
        raise SchemaError("argument is missing a claim; set 'claim' to the point being defended")
    claim = claim_raw.strip()

    evidence_raw = argument.get("evidence")
    if evidence_raw is None or isinstance(evidence_raw, (str, bytes, bytearray)):
        raise SchemaError(
            "argument is missing evidence; provide a list of artifact ids that support the claim"
        )
    if not isinstance(evidence_raw, Sequence) or not list(evidence_raw):
        raise SchemaError(
            "argument is missing evidence; provide a list of artifact ids that support the claim"
        )
    evidence_items = list(evidence_raw)
    if allowed_artifacts is None:
        collected: set[str] = set()
        for item in evidence_items:
            if isinstance(item, str):
                artifact_id = item.strip()
            elif isinstance(item, Mapping):
                raw_art = item.get("artifact") or item.get("artifact_id") or item.get("id")
                artifact_id = raw_art.strip() if isinstance(raw_art, str) else ""
            else:
                artifact_id = ""
            if not artifact_id:
                raise SchemaError(
                    "argument evidence has no artifact ids; "
                    "cite at least one supporting artifact id"
                )
            collected.add(artifact_id)
        allowed = collected
    else:
        allowed = set(allowed_artifacts)
    citations = [_normalise_citation(item, allowed) for item in evidence_items]
    if not citations:
        raise SchemaError("argument cites no artifacts; add at least one evidence artifact id")
    if not any(int(c["tier"]) <= 3 for c in citations):
        raise SchemaError(
            "argument has only low-grade citations; "
            "cite at least one T1-T3 artifact that can decide the point"
        )

    assumptions_raw = argument.get("assumptions")
    if (
        assumptions_raw is None
        or isinstance(assumptions_raw, (str, bytes, bytearray))
        or not isinstance(assumptions_raw, Sequence)
    ):
        raise SchemaError(
            "argument is missing assumptions; list the assumptions this argument relies on"
        )
    assumptions: list[str] = []
    for item in list(assumptions_raw):
        if not isinstance(item, str) or not item.strip():
            raise SchemaError(
                "an assumption entry is empty; replace each entry with a non-empty sentence"
            )
        assumptions.append(item.strip())
    if not assumptions:
        raise SchemaError("argument states no assumptions; add at least one explicit assumption")

    falsifier_raw = argument.get("falsifier")
    if not isinstance(falsifier_raw, str) or not falsifier_raw.strip():
        raise SchemaError(
            "argument is missing a falsifier; state what evidence would disprove this argument"
        )
    falsifier = falsifier_raw.strip()

    result: dict[str, Any] = {
        "stance": final_stance,
        "claim": claim,
        "evidence": citations,
        "assumptions": assumptions,
        "falsifier": falsifier,
        "round": int(argument.get("round", round_number) or round_number),
        "status": str(argument.get("status", "standing") or "standing"),
    }
    argument_id = argument.get("id")
    if isinstance(argument_id, str) and argument_id.strip():
        result["id"] = argument_id.strip()
    return result


def verify_argument_citations(
    argument: Mapping[str, Any], allowed_artifacts: Sequence[str] | set[str]
) -> bool:
    """True when every cited artifact is non-empty, known and structurally valid."""
    allowed = set(allowed_artifacts)
    evidence = argument.get("evidence")
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes, bytearray)):
        return False
    if not list(evidence):
        return False
    for item in list(evidence):
        if not isinstance(item, Mapping):
            return False
        artifact = item.get("artifact")
        tier = item.get("tier", 1)
        if not isinstance(artifact, str) or artifact not in allowed:
            return False
        if isinstance(tier, bool) or not isinstance(tier, int) or tier < 1 or tier > 5:
            return False
    return True


def _next_argument_id(used: set[str], stance: Stance) -> str:
    prefix = "f" if stance == "for" else "a"
    counter = 1
    while True:
        candidate = f"arg_{prefix}{counter}"
        if candidate not in used:
            used.add(candidate)
            return candidate
        counter += 1


def _assign_id(argument: dict[str, Any], used: set[str], stance: Stance) -> dict[str, Any]:
    supplied = argument.get("id")
    if isinstance(supplied, str) and supplied.strip() and supplied.strip() not in used:
        argument["id"] = supplied.strip()
        used.add(argument["id"])
        return argument
    argument["id"] = _next_argument_id(used, stance)
    return argument


def _no_case(
    *,
    side: str,
    searched: Sequence[str] | None = None,
    note: str | None = None,
    found: Sequence[str] | None = None,
    rejected: Sequence[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": f"arg_{'f' if side == 'bull' else 'a'}0",
        "stance": _SIDE_STANCE[side],
        "side": side,
        "case": NO_CASE_MADE,
        "searched": list(searched) if searched is not None else [],
        "found": list(found) if found is not None else [],
        "note": note or "no citable artifact supports a case",
    }
    if rejected:
        payload["rejected"] = list(rejected)
    return payload


def _opening(
    response: Mapping[str, Any] | None,
    *,
    side: str,
    allowed: set[str],
    used_ids: set[str],
    max_args: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stance = _SIDE_STANCE[side]
    if response is None:
        return _no_case(side=side, note="no response from model"), []
    if response.get("case") == NO_CASE_MADE or response.get("no_case_made") is True:
        searched = response.get("searched")
        note = response.get("note")
        return (
            _no_case(
                side=side,
                searched=[str(item) for item in searched]
                if isinstance(searched, Sequence) and not isinstance(searched, str)
                else [],
                note=str(note) if isinstance(note, str) and note.strip() else None,
                found=[str(item) for item in response.get("found", [])]
                if isinstance(response.get("found"), Sequence)
                and not isinstance(response.get("found"), str)
                else [],
            ),
            [],
        )

    raw_args = response.get("arguments")
    if raw_args is None and response.get("claim") is not None:
        raw_args = [response]
    if not isinstance(raw_args, Sequence) or isinstance(raw_args, (str, bytes, bytearray)):
        return _no_case(side=side, note="model returned no argument list"), []

    arguments: list[dict[str, Any]] = []
    rejected: list[str] = []
    for raw in list(raw_args)[: max(0, max_args)]:
        try:
            validated = validate_argument(
                raw,
                stance=stance,
                allowed_artifacts=allowed,
                round_number=1,
            )
        except SchemaError as exc:
            rejected.append(str(exc))
            continue
        validated["round"] = 1
        validated["status"] = "standing"
        validated["side"] = side
        arguments.append(_assign_id(validated, used_ids, stance))

    if not arguments:
        return (
            _no_case(
                side=side,
                note="no valid cited argument was made",
                rejected=rejected,
            ),
            [],
        )

    steel_raw = response.get("steel_man") or response.get("steelman") or response.get("steel-man")
    if steel_raw is None:
        return (
            _no_case(
                side=side,
                note="no steel-man supplied; opening rejected",
                rejected=rejected,
            ),
            [],
        )
    opposite = "against" if stance == "for" else "for"
    try:
        steel = validate_argument(
            steel_raw,
            stance=opposite,
            allowed_artifacts=allowed,
            round_number=1,
        )
    except SchemaError as exc:
        rejected.append(f"steel-man: {exc}")
        return (
            _no_case(
                side=side,
                note="invalid steel-man; opening rejected",
                rejected=rejected,
            ),
            [],
        )
    steel["id"] = f"steel_{side}"
    steel["round"] = 1
    steel["status"] = "steel_man"

    side_payload: dict[str, Any] = {
        "stance": stance,
        "side": side,
        "case": "made",
        "arguments": arguments,
        "argument_ids": [str(item["id"]) for item in arguments],
        "steel_man": steel,
    }
    if rejected:
        side_payload["rejected"] = rejected
    return side_payload, arguments


def _citation_keys(argument: Mapping[str, Any]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    evidence = argument.get("evidence")
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes, bytearray)):
        return keys
    for item in list(evidence):
        if isinstance(item, Mapping):
            artifact = str(item.get("artifact", ""))
            metric = str(item.get("metric", ""))
            keys.add((artifact, metric))
    return keys


def _round_two(
    response: Mapping[str, Any] | None,
    *,
    side: str,
    opponent_side: str,
    own_arguments: list[dict[str, Any]],
    opponent_arguments: list[dict[str, Any]],
    arguments_by_id: dict[str, dict[str, Any]],
    allowed: set[str],
    used_ids: set[str],
    round_number: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply rebuttal moves; returns (new_arguments, concessions)."""
    if response is None:
        return [], []
    raw_moves = response.get("moves")
    if not isinstance(raw_moves, Sequence) or isinstance(raw_moves, (str, bytes, bytearray)):
        return [], []
    stance = _SIDE_STANCE[side]
    new_arguments: list[dict[str, Any]] = []
    concessions: list[dict[str, Any]] = []
    for raw_move in list(raw_moves):
        if not isinstance(raw_move, Mapping):
            continue
        target_raw = (
            raw_move.get("argument_id")
            or raw_move.get("target")
            or raw_move.get("target_id")
            or raw_move.get("id")
        )
        if not isinstance(target_raw, str):
            continue
        target = arguments_by_id.get(target_raw.strip())
        if target is None or target.get("side") != opponent_side:
            continue
        if target.get("status") not in {"standing", "contested"}:
            continue
        move = raw_move.get("move") or raw_move.get("action") or raw_move.get("type")
        move_name = str(move).strip().lower() if move is not None else ""
        if (
            move_name in {"concede", "conceded", "accept", "accepts", "fold"}
            or raw_move.get("concede") is True
        ):
            target["status"] = "conceded"
            target["conceded_by"] = side
            target["conceded_round"] = round_number
            concessions.append(
                {
                    "argument_id": target["id"],
                    "by": side,
                    "round": round_number,
                    "claim": target.get("claim"),
                }
            )
            continue
        if move_name not in {"rebut", "rebuttal", "counter", "counters", "countered"} and not (
            raw_move.get("evidence") or raw_move.get("new_evidence")
        ):
            continue
        nested = raw_move.get("argument")
        payload: dict[str, Any] = dict(nested) if isinstance(nested, Mapping) else {}
        for key in (
            "claim",
            "statement",
            "evidence",
            "assumptions",
            "falsifier",
            "stance",
            "id",
        ):
            if key in raw_move and key not in payload:
                payload[key] = raw_move[key]
        if "evidence" not in payload and "new_evidence" in raw_move:
            payload["evidence"] = raw_move["new_evidence"]
        if "stance" not in payload:
            payload["stance"] = stance
        payload["round"] = round_number
        try:
            counter = validate_argument(
                payload,
                stance=stance,
                allowed_artifacts=allowed,
                round_number=round_number,
            )
        except SchemaError:
            continue
        if not (_citation_keys(counter) - _citation_keys(target)):
            continue
        counter["round"] = round_number
        counter["status"] = "standing"
        counter["side"] = side
        counter["rebuts"] = target["id"]
        counter = _assign_id(counter, used_ids, stance)
        new_arguments.append(counter)
        own_arguments.append(counter)
        arguments_by_id[str(counter["id"])] = counter
        target["status"] = "contested"
        target.setdefault("rebutted_by", []).append(counter["id"])
        target.setdefault("contested_round", round_number)
    return new_arguments, concessions


def _round_three(
    response: Mapping[str, Any] | None,
    *,
    side: str,
    own_arguments: list[dict[str, Any]],
) -> None:
    if response is None:
        return
    closings = response.get("closings")
    if not isinstance(closings, Sequence) or isinstance(closings, (str, bytes, bytearray)):
        return
    own_by_id = {str(item.get("id")): item for item in own_arguments}
    for closing in list(closings):
        if not isinstance(closing, Mapping):
            continue
        arg_id = closing.get("argument_id") or closing.get("id")
        text = closing.get("text") or closing.get("closing")
        if not isinstance(arg_id, str) or not isinstance(text, str) or not text.strip():
            continue
        target = own_by_id.get(arg_id.strip())
        if target is None or target.get("status") not in {"standing", "contested"}:
            continue
        # Closing cannot add evidence; keep only the one-sentence text.
        target["closing"] = text.strip()


def score_argument(argument: Mapping[str, Any]) -> float:
    """Deterministic cited-evidence score, capped by the strongest tier."""
    evidence = argument.get("evidence")
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes, bytearray)):
        return 0.0
    weights: list[float] = []
    for citation in list(evidence):
        if not isinstance(citation, Mapping):
            continue
        tier = citation.get("tier", 1)
        if isinstance(tier, int) and not isinstance(tier, bool) and tier in _TIER_WEIGHT:
            weight = _TIER_WEIGHT[tier]
            if tier <= 3:
                weights.append(weight)
    if not weights:
        return 0.0
    best = max(weights)
    if best <= 0:
        return 0.0
    falsifier = argument.get("falsifier")
    assumptions = argument.get("assumptions")
    has_falsifier = isinstance(falsifier, str) and bool(falsifier.strip())
    has_assumptions = (
        isinstance(assumptions, Sequence)
        and not isinstance(assumptions, (str, bytes, bytearray))
        and bool(list(assumptions))
    )
    raw = 0.75 * best + (0.15 if has_falsifier else 0.0) + (0.10 if has_assumptions else 0.0)
    return round(min(best, raw), 4)


def _judge_scores(
    arguments: list[dict[str, Any]],
    judge_response: Mapping[str, Any] | None,
) -> tuple[dict[str, float], list[str]]:
    scorable = [arg for arg in arguments if arg.get("status") in {"standing", "contested"}]
    model_scores: Mapping[str, Any] = {}
    if judge_response is not None:
        raw_scores = judge_response.get("scores")
        if isinstance(raw_scores, Mapping):
            model_scores = raw_scores
    scores: dict[str, float] = {}
    ignored: list[str] = []
    for arg_id, raw_score in model_scores.items():
        if not isinstance(arg_id, str) or arg_id not in {str(a.get("id")) for a in scorable}:
            ignored.append(str(arg_id))
            continue
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            ignored.append(str(arg_id))
            continue
        proposed = max(0.0, min(1.0, float(raw_score)))
        # A judge may lower a score, never exceed the citation's tier cap.
        arg = next(a for a in scorable if a.get("id") == arg_id)
        cap = score_argument(arg)
        scores[arg_id] = round(min(proposed, cap), 4) if cap > 0 else 0.0
    for arg in scorable:
        arg_id = str(arg.get("id"))
        if arg_id not in scores:
            scores[arg_id] = score_argument(arg)
    # Any model score for an argument with no citations is structurally void.
    for arg in arguments:
        arg_id = str(arg.get("id"))
        if arg.get("status") not in {"standing", "contested"}:
            scores.pop(arg_id, None)
    return scores, ignored


def _pair_similarity(bull_arg: Mapping[str, Any], bear_arg: Mapping[str, Any]) -> float:
    bull_metrics = {
        str(item.get("metric"))
        for item in cast(Sequence[Any], bull_arg.get("evidence") or [])
        if isinstance(item, Mapping) and item.get("metric")
    }
    bear_metrics = {
        str(item.get("metric"))
        for item in cast(Sequence[Any], bear_arg.get("evidence") or [])
        if isinstance(item, Mapping) and item.get("metric")
    }
    shared_metrics = len(bull_metrics & bear_metrics)
    ta = _tokens(str(bull_arg.get("claim", "")))
    tb = _tokens(str(bear_arg.get("claim", "")))
    union = ta | tb
    jaccard = len(ta & tb) / len(union) if union else 0.0
    return shared_metrics * 2.0 + jaccard


def _topic_for_pair(bull_arg: Mapping[str, Any], bear_arg: Mapping[str, Any]) -> str:
    metrics: set[str] = set()
    for arg in (bull_arg, bear_arg):
        evidence = arg.get("evidence")
        if isinstance(evidence, Sequence) and not isinstance(evidence, (str, bytes, bytearray)):
            for item in list(evidence):
                if isinstance(item, Mapping) and isinstance(item.get("metric"), str):
                    metrics.add(str(item["metric"]))
    if metrics:
        return ", ".join(sorted(metrics)[:3])
    left = str(bull_arg.get("claim", "")).strip()
    right = str(bear_arg.get("claim", "")).strip()
    shorter = left if len(left) <= len(right) else right
    return shorter[:120] if shorter else "contested point"


def _valid_contested(
    raw: Any, arguments_by_id: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    result: list[dict[str, Any]] = []
    for item in list(raw):
        if not isinstance(item, Mapping):
            continue
        topic = item.get("topic")
        for_id = item.get("for")
        against_id = item.get("against")
        if not isinstance(topic, str) or not topic.strip():
            continue
        if not isinstance(for_id, str) or not isinstance(against_id, str):
            continue
        for_arg = arguments_by_id.get(for_id)
        against_arg = arguments_by_id.get(against_id)
        if for_arg is None or against_arg is None:
            continue
        if for_arg.get("stance") != "for" or against_arg.get("stance") != "against":
            continue
        result.append({"topic": topic.strip(), "for": for_id, "against": against_id})
    return result


def _string_list(raw: Any) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    result: list[str] = []
    for item in list(raw):
        if isinstance(item, str) and item.strip():
            result.append(item.strip())
    return result


def _build_map(
    *,
    claim_statement: str,
    claim_body: Mapping[str, Any],
    arguments: list[dict[str, Any]],
    scores: Mapping[str, float],
    bull_case: bool,
    bear_case: bool,
    vacant_side: str | None,
    judge_response: Mapping[str, Any] | None,
    cartographer_response: Mapping[str, Any] | None,
) -> dict[str, Any]:
    arguments_by_id = {str(arg.get("id")): arg for arg in arguments}
    standing = [arg for arg in arguments if arg.get("status") in {"standing", "contested"}]

    settled: list[str] = []
    for arg in arguments:
        if arg.get("status") == "conceded":
            claim_text = str(arg.get("claim", "")).strip()
            if claim_text and claim_text not in settled:
                settled.append(claim_text)

    contested: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for arg in arguments:
        rebuts = arg.get("rebuts")
        if not isinstance(rebuts, str):
            continue
        target = arguments_by_id.get(rebuts)
        if target is None:
            continue
        if arg.get("stance") == "against" and target.get("stance") == "for":
            bull_arg, bear_arg = target, arg
        elif arg.get("stance") == "for" and target.get("stance") == "against":
            bull_arg, bear_arg = arg, target
        else:
            continue
        pair = (str(bull_arg.get("id")), str(bear_arg.get("id")))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        contested.append(
            {
                "topic": _topic_for_pair(bull_arg, bear_arg),
                "for": pair[0],
                "against": pair[1],
            }
        )

    remaining_bull = [a for a in standing if a.get("stance") == "for"]
    remaining_bear = [a for a in standing if a.get("stance") == "against"]
    if not contested and remaining_bull and remaining_bear:
        while remaining_bull and remaining_bear:
            best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
            best_similarity = -1.0
            for bull_arg in remaining_bull:
                for bear_arg in remaining_bear:
                    similarity = _pair_similarity(bull_arg, bear_arg)
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_pair = (bull_arg, bear_arg)
            if best_pair is None:
                break
            bull_arg, bear_arg = best_pair
            pair = (str(bull_arg.get("id")), str(bear_arg.get("id")))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                contested.append(
                    {
                        "topic": _topic_for_pair(bull_arg, bear_arg),
                        "for": pair[0],
                        "against": pair[1],
                    }
                )
            remaining_bull.remove(bull_arg)
            remaining_bear.remove(bear_arg)

    unresolved: list[str] = []
    body_unresolved = claim_body.get("unresolved")
    for item in _string_list(body_unresolved):
        if item not in unresolved:
            unresolved.append(item)
    if not bull_case and not bear_case:
        note = "no artifact evidence supported either side"
        if note not in unresolved:
            unresolved.append(note)
    elif vacant_side is not None:
        note = f"{vacant_side} side made no case"
        if note not in unresolved:
            unresolved.append(note)

    # Merge judge and then cartographer proposals, validating every id.
    for response in (judge_response, cartographer_response):
        if response is None:
            continue
        for item in _string_list(response.get("settled")):
            if item not in settled:
                settled.append(item)
        for entry in _valid_contested(response.get("contested"), arguments_by_id):
            match = next(
                (
                    existing
                    for existing in contested
                    if existing["for"] == entry["for"] and existing["against"] == entry["against"]
                ),
                None,
            )
            if match is None:
                contested.append(entry)
            else:
                match["topic"] = entry["topic"]
        for item in _string_list(response.get("unresolved")):
            if item not in unresolved:
                unresolved.append(item)

    pivot = ""
    for response in (judge_response, cartographer_response):
        if response is None:
            continue
        raw_pivot = response.get("pivot")
        if isinstance(raw_pivot, str) and raw_pivot.strip():
            pivot = raw_pivot.strip()

    if not pivot:
        if not bull_case and not bear_case:
            pivot = "new data or a new venue would reopen the question"
        elif vacant_side is not None:
            pivot = f"evidence from the {vacant_side} side would reopen the question"
        else:
            ordered = sorted(
                standing,
                key=lambda arg: (-scores.get(str(arg.get("id")), 0.0), str(arg.get("id"))),
            )
            for arg in ordered:
                falsifier = arg.get("falsifier")
                if isinstance(falsifier, str) and falsifier.strip():
                    pivot = falsifier.strip()
                    break
            if not pivot:
                pivot = "new evidence against the surviving case"

    return {
        "settled": settled,
        "contested": contested,
        "unresolved": unresolved,
        "pivot": pivot,
    }


def _side_score(side_args: list[dict[str, Any]], scores: Mapping[str, float]) -> float:
    values = [
        scores.get(str(arg.get("id")), 0.0)
        for arg in side_args
        if arg.get("status") in {"standing", "contested"}
    ]
    return max(values) if values else 0.0


def _deterministic_verdict(
    *,
    bull_case: bool,
    bear_case: bool,
    bull_score: float,
    bear_score: float,
    contested: Sequence[Mapping[str, Any]],
) -> Verdict:
    if not bull_case and not bear_case:
        return "insufficient_evidence"
    if bull_case and not bear_case:
        return "one_side_vacant"
    if bear_case and not bull_case:
        return "one_side_vacant"
    if bull_score > bear_score:
        return "proceed_with_conditions" if contested else "proceed"
    if bear_score > bull_score:
        return "stop"
    return "insufficient_evidence"


def debate(
    claim: Any,
    *,
    model: ModelCallable | None = None,
    evidence_pool: Sequence[str] | None = None,
    max_rounds: int = 3,
    max_args_per_side: int = 4,
    max_evidence_fetches: int = 12,
    panel_id: str | None = None,
) -> dict[str, Any]:
    """Run a bull/bear/judge/cartographer panel over a claim.

    The model callable receives a request dict with ``role`` (bull, bear,
    judge, cartographer), ``round`` and the current claim/evidence/arguments.
    It may return a mapping or a JSON string. Missing or uncited material is
    handled mechanically: the side reports ``no_case_made``.
    """
    if max_rounds < 1:
        raise SchemaError("max_rounds is below 1; allow at least one debate round")
    if max_args_per_side < 1:
        raise SchemaError("max_args_per_side is below 1; allow at least one argument per side")
    evidence_fetches = max(0, int(max_evidence_fetches))

    view = _claim_view(claim)
    statement = view["statement"]
    claim_evidence: list[str] = view["evidence"]
    extra_pool: list[str] = []
    if evidence_pool is not None:
        for item in evidence_pool:
            if not isinstance(item, str) or not item.strip():
                raise SchemaError(
                    "evidence_pool contains an empty entry; use non-empty artifact id strings"
                )
            if item.strip() not in claim_evidence and item.strip() not in extra_pool:
                extra_pool.append(item.strip())
    if evidence_fetches:
        extra_pool = extra_pool[:evidence_fetches]
    pool = [*claim_evidence, *extra_pool]
    allowed = set(pool)

    if not statement:
        raise SchemaError("panel has no claim statement; provide a claim mapping or statement")
    if panel_id is None:
        digest = hash_value({"statement": statement, "evidence": pool})
        panel_id = f"panel_{digest[:10]}"

    used_ids: set[str] = set()
    arguments: list[dict[str, Any]] = []
    rounds_run = 0
    concessions: list[dict[str, Any]] = []

    # A claim with no artifact evidence cannot make a case on either side.
    if not allowed:
        bull_side = _no_case(
            side="bull",
            searched=["claim.evidence"],
            note="claim carries no evidence artifact ids",
        )
        bear_side = _no_case(
            side="bear",
            searched=["claim.evidence"],
            note="claim carries no evidence artifact ids",
        )
        judge_response: Mapping[str, Any] | None = None
        cartographer_response: Mapping[str, Any] | None = None
        scores: dict[str, float] = {}
        ignored_scores: list[str] = []
    else:
        if model is None:
            raise ConfigError("panel has no model callable; inject a model when calling the panel")
        base_request: dict[str, Any] = {
            "panel_id": panel_id,
            "claim": {
                "statement": statement,
                "body": view["body"],
                "evidence": claim_evidence,
            },
            "evidence_pool": sorted(allowed),
            "constraints": {
                "max_rounds": max_rounds,
                "max_args_per_side": max_args_per_side,
                "max_evidence_fetches": evidence_fetches,
            },
        }

        rounds_run = 1
        bull_response = _call_model(
            model,
            {
                **base_request,
                "role": "bull",
                "round": 1,
                "stance": "for",
            },
        )
        bull_side, bull_args = _opening(
            bull_response,
            side="bull",
            allowed=allowed,
            used_ids=used_ids,
            max_args=max_args_per_side,
        )
        bear_response = _call_model(
            model,
            {
                **base_request,
                "role": "bear",
                "round": 1,
                "stance": "against",
            },
        )
        bear_side, bear_args = _opening(
            bear_response,
            side="bear",
            allowed=allowed,
            used_ids=used_ids,
            max_args=max_args_per_side,
        )
        arguments.extend(bull_args)
        arguments.extend(bear_args)
        arguments_by_id = {str(arg["id"]): arg for arg in arguments}

        bull_case = bool(bull_args)
        bear_case = bool(bear_args)
        contested_pairs_exist = bull_case and bear_case

        if bull_case and bear_case and max_rounds >= 2:
            rounds_run = 2
            bull_move_response = _call_model(
                model,
                {
                    **base_request,
                    "role": "bull",
                    "round": 2,
                    "stance": "for",
                    "opposing_arguments": [dict(a) for a in bear_args],
                    "own_arguments": [dict(a) for a in bull_args],
                },
            )
            _new_bull, bull_concessions = _round_two(
                bull_move_response,
                side="bull",
                opponent_side="bear",
                own_arguments=bull_args,
                opponent_arguments=bear_args,
                arguments_by_id=arguments_by_id,
                allowed=allowed,
                used_ids=used_ids,
                round_number=2,
            )
            concessions.extend(bull_concessions)
            arguments = [
                arg for arg in arguments_by_id.values() if arg.get("status") != "steel_man"
            ]
            bear_move_response = _call_model(
                model,
                {
                    **base_request,
                    "role": "bear",
                    "round": 2,
                    "stance": "against",
                    "opposing_arguments": [dict(a) for a in bull_args],
                    "own_arguments": [dict(a) for a in bear_args],
                },
            )
            _new_bear, bear_concessions = _round_two(
                bear_move_response,
                side="bear",
                opponent_side="bull",
                own_arguments=bear_args,
                opponent_arguments=bull_args,
                arguments_by_id=arguments_by_id,
                allowed=allowed,
                used_ids=used_ids,
                round_number=2,
            )
            concessions.extend(bear_concessions)
            arguments = [
                arg for arg in arguments_by_id.values() if arg.get("status") != "steel_man"
            ]
            # Recompute side argument lists after potential rebuttals.
            bull_args = [a for a in arguments if a.get("side") == "bull"]
            bear_args = [a for a in arguments if a.get("side") == "bear"]
            contested_pairs_exist = any(a.get("status") == "contested" for a in arguments)

        if bull_case and bear_case and max_rounds >= 3 and contested_pairs_exist:
            rounds_run = 3
            bull_close = _call_model(
                model,
                {
                    **base_request,
                    "role": "bull",
                    "round": 3,
                    "stance": "for",
                    "own_arguments": [dict(a) for a in bull_args],
                },
            )
            _round_three(bull_close, side="bull", own_arguments=bull_args)
            bear_close = _call_model(
                model,
                {
                    **base_request,
                    "role": "bear",
                    "round": 3,
                    "stance": "against",
                    "own_arguments": [dict(a) for a in bear_args],
                },
            )
            _round_three(bear_close, side="bear", own_arguments=bear_args)

        # Replace side argument snapshots with the final argument dicts.
        for side_name, side_args in (("bull", bull_args), ("bear", bear_args)):
            side_obj = bull_side if side_name == "bull" else bear_side
            if side_obj.get("case") == "made":
                side_obj["arguments"] = side_args
                side_obj["argument_ids"] = [str(item.get("id")) for item in side_args]

        judge_request = {
            **base_request,
            "role": "judge",
            "round": rounds_run,
            "arguments": [dict(a) for a in arguments],
            "instructions": "score only cited arguments; no new claims",
        }
        judge_response = _call_model(model, judge_request)
        scores, ignored_scores = _judge_scores(arguments, judge_response)

        bull_score = _side_score(bull_args, scores)
        bear_score = _side_score(bear_args, scores)
        vacant_side: str | None = None
        if bull_case and not bear_case:
            vacant_side = "bear"
        elif bear_case and not bull_case:
            vacant_side = "bull"

        base_map = _build_map(
            claim_statement=statement,
            claim_body=view["body"],
            arguments=arguments,
            scores=scores,
            bull_case=bull_case,
            bear_case=bear_case,
            vacant_side=vacant_side,
            judge_response=judge_response,
            cartographer_response=None,
        )
        cartographer_request = {
            **base_request,
            "role": "cartographer",
            "round": rounds_run,
            "arguments": [dict(a) for a in arguments],
            "scores": dict(scores),
            "draft_map": base_map,
        }
        cartographer_response = _call_model(model, cartographer_request)

    bull_score = (
        0.0
        if not allowed
        else _side_score([a for a in arguments if a.get("side") == "bull"], scores)
    )
    bear_score = (
        0.0
        if not allowed
        else _side_score([a for a in arguments if a.get("side") == "bear"], scores)
    )
    bull_case = bool(allowed and bull_side.get("case") == "made")
    bear_case = bool(allowed and bear_side.get("case") == "made")
    vacant_side = None
    if bull_case and not bear_case:
        vacant_side = "bear"
    elif bear_case and not bull_case:
        vacant_side = "bull"

    disagreement_map = _build_map(
        claim_statement=statement,
        claim_body=view["body"],
        arguments=arguments,
        scores=scores,
        bull_case=bull_case,
        bear_case=bear_case,
        vacant_side=vacant_side,
        judge_response=judge_response,
        cartographer_response=cartographer_response,
    )
    settled = disagreement_map["settled"]
    contested = disagreement_map["contested"]
    unresolved = disagreement_map["unresolved"]
    pivot = disagreement_map["pivot"]

    if not bull_case and not bear_case:
        verdict: str = "insufficient_evidence"
    elif vacant_side is not None:
        verdict = "one_side_vacant"
    else:
        verdict = _deterministic_verdict(
            bull_case=bull_case,
            bear_case=bear_case,
            bull_score=bull_score,
            bear_score=bear_score,
            contested=contested,
        )
        if judge_response is not None:
            proposed = judge_response.get("verdict")
            if proposed in {"proceed", "proceed_with_conditions", "stop", "insufficient_evidence"}:
                verdict = str(proposed)

    if (verdict == "insufficient_evidence" and not allowed) or (not bull_case and not bear_case):
        outcome = NO_CASE_MADE
    else:
        outcome = verdict

    confidence: float
    if (
        judge_response is not None
        and isinstance(judge_response.get("confidence"), (int, float))
        and not isinstance(judge_response.get("confidence"), bool)
    ):
        confidence = max(0.0, min(1.0, float(judge_response["confidence"])))
    elif not bull_case and not bear_case:
        confidence = 0.0
    elif vacant_side is not None:
        confidence = 0.5
    else:
        confidence = round(min(0.95, 0.5 + abs(bull_score - bear_score) / 2.0), 4)

    decision: Any
    if judge_response is not None and isinstance(judge_response.get("decision"), Mapping):
        decision = dict(cast(Mapping[str, Any], judge_response["decision"]))
    elif verdict == "proceed":
        decision = {"action": "proceed"}
    elif verdict == "proceed_with_conditions":
        decision = {"action": "proceed", "conditions": [pivot]}
    elif verdict == "stop":
        decision = {"action": "stop"}
    elif verdict == "one_side_vacant":
        decision = {"action": "hold", "vacant_side": vacant_side}
    else:
        decision = {"action": "hold", "reason": outcome}

    result: dict[str, Any] = {
        "panel_id": panel_id,
        "claim": {"statement": statement, "evidence": claim_evidence},
        "rounds": rounds_run,
        "bull": bull_side,
        "bear": bear_side,
        "arguments": arguments,
        "concessions": concessions,
        "scores": scores,
        "ignored_scores": ignored_scores,
        "side_scores": {"bull": bull_score, "bear": bear_score},
        "verdict": verdict,
        "outcome": outcome,
        "confidence": confidence,
        "vacant_side": vacant_side,
        "settled": settled,
        "contested": contested,
        "unresolved": unresolved,
        "pivot": pivot,
        "disagreement_map": disagreement_map,
        "decision": decision,
    }
    result["no_case_made"] = not bull_case and not bear_case
    return result


# Friendly alias used by the TUI/CLI wiring.
run_panel = debate
