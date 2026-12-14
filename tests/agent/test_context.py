"""Context: the plan, the run id and the artifact ids may never be evicted."""

from __future__ import annotations

from upwell.agent.context import ContextPolicy


def test_the_load_bearing_fields_are_protected() -> None:
    policy = ContextPolicy()
    for field_name in ("plan", "run_id", "artifact_ids", "costs", "metric_definitions"):
        assert policy.may_evict(field_name) is False
    assert policy.may_evict("chat_history") is True


def test_protection_can_be_added() -> None:
    policy = ContextPolicy().protect("open_questions")
    assert policy.may_evict("open_questions") is False
    assert "open_questions" in policy.summary()["never_evict"]
