"""What may never be evicted from context. A summary that drops the artifact id
turns a result into a rumour."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

DEFAULT_PROTECTED = (
    "plan",
    "run_id",
    "artifact_ids",
    "costs",
    "metric_definitions",
    "constraints",
)


@dataclass(frozen=True, slots=True)
class ContextPolicy:
    max_tokens: int = 8_000
    never_evict: frozenset[str] = field(default_factory=lambda: frozenset(DEFAULT_PROTECTED))

    def may_evict(self, field_name: str) -> bool:
        return field_name not in self.never_evict

    def protect(self, *fields: str) -> ContextPolicy:
        return replace(self, never_evict=self.never_evict | frozenset(fields))

    def summary(self) -> dict[str, object]:
        return {
            "max_tokens": self.max_tokens,
            "never_evict": sorted(self.never_evict),
        }
