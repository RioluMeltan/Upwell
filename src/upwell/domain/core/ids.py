"""Short, prefixed, injectable ids."""

from __future__ import annotations

import re
import secrets
from datetime import UTC, datetime

from .clock import Clock, SystemClock

_HEX = re.compile(r"^[0-9a-f]{4,}$")


def _entropy(entropy: str | None) -> str:
    if entropy is None:
        return secrets.token_hex(3)
    value = entropy.lower()
    if not _HEX.fullmatch(value):
        raise ValueError(
            "entropy suffix is too short; provide at least four hexadecimal characters"
        )
    return value


def _stamp(now: datetime | None, clock: Clock | None) -> str:
    moment = now
    if moment is None:
        moment = (clock or SystemClock()).now()
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime has no timezone; attach a UTC or offset-aware timezone")
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S")


def new_run_id(*, entropy: str | None = None) -> str:
    return f"run_{_entropy(entropy)}"


def new_artifact_id(*, now: datetime | None = None, entropy: str | None = None) -> str:
    return f"art_{_stamp(now, None)}_{_entropy(entropy)}"


def new_record_id(*, now: datetime | None = None, entropy: str | None = None) -> str:
    return f"rec_{_stamp(now, None)}_{_entropy(entropy)}"


def new_model_id(*, entropy: str | None = None) -> str:
    return f"mdl_{_entropy(entropy)}"
