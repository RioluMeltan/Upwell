"""Every error Upwell raises on purpose, with one base class to catch."""

from __future__ import annotations


class UpwellError(Exception):
    """Base class for deliberate Upwell failures."""


class ConfigError(UpwellError):
    """A configuration value is missing, unknown or invalid."""


class SchemaError(UpwellError):
    """A payload does not match the schema it claims."""


class ArtifactNotFound(UpwellError):
    """No artifact with that id exists in the store."""

    def __init__(self, artifact_id: str) -> None:
        super().__init__(f"artifact not found: {artifact_id}")
        self.artifact_id = artifact_id


class RunNotFound(UpwellError):
    """No run with that id exists in the ledger."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"run not found: {run_id}")
        self.run_id = run_id


class LookAheadError(UpwellError):
    """A read tried to name a time after its ``as_of`` cursor."""


class ContractError(UpwellError):
    """A model or engine input does not match its declared contract."""


class ReproMismatch(UpwellError):
    """A replay produced different hashes for the same manifest."""


class InstrumentNotFound(UpwellError):
    """A ticker did not resolve to an instrument at the requested date."""


class AmbiguousInstrument(UpwellError):
    """A ticker resolved to more than one instrument."""


class OptionalDependencyError(UpwellError):
    """An optional extra is required for this call and is not installed."""

    def __init__(self, module: str, *, extra: str, hint: str | None = None) -> None:
        self.module = module
        self.extra = extra
        message = (
            f"{module!r} is required for this call but is not installed. "
            f'Install it with `uv add "upwell[{extra}]"` or `pip install "upwell[{extra}]"`.'
        )
        if hint:
            message = f"{message} {hint}"
        super().__init__(message)
