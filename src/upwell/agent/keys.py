"""Resolve model credentials: env var first, OS keyring second, never the toml file."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping

from upwell._optional import require
from upwell.domain.core.errors import ConfigError, OptionalDependencyError

SERVICE = "upwell"


class KeyStore:
    def __init__(
        self,
        *,
        service: str = SERVICE,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.service = service
        self.environ = environ if environ is not None else os.environ

    def get(self, provider: str, env_var: str | None) -> str | None:
        if env_var:
            value = self.environ.get(env_var)
            if value:
                return value
        try:
            keyring = require("keyring", extra="agent")
        except (ConfigError, OptionalDependencyError):
            return None
        try:
            return keyring.get_password(self.service, provider)
        except Exception:
            return None

    def source(self, provider: str, env_var: str | None) -> str | None:
        if env_var and self.environ.get(env_var):
            return f"env:{env_var}"
        try:
            keyring = require("keyring", extra="agent")
            if keyring.get_password(self.service, provider):
                return "keyring"
        except Exception:
            return None
        return None

    def set(self, provider: str, secret: str) -> None:
        try:
            keyring = require(
                "keyring",
                extra="agent",
                hint="Install the [agent] extra to store keys in the OS keyring.",
            )
        except ConfigError as exc:
            raise ConfigError(str(exc)) from exc
        keyring.set_password(self.service, provider, secret)

    def delete(self, provider: str) -> None:
        try:
            keyring = require("keyring", extra="agent")
        except (ConfigError, OptionalDependencyError):
            return
        with contextlib.suppress(Exception):
            keyring.delete_password(self.service, provider)
