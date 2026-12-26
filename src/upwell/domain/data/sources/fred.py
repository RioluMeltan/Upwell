"""FRED / ALFRED macro series with realtime-vintage semantics and an offline cache."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from upwell._optional import require
from upwell.agent.keys import KeyStore
from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.errors import ConfigError, LookAheadError, ToolUnavailable
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.data.view import as_datetime

DEFAULT_BASE_URL = "https://api.stlouisfed.org"
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")

Fetch = Callable[[str, dict[str, Any]], dict[str, Any]]


def _safe(value: str) -> str:
    return _SAFE.sub("_", value)


class FredSource:
    """Fetch observations and series metadata from FRED/ALFRED."""

    requires_key = True

    def __init__(
        self,
        data_root: str | Path,
        store: ArtifactStore,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        fetch: Fetch | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.cache_root = self.data_root / "macro"
        self.store = store
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.fetch = fetch or self._http_get

    @staticmethod
    def _http_get(url: str, params: dict[str, Any]) -> dict[str, Any]:
        httpx = require("httpx", extra="data")
        try:
            response = httpx.get(url, params=params, timeout=30.0)
        except Exception as exc:
            raise ConfigError(f"FRED request failed ({type(exc).__name__})") from None
        if response.status_code >= 400:
            raise ConfigError(f"{response.status_code} from provider")
        try:
            return cast("dict[str, Any]", response.json())
        except ValueError:
            raise ConfigError(
                "FRED returned invalid JSON; check your FRED_API_KEY and retry the request"
            ) from None

    def _call_fetch(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            return self.fetch(url, params)
        except ConfigError:
            raise
        except Exception as exc:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
            if isinstance(status_code, int) and status_code >= 400:
                raise ConfigError(f"{status_code} from provider") from None
            raise ConfigError(f"FRED request failed ({type(exc).__name__})") from None

    def _require_key(self) -> str:
        key = self.api_key or (KeyStore().get("fred", "FRED_API_KEY") or "")
        if not key.strip():
            raise ToolUnavailable(
                "needs FRED_API_KEY; set it in Settings → Access or export FRED_API_KEY",
                tool="macro",
                requirement="fred",
                env=("FRED_API_KEY",),
                state="missing_key",
                setup_hint="upwell credentials set fred",
            )
        return key.strip()

    def _cache_paths(self, provider: str, series_id: str, vintage: str) -> tuple[Path, Path]:
        stem = f"{_safe(series_id)}_{vintage}"
        folder = self.cache_root / _safe(provider)
        return folder / f"{stem}.parquet", folder / f"{stem}.meta.json"

    def _read_cache(
        self, path: Path, meta_path: Path
    ) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        if not path.is_file() or not meta_path.is_file():
            return None
        try:
            require("pyarrow", extra="data")
            parquet = require("pyarrow.parquet", extra="data")
            table = parquet.read_table(path, use_threads=False)
            rows = [dict(row) for row in table.to_pylist()]
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                return None
            return rows, metadata
        except Exception:
            return None

    def _write_cache(
        self,
        path: Path,
        meta_path: Path,
        rows: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> None:
        pyarrow = require("pyarrow", extra="data")
        parquet = require("pyarrow.parquet", extra="data")
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pyarrow.Table.from_pylist(rows)
        parquet.write_table(table, path)
        meta_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")

    def macro(
        self,
        series_ids: Sequence[str],
        *,
        provider: str = "fred",
        vintage: str | None = None,
        as_of: str,
    ) -> Artifact:
        if provider.lower() != "fred":
            raise ConfigError(f"unknown macro provider {provider!r}; use fred")
        if not as_of or not str(as_of).strip():
            raise ConfigError("macro is missing as_of; pass an ISO-8601 timestamp as as_of")
        as_of_moment = as_datetime(as_of)
        vintage_moment = as_datetime(vintage) if vintage else as_of_moment
        vintage_date = vintage_moment.date().isoformat()
        if vintage_moment > as_of_moment:
            raise LookAheadError(f"vintage {vintage} is later than as_of {as_of}")
        ids = [str(item).strip() for item in series_ids if str(item).strip()]
        if not ids:
            raise ConfigError(
                "macro received no series ids; pass at least one FRED series id such as DGS10"
            )
        api_key = self._require_key()

        rows: list[dict[str, Any]] = []
        metadata: dict[str, Any] = {}
        for series_id in ids:
            path, meta_path = self._cache_paths(provider, series_id, vintage_date)
            cached = self._read_cache(path, meta_path)
            if cached is None:
                meta_payload = self._call_fetch(
                    f"{self.base_url}/fred/series",
                    {"series_id": series_id, "api_key": api_key, "file_type": "json"},
                )
                series_list = meta_payload.get("seriess") or []
                series_meta = (
                    series_list[0] if series_list and isinstance(series_list[0], dict) else {}
                )
                meta = {
                    "id": series_meta.get("id", series_id),
                    "title": series_meta.get("title"),
                    "units": series_meta.get("units"),
                    "frequency": series_meta.get("frequency"),
                }
                payload = self._call_fetch(
                    f"{self.base_url}/fred/series/observations",
                    {
                        "series_id": series_id,
                        "api_key": api_key,
                        "file_type": "json",
                        "realtime_start": vintage_date,
                        "realtime_end": vintage_date,
                    },
                )
                series_rows: list[dict[str, Any]] = []
                for obs in payload.get("observations") or []:
                    raw_value = obs.get("value")
                    try:
                        value: float | None = (
                            None if raw_value in {None, ".", ""} else float(raw_value)
                        )
                    except (TypeError, ValueError):
                        value = None
                    series_rows.append(
                        {
                            "ts": str(obs.get("date") or ""),
                            "series_id": series_id,
                            "value": value,
                            "realtime_start": str(obs.get("realtime_start") or vintage_date),
                            "realtime_end": str(obs.get("realtime_end") or vintage_date),
                        }
                    )
                series_rows.sort(key=lambda row: (row["series_id"], row["ts"]))
                self._write_cache(path, meta_path, series_rows, meta)
                rows.extend(series_rows)
                metadata[series_id] = meta
            else:
                cached_rows, meta = cached
                rows.extend(cached_rows)
                metadata[series_id] = meta

        rows.sort(key=lambda row: (row["series_id"], row["ts"]))
        provenance = Provenance(
            tool="macro",
            args={
                "source": "fred",
                "feed": provider.lower(),
                "as_of": as_of,
                "vintage": vintage_date,
                "series_ids": ids,
                "metadata": metadata,
            },
            data_hash=hash_value(rows),
        )
        return write_table_artifact(
            self.store,
            rows,
            name=f"macro_{provider.lower()}",
            as_of=as_of,
            provenance=provenance,
        )
