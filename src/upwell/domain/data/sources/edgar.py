"""SEC EDGAR submissions with acceptance-datetime filtering and a shared rate limit."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from upwell._optional import require
from upwell.agent.keys import KeyStore
from upwell.config import Config
from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.errors import ConfigError, ToolUnavailable
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.data.view import as_datetime

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

Fetch = Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]]


class RateLimiter:
    """Spacing limiter; default is at most ten requests per second."""

    def __init__(
        self,
        max_per_second: float = 10.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 1.0 / float(max_per_second) + 1e-6
        self.clock = clock
        self.sleep = sleep
        self._last: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self.clock()
            if self._last is not None:
                delay = self.interval - (now - self._last)
                if delay > 0:
                    self.sleep(delay)
                    now = self.clock()
            self._last = now


SHARED_RATE_LIMITER = RateLimiter(10.0)


def _normalize_cik(value: int | str) -> str:
    return f"{int(value):010d}"


class EdgarSource:
    """Fetch recent SEC submissions with a contact User-Agent."""

    requires_key = False

    def __init__(
        self,
        data_root: str | Path,
        store: ArtifactStore,
        *,
        user_agent: str = "",
        config: Config | None = None,
        fetch: Fetch | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.cache_root = self.data_root / "filings"
        self.store = store
        self.user_agent = (user_agent or "").strip()
        self.config = config
        self.fetch = fetch or self._http_get
        self.limiter = rate_limiter or SHARED_RATE_LIMITER

    @staticmethod
    def _http_get(
        url: str,
        params: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        httpx = require("httpx", extra="data")
        try:
            response = httpx.get(url, params=params, headers=headers, timeout=30.0)
        except Exception as exc:
            raise ConfigError(f"SEC request failed ({type(exc).__name__})") from None
        if response.status_code >= 400:
            raise ConfigError(f"{response.status_code} from provider")
        try:
            return cast("dict[str, Any]", response.json())
        except ValueError:
            raise ConfigError(
                "SEC returned invalid JSON; retry later or check SEC_USER_AGENT"
            ) from None

    def _call_fetch(
        self,
        url: str,
        params: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        try:
            return self.fetch(url, params, headers)
        except ConfigError:
            raise
        except Exception as exc:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
            if isinstance(status_code, int) and status_code >= 400:
                raise ConfigError(f"{status_code} from provider") from None
            raise ConfigError(f"SEC request failed ({type(exc).__name__})") from None

    def _ensure_user_agent(self) -> str:
        if not self.user_agent:
            stored = KeyStore().get("sec", "SEC_USER_AGENT")
            if stored:
                self.user_agent = str(stored).strip()
        if not self.user_agent and self.config is not None:
            try:
                self.user_agent = str(self.config.get("sources.sec_user_agent") or "").strip()
            except Exception:
                self.user_agent = ""
        if not self.user_agent:
            raise ToolUnavailable(
                "needs SEC_USER_AGENT; set it in Settings → Access or export SEC_USER_AGENT",
                tool="filings",
                requirement="sec-ua",
                env=("SEC_USER_AGENT",),
                state="missing_key",
                setup_hint="set SEC_USER_AGENT or sources.sec_user_agent",
            )
        return self.user_agent

    def _ticker_map(self, user_agent: str) -> dict[str, str]:
        cache_path = self.cache_root / "company_tickers.json"
        if cache_path.is_file():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
            if isinstance(payload, dict) and payload:
                return {
                    str(key).upper(): _normalize_cik(str(value)) for key, value in payload.items()
                }
        self.limiter.wait()
        payload = self._call_fetch(
            COMPANY_TICKERS_URL,
            {},
            {"User-Agent": user_agent, "Accept": "application/json"},
        )
        mapping: dict[str, str] = {}
        for item in payload.values():
            if not isinstance(item, dict):
                continue
            ticker = str(item.get("ticker") or "").strip().upper()
            cik = item.get("cik_str")
            if ticker and cik is not None:
                mapping[ticker] = _normalize_cik(cik)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(mapping, sort_keys=True), encoding="utf-8")
        return mapping

    def _resolve_cik(self, identifier: str, user_agent: str) -> str:
        raw = identifier.strip()
        if raw.upper().startswith("CIK"):
            raw = raw[3:]
        if raw.isdigit():
            return _normalize_cik(raw)
        mapping = self._ticker_map(user_agent)
        cik = mapping.get(raw.upper())
        if cik is None:
            raise ConfigError(f"unknown ticker or CIK: {identifier!r}")
        return cik

    def _load_filings(self, cik: str, user_agent: str) -> list[dict[str, Any]]:
        cache_path = self.cache_root / f"CIK{cik}.parquet"
        if cache_path.is_file():
            try:
                require("pyarrow", extra="data")
                parquet = require("pyarrow.parquet", extra="data")
                table = parquet.read_table(cache_path, use_threads=False)
                return [dict(row) for row in table.to_pylist()]
            except Exception:
                pass
        self.limiter.wait()
        payload = self._call_fetch(
            SUBMISSIONS_URL.format(cik=cik),
            {},
            {"User-Agent": user_agent, "Accept": "application/json"},
        )
        recent = (payload.get("filings") or {}).get("recent") or {}
        forms = list(recent.get("form") or [])
        filing_dates = list(recent.get("filingDate") or [])
        acceptances = list(recent.get("acceptanceDateTime") or [])
        accessions = list(recent.get("accessionNumber") or [])
        documents = list(recent.get("primaryDocument") or [])
        count = min(len(forms), len(filing_dates), len(acceptances), len(accessions))
        rows: list[dict[str, Any]] = []
        for index in range(count):
            accession = str(accessions[index])
            document = str(documents[index]) if index < len(documents) else ""
            rows.append(
                {
                    "cik": cik,
                    "form": str(forms[index]),
                    "filing_date": str(filing_dates[index]),
                    "acceptance_datetime": str(acceptances[index]),
                    "accession_number": accession,
                    "primary_document": document,
                    "primary_document_url": ARCHIVES_URL.format(
                        cik=int(cik),
                        accession=accession.replace("-", ""),
                        document=document,
                    ),
                }
            )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pyarrow = require("pyarrow", extra="data")
        parquet = require("pyarrow.parquet", extra="data")
        fields = [
            "cik",
            "form",
            "filing_date",
            "acceptance_datetime",
            "accession_number",
            "primary_document",
            "primary_document_url",
        ]
        if rows:
            table = pyarrow.Table.from_pylist(rows)
        else:
            table = pyarrow.table(
                {field: pyarrow.array([], type=pyarrow.string()) for field in fields}
            )
        parquet.write_table(table, cache_path)
        return rows

    def filings(
        self,
        identifier: str,
        *,
        forms: Sequence[str] | str | None = None,
        since: str | None = None,
        as_of: str,
    ) -> Artifact:
        if not as_of or not str(as_of).strip():
            raise ConfigError("filings is missing as_of; pass an ISO-8601 timestamp as as_of")
        user_agent = self._ensure_user_agent()
        cik = self._resolve_cik(identifier, user_agent)
        rows = self._load_filings(cik, user_agent)
        as_of_dt = as_datetime(as_of)
        since_date = as_datetime(since).date() if since else None
        if isinstance(forms, str):
            wanted = {forms.strip().upper()} if forms.strip() else set()
        elif forms:
            wanted = {str(form).strip().upper() for form in forms if str(form).strip()}
        else:
            wanted = set()
        matched: list[dict[str, Any]] = []
        for row in rows:
            form = str(row.get("form") or "").upper()
            if wanted and form not in wanted:
                continue
            filing_date = str(row.get("filing_date") or "")
            if since_date is not None:
                try:
                    if as_datetime(filing_date).date() < since_date:
                        continue
                except ValueError:
                    continue
            accepted_raw = str(row.get("acceptance_datetime") or "")
            if not accepted_raw:
                continue
            try:
                accepted = as_datetime(accepted_raw)
            except ValueError:
                continue
            if accepted > as_of_dt:
                continue
            matched.append(
                {
                    "cik": cik,
                    "form": str(row.get("form") or ""),
                    "filing_date": filing_date,
                    "acceptance_datetime": accepted_raw,
                    "accession_number": str(row.get("accession_number") or ""),
                    "primary_document_url": str(row.get("primary_document_url") or ""),
                }
            )
        matched.sort(key=lambda row: (row["acceptance_datetime"], row["accession_number"]))
        provenance = Provenance(
            tool="filings",
            args={
                "source": "sec",
                "feed": "edgar",
                "as_of": as_of,
                "cik": cik,
                "forms": sorted(wanted) if wanted else None,
                "since": since,
            },
            data_hash=hash_value(matched),
        )
        columns = [
            "cik",
            "form",
            "filing_date",
            "acceptance_datetime",
            "accession_number",
            "primary_document_url",
        ]
        if not matched:
            return write_table_artifact(
                self.store,
                [],
                name=f"filings_{cik}",
                as_of=as_of,
                provenance=provenance,
                columns=columns,
            )
        return write_table_artifact(
            self.store,
            matched,
            name=f"filings_{cik}",
            as_of=as_of,
            provenance=provenance,
        )
