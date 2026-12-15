"""Timestamped text sources: news RSS, clean web text, public social posts.

Every fetch is injectable so tests stay offline. Every item that survives
parsing carries a UTC ``published_at`` — undated text is dropped, not guessed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote
from xml.etree import ElementTree

from upwell._optional import require
from upwell.domain.core.clock import SystemClock, to_iso

Fetcher = Callable[..., Any]
USER_AGENT = "Upwell/0.1 (research harness; +https://github.com/upwell/upwell)"


def _http_get(url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
    httpx = require("httpx", extra="data")
    headers = {"User-Agent": USER_AGENT}
    response = httpx.get(url, params=params, headers=headers, timeout=20.0, **kwargs)
    response.raise_for_status()
    return response


def _rfc822_to_iso(value: str | None) -> str | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return to_iso(parsed.astimezone(UTC))


def _within(published_at: str, since: str | None, until: str | None) -> bool:
    if since and published_at < since:
        return False
    return not (until and published_at > until)


def parse_news_rss(xml_text: str) -> list[dict[str, Any]]:
    root = ElementTree.fromstring(xml_text)
    items: list[dict[str, Any]] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        published = _rfc822_to_iso(item.findtext("pubDate"))
        if not title or not published:
            continue
        source = (item.findtext("source") or "google-news").strip()
        items.append(
            {
                "source": source,
                "title": title,
                "url": link,
                "summary": (item.findtext("description") or "").strip()[:500],
                "published_at": published,
            }
        )
    return items


def news(
    query: str,
    *,
    since: str | None = None,
    until: str | None = None,
    limit: int = 20,
    fetch: Fetcher | None = None,
) -> list[dict[str, Any]]:
    getter = fetch or _http_get
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    response = getter(url)
    items = parse_news_rss(response.text)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        key = item["url"] or item["title"]
        if key in seen or not _within(item["published_at"], since, until):
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= limit:
            break
    return out


class _TextExtractor(HTMLParser):
    def __init__(self, main_only: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.main_only = main_only
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "template"}:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif self.main_only and tag in {"nav", "header", "footer", "aside"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "template"}:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif self.main_only and tag in {"nav", "header", "footer", "aside"}:
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip == 0:
            self.parts.append(data)


def web_fetch(
    url: str,
    *,
    extract: str = "main",
    fetch: Fetcher | None = None,
) -> dict[str, Any]:
    getter = fetch or _http_get
    response = getter(url)
    parser = _TextExtractor(main_only=extract == "main")
    parser.feed(response.text)
    text = " ".join(" ".join(parser.parts).split())
    return {
        "url": url,
        "title": " ".join(" ".join(parser.title_parts).split()),
        "extract": extract,
        "text": text[:20_000],
        "fetched_at": SystemClock().iso(),
    }


def _epoch_iso(value: Any) -> str:
    return to_iso(datetime.fromtimestamp(float(value), UTC))


def social(
    query: str,
    *,
    sites: Sequence[str] | None = None,
    since: str | None = None,
    limit: int = 20,
    fetch: Fetcher | None = None,
) -> dict[str, Any]:
    getter = fetch or _http_get
    wanted = list(sites or ["reddit"])
    items: list[dict[str, Any]] = []
    errors: list[str] = []

    if "reddit" in wanted:
        try:
            response = getter(
                "https://www.reddit.com/search.json",
                {"q": query, "sort": "new", "limit": min(limit, 100)},
            )
            for child in response.json().get("data", {}).get("children", []):
                post = child.get("data", {})
                published = _epoch_iso(post.get("created_utc", 0))
                if not _within(published, since, None):
                    continue
                items.append(
                    {
                        "site": "reddit",
                        "id": post.get("id", ""),
                        "title": post.get("title", ""),
                        "text": (post.get("selftext") or "")[:500],
                        "url": "https://www.reddit.com" + post.get("permalink", ""),
                        "published_at": published,
                    }
                )
        except Exception as exc:
            errors.append(f"reddit: {exc}")

    if "bluesky" in wanted:
        try:
            response = getter(
                "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts",
                {"q": query, "limit": min(limit, 100)},
            )
            for post in response.json().get("posts", []):
                record = post.get("record", {})
                created = record.get("createdAt")
                if not created:
                    continue
                published = to_iso(
                    datetime.fromisoformat(created.replace("Z", "+00:00")).astimezone(UTC)
                )
                if not _within(published, since, None):
                    continue
                items.append(
                    {
                        "site": "bluesky",
                        "id": post.get("uri", ""),
                        "title": "",
                        "text": str(record.get("text", ""))[:500],
                        "url": post.get("uri", ""),
                        "published_at": published,
                    }
                )
        except Exception as exc:
            errors.append(f"bluesky: {exc}")

    items.sort(key=lambda row: row["published_at"], reverse=True)
    return {"items": items[:limit], "errors": errors}
