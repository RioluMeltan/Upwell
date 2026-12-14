"""Text sources: date parsing, dedupe, clean text and per-site timestamps."""

from __future__ import annotations

from types import SimpleNamespace

from upwell.domain.data.sources.text import news, parse_news_rss, social, web_fetch

RSS = """<?xml version="1.0"?><rss><channel>
<item><title>SPY rallies on earnings</title><link>https://news.example/a</link>
<pubDate>Mon, 15 Jan 2024 22:30:00 GMT</pubDate><source>Reuters</source></item>
<item><title>No date item</title><link>https://news.example/b</link></item>
<item><title>SPY rallies on earnings</title><link>https://news.example/a</link>
<pubDate>Tue, 16 Jan 2024 10:00:00 GMT</pubDate><source>Other</source></item>
</channel></rss>"""


def test_parse_rss_normalises_dates_and_drops_undated_items() -> None:
    items = parse_news_rss(RSS)
    assert len(items) == 2
    assert items[0]["published_at"] == "2024-01-15T22:30:00.000000Z"
    assert items[0]["source"] == "Reuters"


def test_news_dedupes_and_filters_the_window() -> None:
    def fake(url, params=None):
        return SimpleNamespace(text=RSS)

    items = news("SPY", since="2024-01-16T00:00:00.000000Z", fetch=fake)
    assert len(items) == 1
    assert items[0]["published_at"] == "2024-01-16T10:00:00.000000Z"


def test_web_fetch_strips_scripts_and_chrome() -> None:
    html = (
        "<html><head><title>SPY note</title><script>evil()</script></head>"
        "<body><nav>menu</nav><main><p>Real text here.</p></main></body></html>"
    )

    def fake(url):
        return SimpleNamespace(text=html)

    result = web_fetch("https://example.com/x", fetch=fake)
    assert result["title"] == "SPY note"
    assert "Real text here." in result["text"]
    assert "evil" not in result["text"]
    assert "menu" not in result["text"]


def test_social_parses_reddit_and_bluesky_with_timestamps() -> None:
    def fake(url, params=None):
        if "reddit" in url:
            return SimpleNamespace(
                json=lambda: {
                    "data": {
                        "children": [
                            {
                                "data": {
                                    "id": "p1",
                                    "title": "BTC is strong",
                                    "selftext": "buy",
                                    "permalink": "/r/x/1",
                                    "created_utc": 1705363200,
                                }
                            }
                        ]
                    }
                }
            )
        return SimpleNamespace(
            json=lambda: {
                "posts": [
                    {
                        "uri": "at://x",
                        "record": {"text": "SPY looks weak", "createdAt": "2024-01-16T10:00:00Z"},
                    }
                ]
            }
        )

    result = social("SPY", sites=["reddit", "bluesky"], fetch=fake)
    assert result["errors"] == []
    sites = {item["site"] for item in result["items"]}
    assert sites == {"reddit", "bluesky"}
    assert all(item["published_at"].endswith("Z") for item in result["items"])
