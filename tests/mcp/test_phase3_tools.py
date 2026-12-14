"""Phase 3 tools: knowledge, news, sentiment, and the publication-lag backtest."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

from upwell.domain.core.clock import FixedClock
from upwell.mcp.toolbox import Toolbox

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
AS_OF = "2024-12-31T21:00:00Z"


def make_box(tmp_path):
    box = Toolbox(tmp_path, clock=FIXED)
    box.open_run("phase3")
    return box


def test_knowledge_returns_citations_and_an_artifact(tmp_path) -> None:
    rag = tmp_path / "rag" / "corpus"
    rag.mkdir(parents=True)
    (rag / "chunks.jsonl").write_text(
        json.dumps(
            {
                "id": "c1",
                "source": "statsmodels",
                "licence": "BSD-3-Clause",
                "section": "OLS",
                "url": "https://statsmodels.org/ols",
                "text": (
                    "OLS results use robust standard errors HC3 when errors are heteroskedastic."
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    box = make_box(tmp_path)
    result = box.knowledge("robust standard errors", k=3)
    assert result["results"][0]["citation"] == "[statsmodels §OLS]"
    assert box.artifact(result["artifact"]["id"], as_="json")["query"] == "robust standard errors"


def test_news_web_and_sentiment_reach_the_news_signal(tmp_path) -> None:
    bars = make_box(tmp_path)
    bars.open_run("phase3")
    handle = bars.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    box = bars

    def fake(url, params=None):
        assert "news.google.com" in url
        return SimpleNamespace(
            text=(
                "<rss><channel>"
                "<item><title>SPY strong growth beats</title><link>https://x/1</link>"
                "<pubDate>Mon, 15 Jan 2024 23:00:00 GMT</pubDate></item>"
                "</channel></rss>"
            )
        )

    box.text_fetch = fake
    news_handle = box.news("SPY")
    assert news_handle["rows"] == 1
    scored = box.sentiment(news_handle["id"], as_of="2024-01-16T00:00:00Z")
    assert scored["rows"] == 1
    assert box.artifact(scored["artifact"]["id"], as_="table")[0]["label"] == "positive"

    def fake_page(url):
        return SimpleNamespace(text="<html><title>T</title><body><p>Clean text.</p></body></html>")

    box.text_fetch = fake_page
    page = box.web_fetch("https://example.com")
    assert page["text"] == "Clean text."

    assert handle["id"]


def test_publication_lag_comparison_on_the_demo_bars(tmp_path) -> None:
    box = make_box(tmp_path)
    bars_handle = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    rows = box.artifact(bars_handle["id"], as_="table")
    items = []
    for index in range(6, len(rows)):
        prior = float(rows[index - 1]["close"]) / float(rows[index - 6]["close"]) - 1.0
        items.append(
            {
                "id": str(index),
                "title": "Strong growth beats" if prior > 0 else "Weak loss plunge",
                "published_at": f"{rows[index]['ts']}T23:00:00.000000Z",
            }
        )
    scored = box.sentiment(items, as_of=AS_OF)
    scores_id = scored["artifact"]["id"]

    without = box.backtest(
        bars_handle["id"], strategy="news_signal", params={"scores": scores_id, "lag_sessions": 0}
    )["result"]
    with_lag = box.backtest(
        bars_handle["id"], strategy="news_signal", params={"scores": scores_id, "lag_sessions": 1}
    )["result"]
    assert without["spec"]["engine"] == "news"
    assert with_lag["spec"]["engine"] == "news"
    assert without["metrics"]["total_return"] != with_lag["metrics"]["total_return"]


def test_social_returns_errors_and_items(tmp_path) -> None:
    box = make_box(tmp_path)

    def fake(url, params=None):
        return SimpleNamespace(
            json=lambda: {
                "data": {
                    "children": [
                        {
                            "data": {
                                "id": "p1",
                                "title": "SPY up",
                                "selftext": "",
                                "permalink": "/r/1",
                                "created_utc": 1705363200,
                            }
                        }
                    ]
                }
            }
        )

    box.text_fetch = fake
    result = box.social("SPY", sites=["reddit"])
    assert result["count"] == 1
    assert result["errors"] == []
    assert box.artifact(result["artifact"]["id"], as_="table")[0]["site"] == "reddit"
