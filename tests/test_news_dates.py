"""News ingestion tests using a temporary SQLite store and no provider credentials."""

import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from src.data.data_fetcher import FMPFetcher
from src.data.data_store import DataStore


class NewsDateTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        connect = sqlite3.connect

        # A SQLite transaction context commits but leaves the file open on Windows.
        def tracked_connect(*args, **kwargs):
            conn = connect(*args, **kwargs)
            self.addCleanup(conn.close)
            return conn

        self.enterContext(patch("src.data.data_store.sqlite3.connect", side_effect=tracked_connect))
        self.store = DataStore(directory)

    def test_direct_save_skips_undated_articles(self):
        articles = [
            {"title": "missing"},
            {"title": "malformed", "publishedDate": "not a date"},
            {"title": "relative", "date": "today"},
            {"title": "time only", "date": "15:30:00"},
            {"title": "valid", "publishedDate": "2020-06-12 15:30:00", "date": "2020-06-10"},
        ]
        self.assertEqual(self.store.save_news_articles("AAPL", articles), 1)
        saved = self.store.get_news_articles("AAPL", "2000-01-01", "2099-12-31")
        self.assertEqual(saved["title"].tolist(), ["valid"])
        self.assertEqual(saved["published_datetime"].tolist(), ["2020-06-12 15:30:00"])

    def make_fetcher(self):
        with (
            patch("src.data.data_store.get_data_store", return_value=self.store),
            patch.object(FMPFetcher, "_get_api_key", return_value="test"),
            patch.object(FMPFetcher, "_init_sentiment_settings"),
        ):
            return FMPFetcher()

    @patch("src.data.data_fetcher.requests.get")
    def test_historical_fetch_keeps_source_dates_before_sentiment(self, get):
        fetcher = self.make_fetcher()

        get.return_value.json.return_value = {"news": [
            {"title": "dated", "published_datetime": "2020-06-12 15:30:00"},
            {"title": "fallback", "publishedDate": "invalid", "date": "2020-06-11"},
            {"title": "undated"},
        ]}

        def annotate(articles, _model):
            for article in articles:
                article["sentiment"] = "neutral"

        with patch.object(fetcher, "_annotate_sentiment", side_effect=annotate) as sentiment:
            news = fetcher.get_news("AAPL", "2020-06-11", "2020-06-12", analyze_sentiment=True)

        self.assertEqual(news["published_datetime"].tolist(), [
            "2020-06-12 15:30:00", "2020-06-11 00:00:00",
        ])
        sentiment.assert_called_once()
        self.assertEqual([item["title"] for item in sentiment.call_args.args[0]], ["dated", "fallback"])
        with sqlite3.connect(self.store.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0], 2)
            self.assertEqual(conn.execute("SELECT record_count FROM news_fetch_log").fetchone()[0], 2)

    @patch("src.data.data_fetcher.requests.get")
    def test_only_invalid_dates_allow_a_retry_but_empty_response_is_cached(self, get):
        fetcher = self.make_fetcher()
        get.return_value.json.side_effect = [[{"title": "undated"}], []]
        with patch.object(fetcher, "_annotate_sentiment") as sentiment:
            for _ in range(3):
                news = fetcher.get_news("AAPL", "2020-06-11", "2020-06-12", analyze_sentiment=True)
                self.assertTrue(news.empty)
        sentiment.assert_not_called()
        self.assertEqual(get.call_count, 2)
