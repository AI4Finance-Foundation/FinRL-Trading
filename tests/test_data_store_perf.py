"""Regression, schema indexing, chunking, and exact-parity tests for DataStore."""

import json
import math
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.data.data_store import DataStore


def _make_price_df(tickers, dates, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for t in tickers:
        for d in dates:
            p = float(rng.uniform(20.0, 200.0))
            rows.append(
                {
                    "tic": t,
                    "datadate": d,
                    "prcod": p,
                    "prchd": p * 1.02,
                    "prcld": p * 0.98,
                    "prccd": p * 1.01,
                    "adj_close": p * 1.01,
                    "cshtrd": float(rng.integers(1000, 100000)),
                }
            )
    return pd.DataFrame(rows)


def test_init_database_creates_indexes_wal_and_idempotent_migration(tmp_path):
    db_dir = tmp_path / "store"
    db_dir.mkdir()
    db_path = db_dir / "finrl_trading.db"

    # Simulate a legacy database missing newer columns on fundamental_data
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE fundamental_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                datadate TEXT NOT NULL,
                gsector TEXT,
                adj_close_q REAL,
                EPS REAL,
                BPS REAL,
                DPS REAL,
                cur_ratio REAL,
                quick_ratio REAL,
                cash_ratio REAL,
                acc_rec_turnover REAL,
                debt_ratio REAL,
                debt_to_equity REAL,
                pe REAL,
                ps REAL,
                pb REAL,
                roe REAL,
                net_income_ratio REAL,
                y_return REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(ticker, datadate)
            )
            """
        )
        conn.commit()

    store = DataStore(str(db_dir))
    # Re-init on already migrated DB must succeed cleanly
    store2 = DataStore(str(db_dir))
    assert store2.db_path == db_path

    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        cols = {r[1] for r in conn.execute("PRAGMA table_info(fundamental_data)").fetchall()}
        assert "filing_date" in cols
        assert "accepted_date" in cols
        assert "solvency_ratio" in cols

        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_news_articles_ticker_pubdate" in indexes
        assert "idx_news_fetch_log_ticker_range" in indexes


def test_save_and_get_price_data_hygiene_dedup_and_large_ticker_chunking(tmp_path):
    store = DataStore(str(tmp_path))

    # Mixed date types, duplicate (ticker, date) keeping last, inf/nan/nullable Float64
    df = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL", "MSFT", "MSFT", None],
            "datadate": ["2024-01-02", pd.Timestamp("2024-01-02"), "2024-01-02", pd.NA, "2024-01-02"],
            "prcod": pd.Series([100.0, 105.0, np.inf, 200.0, 50.0], dtype="Float64"),
            "prchd": [102.0, 108.0, 205.0, 205.0, 51.0],
            "prcld": [99.0, 104.0, 199.0, 199.0, 49.0],
            "prccd": [101.0, 107.0, -np.inf, 203.0, 50.5],
            "adj_close": np.array([101.0, 107.0, 203.0, 203.0, 50.5], dtype=np.float32),
            "cshtrd": pd.Series([1000, 2000, 3000, 4000, 5000], dtype="Int64"),
        }
    )
    snap = df.copy()
    saved = store.save_price_data(df)
    pd.testing.assert_frame_equal(df, snap)  # input immutability
    # Only 2 valid unique (ticker, date) rows: (AAPL, 2024-01-02) last + (MSFT, 2024-01-02)
    assert saved == 2

    out = store.get_price_data(["AAPL", "AAPL", "MSFT"], "2024-01-01", "2024-01-10")
    assert out["tic"].tolist() == ["AAPL", "MSFT"]
    assert math.isclose(float(out.loc[out["tic"] == "AAPL", "prcod"].iloc[0]), 105.0, rel_tol=1e-6)
    # inf was sanitized to SQL NULL (None/NaN on read), NOT +inf
    msft_open = out.loc[out["tic"] == "MSFT", "prcod"].iloc[0]
    assert pd.isna(msft_open)
    msft_close = out.loc[out["tic"] == "MSFT", "prccd"].iloc[0]
    assert pd.isna(msft_close)

    # Rejects complex / bool numeric columns cleanly
    with pytest.raises(ValueError):
        store.save_price_data(
            pd.DataFrame({"tic": ["AAPL"], "datadate": ["2024-01-02"], "prcod": [1 + 2j]})
        )
    with pytest.raises(ValueError):
        store.save_price_data(
            pd.DataFrame({"tic": ["AAPL"], "datadate": ["2024-01-02"], "prcod": [True]})
        )

    # Chunked IN (...) query over 1,200 tickers (> SQLITE_MAX_VARIABLE_NUMBER=999)
    many_tickers = [f"T{i:04d}" for i in range(1200)]
    many_df = _make_price_df(many_tickers, ["2024-01-02", "2024-01-03"], seed=7)
    assert store.save_price_data(many_df) == 2400

    loaded = store.get_price_data(many_tickers, "2024-01-02", "2024-01-03")
    assert len(loaded) == 2400
    assert loaded["tic"].is_monotonic_increasing
    assert store.get_price_data([], "2024-01-02", "2024-01-03").empty
    assert store.get_price_data(many_tickers, "2024-01-10", "2024-01-01").empty
    assert store.get_price_data(pd.DataFrame({"other": ["AAPL"]}), "2024-01-01", "2024-01-10").empty


def test_fundamental_data_null_sanitization_no_literal_nan_and_chunked_query(tmp_path):
    store = DataStore(str(tmp_path))

    df = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL", "MSFT", "BADDATE"],
            "datadate": ["2024-03-31", "2024-03-31", "2024-03-31", "not-a-date"],
            "gsector": [np.nan, "Information Technology", pd.NA, "Energy"],
            "adj_close_q": [150.0, 160.0, np.inf, 50.0],
            "filing_date": [None, np.nan, pd.NA, "2024-05-01"],
            "accepted_date": [pd.NA, "2024-05-02", None, "2024-05-02"],
            "pe": pd.Series([25.0, 28.5, -np.inf, 10.0], dtype="Float64"),
            "EPS": np.array([5.0, 6.0, 12.0, 1.0], dtype=np.float32),
        }
    )
    count = store.save_fundamental_data(df)
    assert count == 2

    with sqlite3.connect(store.db_path) as conn:
        rows = conn.execute(
            "SELECT ticker, datadate, gsector, filing_date, accepted_date, adj_close_q, pe FROM fundamental_data ORDER BY ticker"
        ).fetchall()
    assert len(rows) == 2
    # AAPL deduped keeping last row
    assert rows[0][0] == "AAPL"
    assert rows[0][2] == "Information Technology"
    assert rows[0][3] is None  # NOT "nan"
    assert rows[0][4] == "2024-05-02"
    assert math.isclose(rows[0][6], 28.5, rel_tol=1e-6)
    # MSFT had pd.NA/None/inf -> all must be SQL NULL (None), NEVER "nan" / "<NA>"
    assert rows[1][0] == "MSFT"
    assert rows[1][2] is None
    assert rows[1][3] is None
    assert rows[1][4] is None
    assert rows[1][5] is None
    assert rows[1][6] is None

    # Chunked get_fundamental_data over 1,100 tickers
    big_tics = [f"F{i:04d}" for i in range(1100)]
    big_df = pd.DataFrame(
        {
            "gvkey": big_tics,
            "datadate": ["2024-06-30"] * len(big_tics),
            "gsector": ["Industrials"] * len(big_tics),
            "pe": np.linspace(5.0, 35.0, len(big_tics)),
        }
    )
    assert store.save_fundamental_data(big_df) == 1100
    got = store.get_fundamental_data(big_tics, start_date="2024-01-01", end_date="2024-12-31")
    assert len(got) == 1100
    assert got["tic"].is_monotonic_increasing
    assert store.get_fundamental_data([]).empty
    assert store.get_fundamental_data(pd.DataFrame({"wrong_col": ["AAPL"]})).empty
    assert store.get_fundamental_data(big_tics, start_date="2025-01-01", end_date="2024-01-01").empty


def test_missing_price_dates_bulk_exact_parity_and_edge_cases(tmp_path):
    store = DataStore(str(tmp_path))

    # Populate partial price history across 6 tickers in Jan 2024
    jan_days = [
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12",
    ]
    price_rows = [
        {"tic": "FULL", "datadate": d} for d in jan_days
    ] + [
        {"tic": "EMPTY", "datadate": "2023-12-28"},  # outside window
        {"tic": "GAP", "datadate": "2024-01-02"},
        {"tic": "GAP", "datadate": "2024-01-03"},
        {"tic": "GAP", "datadate": "2024-01-08"},
        {"tic": "LATE", "datadate": "2024-01-08"},
        {"tic": "LATE", "datadate": "2024-01-09"},
        {"tic": "LATE", "datadate": "2024-01-10"},
    ]
    assert store.save_price_data(pd.DataFrame(price_rows)) == len(price_rows)

    # DataFrame with duplicate tickers, None/NaT/tz-aware/future dateFirstAdded
    univ_df = pd.DataFrame(
        {
            "tickers": ["FULL", "EMPTY", "GAP", "GAP", "LATE", "FUTURE"],
            "dateFirstAdded": [
                None,
                pd.NA,
                "2024-01-04",
                "2024-01-04",
                "2024-01-08",
                "2025-01-01",
            ],
        }
    )
    got = store.get_missing_price_dates_bulk(univ_df, "2024-01-01", "2024-01-12")
    assert got["FULL"] == []
    assert got["EMPTY"] == [
        ("2024-01-02", "2024-01-05"),
        ("2024-01-08", "2024-01-12"),
    ]
    assert got["GAP"] == [
        ("2024-01-04", "2024-01-05"),
        ("2024-01-09", "2024-01-12"),
    ]
    assert got["LATE"] == [("2024-01-11", "2024-01-12")]
    assert got["FUTURE"] == []

    # Reversed range returns empty list per ticker cleanly
    rev = store.get_missing_price_dates_bulk(["FULL", "GAP"], "2024-01-12", "2024-01-01")
    assert rev == {"FULL": [], "GAP": []}

    # Single ticker missing dates handles reversed range cleanly
    assert store.get_missing_price_dates("GAP", "2024-01-12", "2024-01-01") == []
    assert store.get_missing_price_dates("GAP", "2024-01-01", "2024-01-12") == [
        ("2024-01-04", "2024-01-05"),
        ("2024-01-09", "2024-01-12"),
    ]


def test_raw_payload_json_sanitization_and_tz_filter(tmp_path):
    store = DataStore(str(tmp_path))

    payload_df = pd.DataFrame(
        {
            "date": ["2024-03-31", "2024-06-30"],
            "revenue": [1000.0, np.nan],
            "shares": pd.Series([100, 200], dtype="Int64"),
            "updated_at": [pd.Timestamp("2024-05-01 12:00:00"), pd.NaT],
            "flag": np.array([True, False], dtype=np.bool_),
        }
    )
    ver = store._save_raw_payload(
        "FMP",
        "AAPL",
        "income",
        pd.Timestamp("2024-01-01", tz="UTC"),
        pd.Timestamp("2024-12-31", tz="UTC"),
        payload_df,
    )
    assert ver == "raw_income_AAPL"
    assert store.get_raw_payload_latest_date("AAPL", "income", "FMP") == "2024-06-30"

    rows = store.get_raw_payload("AAPL", "income", "2024-01-01", "2024-12-31", "FMP")
    assert rows is not None and len(rows) == 2
    assert rows[0]["revenue"] == 1000.0
    assert rows[0]["flag"] is True
    assert rows[1]["revenue"] is None
    assert rows[1]["updated_at"] is None
    # Strict JSON check (no NaN token)
    with sqlite3.connect(store.db_path) as conn:
        raw_jsons = [r[0] for r in conn.execute("SELECT row_json FROM raw_payloads").fetchall()]
    for rj in raw_jsons:
        json.loads(rj, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_news_ranges_index_plan_sp500_kwargs_and_storage_stats(tmp_path):
    store = DataStore(str(tmp_path))

    # Overlapping, adjacent, malformed, and reversed ranges in news_fetch_log
    store.save_news_fetch_range("AAPL", "2024-01-03", "2024-01-06", 4)
    store.save_news_fetch_range("AAPL", "2024-01-07", "2024-01-10", 4)
    store.save_news_fetch_range("AAPL", "2024-01-20", "2024-01-15", 0)  # malformed reversed
    assert store.get_missing_news_ranges("AAPL", "2024-01-01", "2024-01-15") == [
        ("2024-01-01", "2024-01-02"),
        ("2024-01-11", "2024-01-15"),
    ]
    assert store.get_missing_news_ranges("AAPL", "2024-01-15", "2024-01-01") == []

    # Verify secondary index is used for get_news_articles query plan
    with sqlite3.connect(store.db_path) as conn:
        plan = conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT ticker, published_datetime, published_date
            FROM news_articles
            WHERE ticker = ? AND published_date >= ? AND published_date <= ?
            ORDER BY published_datetime DESC
            """,
            ("AAPL", "2024-01-01", "2024-01-31"),
        ).fetchall()
    plan_text = " ".join(str(row[3]) for row in plan)
    assert "idx_news_articles_ticker_pubdate" in plan_text
    assert "SCAN news_articles" not in plan_text

    # Keyword arg compatibility for save_sp500_components(date=...)
    assert store.save_sp500_components(
        date="2024-01-02", tickers="AAPL,MSFT", sectors="Tech,Tech", dateFirstAdded="1982-11-30"
    )
    assert store.get_sp500_components("2024-01-02") == ("AAPL,MSFT", "Tech,Tech", "1982-11-30")

    # update_news_sentiment rejects complex/bool
    with pytest.raises(ValueError):
        store.update_news_sentiment("AAPL", "2024-01-02 12:00:00", "positive", 1 + 2j, "m")
    with pytest.raises(ValueError):
        store.update_news_sentiment("AAPL", "2024-01-02 12:00:00", "positive", True, "m")

    # get_storage_stats exact byte and file accounting via os.scandir
    f1 = store.processed_dir / "a.bin"
    f1.write_bytes(b"1234567890")
    sub = store.processed_dir / "nested"
    sub.mkdir()
    f2 = sub / "b.bin"
    f2.write_bytes(b"12345")
    stats = store.get_storage_stats()
    assert stats["total_files"] == 2
    assert stats["price_records"] == 0
    assert stats["total_size_mb"] > 0.0
