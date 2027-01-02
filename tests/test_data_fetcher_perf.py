import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data.data_fetcher import (
    DataSourceManager,
    FMPFetcher,
    _index_prices_by_ticker,
    get_all_historical_sp500_tickers,
    get_sp500_members_at_date,
)


class _OfflineMockStore:
    def __init__(self, payload_map=None, prices_df=None):
        self.payload_map = payload_map or {}
        self.prices_df = prices_df if prices_df is not None else pd.DataFrame()
        self.raw_payload_calls = []
        self.saved_prices = []

    def get_raw_payload(self, ticker, key, start, end, source="FMP"):
        self.raw_payload_calls.append((ticker, key, start, end))
        return self.payload_map.get((ticker, key), [])

    def get_raw_payload_latest_date(self, ticker, key, source="FMP"):
        return None

    def get_price_data(self, tickers, start, end):
        return self.prices_df

    def save_price_data(self, df):
        self.saved_prices.append(df)
        return len(df)

    def get_missing_price_dates_bulk(self, tickers, start, end, exchange="NYSE"):
        return {}

    def get_missing_price_dates(self, ticker, start, end, exchange="NYSE"):
        return []


def _make_fetcher(store: _OfflineMockStore, tmp_path: Path, offline_mode: bool = True, api_key=None) -> FMPFetcher:
    with (
        patch("src.data.data_store.get_data_store", return_value=store),
        patch.object(FMPFetcher, "_get_api_key", return_value=api_key),
        patch.object(FMPFetcher, "_init_sentiment_settings"),
    ):
        fetcher = FMPFetcher(cache_dir=str(tmp_path))
        fetcher.offline_mode = offline_mode
        return fetcher


def _make_quarter_payloads(ticker: str, include_zero_ratios: bool = False):
    inc = [
        {
            "calendarYear": "2023",
            "period": "Q1",
            "date": "2023-03-31",
            "revenue": 1000.0,
            "netIncome": 200.0,
            "eps": 0.0 if include_zero_ratios else 2.0,
            "netIncomeRatio": 0.2,
            "filingDate": "2023-05-01",
            "acceptedDate": "2023-05-01 16:00:00",
        },
        {
            "calendarYear": "2023",
            "period": "Q2",
            "date": "2023-06-30",
            "revenue": 1200.0,
            "netIncome": 240.0,
            "eps": None,
            "weightedAverageShsOut": 100.0,
            "netIncomeRatio": 0.2,
            "filingDate": "2023-08-01",
            "acceptedDate": "2023-08-01 16:00:00",
        },
    ]
    bal = [
        {
            "calendarYear": "2023",
            "period": "Q1",
            "date": "2023-03-31",
            "commonStockSharesOutstanding": 100.0,
            "totalStockholdersEquity": 500.0,
            "totalCurrentAssets": 200.0,
            "totalCurrentLiabilities": 100.0,
            "inventory": 0.0 if include_zero_ratios else 20.0,
            "cashAndShortTermInvestments": 0.0 if include_zero_ratios else 80.0,
            "totalLiabilities": 300.0,
            "totalAssets": 800.0,
        },
        {
            "calendarYear": "2023",
            "period": "Q2",
            "date": "2023-06-30",
            "commonStockSharesOutstanding": 100.0,
            "totalStockholdersEquity": 520.0,
            "totalCurrentAssets": 210.0,
            "totalCurrentLiabilities": 105.0,
            "inventory": 25.0,
            "cashAndShortTermInvestments": 85.0,
            "totalLiabilities": 310.0,
            "totalAssets": 830.0,
        },
    ]
    cf = [
        {"calendarYear": "2023", "period": "Q1", "date": "2023-03-31", "commonDividendsPaid": 50.0},
        {"calendarYear": "2023", "period": "Q2", "date": "2023-06-30", "dividendsPaid": 60.0},
    ]
    rat = [
        {
            "calendarYear": "2023",
            "period": "Q1",
            "date": "2023-03-31",
            "dividendPerShare": 0.0 if include_zero_ratios else 0.5,
            "receivablesTurnover": 0.0 if include_zero_ratios else 6.0,
            "debtEquityRatio": 0.0 if include_zero_ratios else 0.6,
            "grossProfitMargin": 0.45,
        },
        {
            "calendarYear": "2023",
            "period": "Q2",
            "date": "2023-06-30",
            "dividendPerShare": 0.5,
            "receivablesTurnover": 5.5,
            "debtEquityRatio": 0.65,
            "grossProfitMargin": 0.48,
        },
    ]
    return {
        (ticker, "income"): inc,
        (ticker, "balance"): bal,
        (ticker, "cashflow"): cf,
        (ticker, "ratios"): rat,
    }


def test_import_has_no_stdout_pollution():
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-c", "import src.data.data_fetcher"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""


def test_get_fundamental_data_preserves_zero_ratios_and_last_quarter_y_return(tmp_path):
    payloads = _make_quarter_payloads("ZERO", include_zero_ratios=True)
    prices_df = pd.DataFrame(
        {
            "tic": ["ZERO"] * 5,
            "datadate": pd.to_datetime(
                ["2023-03-31", "2023-06-01", "2023-06-30", "2023-09-01", "2023-09-29"]
            ),
            "prccd": [100.0, 110.0, 120.0, 132.0, 135.0],
            "adj_close": [100.0, 110.0, 120.0, 132.0, 135.0],
        }
    )
    store = _OfflineMockStore(payloads, prices_df=prices_df)
    fetcher = _make_fetcher(store, tmp_path)
    fetcher.get_price_data = lambda t, s, e: prices_df

    tickers_df = pd.DataFrame({"tickers": ["ZERO"], "sectors": ["Tech"]})
    out = fetcher.get_fundamental_data(tickers_df, "2023-01-01", "2023-09-30", align_quarter_dates=True)
    assert len(out) == 2
    assert list(out["datadate"]) == ["2023-06-01", "2023-09-01"]

    # Falsy 0.0 financial metrics must be preserved rather than turned into NaN or recomputed
    row0 = out.iloc[0]
    assert row0["EPS"] == 0.0
    assert row0["DPS"] == 0.0
    assert row0["acc_rec_turnover"] == 0.0
    assert row0["debt_to_equity"] == 0.0
    assert row0["quick_ratio"] == pytest.approx(2.0)  # (200 - 0) / 100
    assert row0["cash_ratio"] == pytest.approx(0.0)  # 0 / 100

    # Fallback EPS when eps is None: 240 / 100 = 2.4
    row1 = out.iloc[1]
    assert row1["EPS"] == pytest.approx(2.4)
    assert row1["BPS"] == pytest.approx(5.2)
    assert math.isclose(row0["y_return"], math.log(132.0 / 110.0), rel_tol=1e-12)
    assert math.isclose(row1["y_return"], math.log(135.0 / 132.0), rel_tol=1e-12)


def test_get_fundamental_data_empty_tickers_and_list_input(tmp_path):
    store = _OfflineMockStore()
    fetcher = _make_fetcher(store, tmp_path)
    fetcher.get_price_data = lambda t, s, e: pd.DataFrame()

    empty_df = pd.DataFrame({"tickers": [], "sectors": []})
    assert fetcher.get_fundamental_data(empty_df, "2023-01-01", "2023-12-31").empty
    assert fetcher.get_fundamental_data([], "2023-01-01", "2023-12-31").empty
    assert fetcher.get_fundamental_data(None, "2023-01-01", "2023-12-31").empty


def test_get_fundamental_data_accepts_list_of_tickers_and_missing_sectors(tmp_path):
    payloads = _make_quarter_payloads("AAPL")
    prices_df = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL"],
            "datadate": pd.to_datetime(["2023-03-31", "2023-06-30"]),
            "prccd": [150.0, 165.0],
            "adj_close": [150.0, 165.0],
        }
    )
    store = _OfflineMockStore(payloads, prices_df=prices_df)
    fetcher = _make_fetcher(store, tmp_path)
    fetcher.get_price_data = lambda t, s, e: prices_df

    out = fetcher.get_fundamental_data(["AAPL"], "2023-01-01", "2023-06-30", align_quarter_dates=False)
    assert len(out) == 2
    assert out["gsector"].isna().all()
    assert out["y_return"].iloc[0] == pytest.approx(math.log(165.0 / 150.0))


def test_standardize_fundamental_guards_zero_ajexdi(tmp_path):
    store = _OfflineMockStore()
    fetcher = _make_fetcher(store, tmp_path)
    raw = pd.DataFrame(
        {
            "tic": ["A", "B", "C"],
            "datadate": ["2023-01-03", "2023-01-04", "2023-01-05"],
            "prccd": [100.0, 50.0, 25.0],
            "ajexdi": [2.0, 0.0, -1.0],
        }
    )
    out = fetcher._standardize_fundamental_data(raw)
    assert out["adj_close"].iloc[0] == pytest.approx(50.0)
    assert math.isnan(out["adj_close"].iloc[1])
    assert math.isnan(out["adj_close"].iloc[2])


def test_index_prices_by_ticker_handles_nat_null_ticker_and_unsorted_dates():
    df = pd.DataFrame(
        {
            "tic": ["AAPL", None, "AAPL", "MSFT", "AAPL"],
            "datadate": ["2023-02-01", "2023-02-01", "not-a-date", "2023-01-03", "2023-01-03"],
            "prccd": [155.0, 10.0, 999.0, 250.0, 150.0],
            "adj_close": [155.0, 10.0, 999.0, 250.0, 150.0],
        }
    )
    idx = _index_prices_by_ticker(df)
    assert set(idx.keys()) == {"AAPL", "MSFT"}
    days_a, prccd_a, adj_a = idx["AAPL"]
    assert days_a == sorted(days_a)
    assert list(prccd_a) == [150.0, 155.0]
    assert list(adj_a) == [150.0, 155.0]


def test_get_sp500_members_at_date_handles_unsorted_csv_and_whitespace(tmp_path):
    csv_path = tmp_path / "sp500_hist.csv"
    csv_path.write_text(
        "date,tickers\n"
        '"2024-06-01"," AAPL , MSFT , GOOG "\n'
        '"2020-01-01","AAPL,IBM"\n'
        '"2022-01-01"," AAPL , MSFT , TSLA "\n',
        encoding="utf-8-sig",
    )
    assert get_sp500_members_at_date("2023-01-01", str(csv_path)) == {"AAPL", "MSFT", "TSLA"}
    assert get_sp500_members_at_date("2019-12-31", str(csv_path)) == set()
    assert get_all_historical_sp500_tickers(str(csv_path), start_date="2022-01-01") == {
        "AAPL",
        "MSFT",
        "TSLA",
        "GOOG",
    }


def test_data_source_manager_handles_no_available_source_cleanly():
    store = _OfflineMockStore()
    with (
        patch("src.data.data_store.get_data_store", return_value=store),
        patch.object(FMPFetcher, "is_available", return_value=False),
    ):
        mgr = DataSourceManager()
    assert mgr.current_source is None
    assert mgr.current_source_name is None
    assert mgr.get_source_info()["current_source"] is None
    with pytest.raises(RuntimeError, match="No available data source"):
        mgr.get_price_data(["AAPL"], "2023-01-01", "2023-01-10")


def test_get_price_data_accepts_list_and_passes_timeout(tmp_path):
    mock_resp = MagicMock()
    mock_resp.json.return_value = [
        {
            "date": "2023-03-01",
            "close": 100.0,
            "open": 99.0,
            "high": 101.0,
            "low": 98.0,
            "volume": 1000,
        }
    ]
    mock_resp.raise_for_status.return_value = None

    store = _OfflineMockStore(prices_df=pd.DataFrame([{"tic": "AAPL", "datadate": "2023-03-01", "prccd": 100.0}]))
    store.get_missing_price_dates_bulk = lambda *args, **kwargs: {"AAPL": [("2023-03-01", "2023-03-01")]}
    fetcher = _make_fetcher(store, tmp_path, offline_mode=False, api_key="demo-key")

    with patch("src.data.data_fetcher.requests.get", return_value=mock_resp) as mock_get:
        out = fetcher.get_price_data(["AAPL"], "2023-03-01", "2023-03-01")
    assert len(out) == 1
    assert mock_get.call_args.kwargs.get("timeout") == 30
    assert len(store.saved_prices) == 1


def test_parse_sentiment_response_preserves_zero_confidence_and_rejects_invalid(tmp_path):
    store = _OfflineMockStore()
    fetcher = _make_fetcher(store, tmp_path)

    assert fetcher._parse_sentiment_response('{"sentiment": "neutral", "confidence": 0.0}') == {
        "sentiment": "neutral",
        "confidence": 0.0,
    }
    assert fetcher._parse_sentiment_response('{"sentiment": "positive", "confidence": true}') == {
        "sentiment": "positive",
        "confidence": None,
    }
    assert fetcher._parse_sentiment_response('{"sentiment": "negative", "confidence": NaN}') == {
        "sentiment": "negative",
        "confidence": None,
    }


def test_fetch_fmp_data_queries_store_once_per_call(tmp_path):
    store = _OfflineMockStore(payload_map={("AAPL", "income"): [{"date": "2023-03-31"}]})
    fetcher = _make_fetcher(store, tmp_path)
    data = fetcher._fetch_fmp_data("AAPL", "income-statement", "quarter", "2023-01-01", "2023-12-31")
    assert data == [{"date": "2023-03-31"}]
    assert len(store.raw_payload_calls) == 1


def test_mixed_timezone_datadate_indexed_and_standardized(tmp_path):
    df = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL"],
            "datadate": ["2023-06-30T00:00:00-04:00", "2023-12-31T00:00:00-05:00"],
            "prccd": [190.0, 195.0],
            "adj_close": [190.0, 195.0],
        }
    )
    idx = _index_prices_by_ticker(df)
    assert "AAPL" in idx
    days, prccd, adj = idx["AAPL"]
    assert len(days) == 2
    assert prccd.tolist() == [190.0, 195.0]
    assert adj.tolist() == [190.0, 195.0]

    fetcher = _make_fetcher(_OfflineMockStore(), tmp_path)
    std = fetcher._standardize_price_data(df)
    assert pd.api.types.is_datetime64_any_dtype(std["datadate"].dtype)
    assert len(std) == 2


def test_shares_out_skips_zero_and_uses_positive_fallback(tmp_path):
    inc = [
        {
            "calendarYear": "2023",
            "period": "Q1",
            "date": "2023-03-31",
            "revenue": 1000.0,
            "netIncome": 200.0,
            "weightedAverageShsOutDil": 0,
            "weightedAverageShsOut": 100.0,
            "filingDate": "2023-05-01",
            "acceptedDate": "2023-05-01 16:00:00",
        }
    ]
    bal = [
        {
            "calendarYear": "2023",
            "period": "Q1",
            "date": "2023-03-31",
            "commonStockSharesOutstanding": 0,
            "totalStockholdersEquity": 500.0,
            "totalAssets": 800.0,
            "totalLiabilities": 300.0,
        }
    ]
    px = pd.DataFrame([{"tic": "AAPL", "datadate": "2023-03-31", "prccd": 150.0, "adj_close": 150.0}])
    store = _OfflineMockStore(
        payload_map={("AAPL", "income"): inc, ("AAPL", "balance"): bal},
        prices_df=px,
    )
    fetcher = _make_fetcher(store, tmp_path)
    fetcher.get_price_data = lambda t, s, e: px
    tickers_df = pd.DataFrame({"tickers": ["AAPL"], "sectors": ["Tech"]})
    out = fetcher.get_fundamental_data(tickers_df, "2023-01-01", "2023-12-31")
    assert len(out) == 1
    assert out.iloc[0]["BPS"] == pytest.approx(5.0)
    assert out.iloc[0]["EPS"] == pytest.approx(2.0)


def test_fetch_fmp_data_online_negative_cache_avoids_http_refetch(tmp_path):
    store = _OfflineMockStore(payload_map={})
    store.get_raw_payload_latest_date = lambda ticker, key, source="FMP": pd.Timestamp.today().strftime("%Y-%m-%d")
    fetcher = _make_fetcher(store, tmp_path, offline_mode=False, api_key="demo-key")

    with patch("src.data.data_fetcher.requests.get") as mock_get:
        data = fetcher._fetch_fmp_data("AAPL", "income-statement", "quarter", "2025-01-01", "2026-12-31")
    assert data == []
    mock_get.assert_not_called()
    assert len(store.raw_payload_calls) == 1

