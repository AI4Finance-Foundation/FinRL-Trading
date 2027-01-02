"""Offline regression tests for UniverseManager boundary and empty-input handling."""

import sys
from pathlib import Path

import pandas as pd

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from src.strategies.universe_manager import UniverseManager


COL_MAP = {"tic_name": "tic", "trade_date": "date"}


def test_empty_stock_selection_returns_empty_universe_without_crashing():
    cal = pd.bdate_range("2024-01-02", "2024-01-10")
    empty_selection = pd.DataFrame(columns=["tic", "date"])

    um = UniverseManager(empty_selection, COL_MAP, cal)

    assert um.universe_df.empty
    assert list(um.universe_df.columns) == ["date", "tic_name", "in_universe"]
    assert um.universe_map == {}
    assert um.is_in_universe("AAPL", "2024-01-03") is False
    assert um.get_universe("2024-01-03") == set()


def test_date_filter_removing_all_rows_returns_empty_universe():
    cal = pd.bdate_range("2024-01-02", "2024-01-10")
    selection = pd.DataFrame({"tic": ["AAPL", "MSFT"], "date": ["2024-01-02", "2024-01-03"]})

    um = UniverseManager(
        selection,
        COL_MAP,
        cal,
        backtest_start="2024-02-01",
    )

    assert um.universe_df.empty
    assert list(um.universe_df.columns) == ["date", "tic_name", "in_universe"]
    assert um.universe_map == {}


def test_trade_dates_on_or_after_last_calendar_day_return_empty_universe():
    cal = pd.bdate_range("2024-01-02", "2024-01-10")
    selection = pd.DataFrame(
        {
            "tic": ["AAPL", "MSFT"],
            "date": [cal[-1], cal[-1] + pd.Timedelta(days=5)],
        }
    )

    um = UniverseManager(selection, COL_MAP, cal)

    assert um.universe_df.empty
    assert list(um.universe_df.columns) == ["date", "tic_name", "in_universe"]
    assert um.universe_map == {}


def test_empty_trading_calendar_returns_empty_universe():
    selection = pd.DataFrame({"tic": ["AAPL"], "date": ["2024-01-02"]})

    um = UniverseManager(selection, COL_MAP, pd.DatetimeIndex([]))

    assert um.universe_df.empty
    assert list(um.universe_df.columns) == ["date", "tic_name", "in_universe"]
    assert um.universe_map == {}
    assert um.is_in_universe("AAPL", "2024-01-03") is False


def test_get_universe_returns_defensive_copy_and_normal_activation_works():
    cal = pd.bdate_range("2024-01-02", "2024-01-10")
    selection = pd.DataFrame({"tic": ["AAPL"], "date": ["2024-01-02"]})

    um = UniverseManager(selection, COL_MAP, cal)

    # Selection on 2024-01-02 activates on the next trading day (2024-01-03)
    assert um.is_in_universe("AAPL", "2024-01-02") is False
    assert um.is_in_universe("AAPL", "2024-01-03") is True

    # Mutating returned set must not corrupt internal universe_map
    tickers = um.get_universe("2024-01-03")
    tickers.add("MUTATED")
    assert um.is_in_universe("MUTATED", "2024-01-03") is False
