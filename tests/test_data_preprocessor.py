"""Offline regression tests for adaptive rotation data preprocessing boundaries and slicing."""

import pandas as pd
import pytest

from src.strategies.adaptive_rotation.data_preprocessor import (
    DataPreprocessor,
    aggregate_daily_to_weekly,
    align_symbols_to_common_dates,
    get_data_as_of_date,
)
from src.strategies.adaptive_rotation.utils.calendar_utils import get_week_end_dates


def test_aggregate_daily_to_weekly_excludes_previous_week_on_holiday_shortened_week():
    # 2024-03-29 is Good Friday (NYSE holiday), so the week ends Thursday 2024-03-28
    daily_dates = pd.bdate_range("2024-03-18", "2024-04-05")
    daily_df = pd.DataFrame(
        {
            "open": [100.0 + i for i in range(len(daily_dates))],
            "high": [101.0 + i for i in range(len(daily_dates))],
            "low": [99.0 + i for i in range(len(daily_dates))],
            "close": [100.5 + i for i in range(len(daily_dates))],
            "volume": [100.0] * len(daily_dates),
        },
        index=daily_dates,
    )

    week_ends = get_week_end_dates("2024-03-25", "2024-04-05")
    assert pd.Timestamp("2024-03-28") in week_ends

    weekly = aggregate_daily_to_weekly(daily_df, week_ends, method="last_available")
    thu_bar = weekly.loc[pd.Timestamp("2024-03-28")]

    assert thu_bar["open"] == daily_df.loc[pd.Timestamp("2024-03-25"), "open"]
    assert thu_bar["high"] == daily_df.loc[pd.Timestamp("2024-03-25"):pd.Timestamp("2024-03-28"), "high"].max()
    assert thu_bar["low"] == daily_df.loc[pd.Timestamp("2024-03-25"):pd.Timestamp("2024-03-28"), "low"].min()
    assert thu_bar["close"] == daily_df.loc[pd.Timestamp("2024-03-28"), "close"]
    assert thu_bar["volume"] == 400.0


def test_aggregate_daily_to_weekly_does_not_leak_prior_sunday_into_next_week():
    daily_dates = pd.bdate_range("2024-03-18", "2024-04-05")
    daily_df = pd.DataFrame(
        {
            "open": [100.0] * len(daily_dates),
            "high": [105.0] * len(daily_dates),
            "low": [95.0] * len(daily_dates),
            "close": [102.0] * len(daily_dates),
            "volume": [100.0] * len(daily_dates),
        },
        index=daily_dates,
    )
    # Add an outlier Sunday bar belonging to the prior ISO week (2024-03-31)
    sunday_bar = pd.DataFrame(
        {"open": [999.0], "high": [999.0], "low": [999.0], "close": [999.0], "volume": [1000.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2024-03-31")]),
    )
    combined = pd.concat([daily_df, sunday_bar]).sort_index()

    week_ends = get_week_end_dates("2024-03-25", "2024-04-05")
    weekly = aggregate_daily_to_weekly(combined, week_ends, method="last_available")
    apr5_bar = weekly.loc[pd.Timestamp("2024-04-05")]

    assert apr5_bar["high"] == 105.0
    assert apr5_bar["volume"] == 500.0


def test_align_symbols_drop_raises_when_no_complete_common_dates_exist():
    sym_a = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex(["2024-01-05"]))
    sym_b = pd.DataFrame({"close": [200.0]}, index=pd.DatetimeIndex(["2024-01-12"]))

    with pytest.raises(ValueError, match="No common dates found"):
        align_symbols_to_common_dates({"A": sym_a, "B": sym_b}, fill_method="drop")


def test_get_weekly_returns_respects_lookback_and_returns_full_non_nan_window():
    prep = object.__new__(DataPreprocessor)
    w_dates = pd.date_range("2024-01-05", periods=20, freq="W-FRI")
    prep.weekly_data = {
        "AAPL": pd.DataFrame({"close": [100.0 + i for i in range(20)]}, index=w_dates)
    }

    # Without as_of_date, lookback_periods must still be honored
    ret_no_date = prep.get_weekly_returns(lookback_periods=5)["AAPL"]
    assert len(ret_no_date) == 5
    assert ret_no_date.notna().all()
    assert ret_no_date.index.equals(w_dates[-5:])

    # With as_of_date and lookback_periods=5, expect 5 valid returns (not 4 + leading NaN)
    ret_with_date = prep.get_weekly_returns(as_of_date=w_dates[-1], lookback_periods=5)["AAPL"]
    assert len(ret_with_date) == 5
    assert ret_with_date.notna().all()
    assert ret_with_date.index.equals(w_dates[-5:])
    pd.testing.assert_series_equal(ret_with_date, ret_no_date)

    # Zero lookback returns empty series
    ret_zero = prep.get_weekly_returns(lookback_periods=0)["AAPL"]
    assert ret_zero.empty


def test_get_data_as_of_date_zero_lookback_returns_empty_slice():
    dates = pd.date_range("2024-01-05", periods=10, freq="W-FRI")
    data = {"AAPL": pd.DataFrame({"close": [100.0 + i for i in range(10)]}, index=dates)}

    sliced = get_data_as_of_date(data, dates[-1], lookback_periods=0)

    assert sliced["AAPL"].empty
    assert list(sliced["AAPL"].columns) == ["close"]
