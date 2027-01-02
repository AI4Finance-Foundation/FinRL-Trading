from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest

import src.data.trading_calendar as tc


def test_calendar_lib_initialized_and_not_overwritten():
    # pandas_market_calendars is installed in this environment; _calendar_lib must reflect it
    assert tc._calendar_lib == "pandas_market_calendars"
    assert tc.mcal is not None


def test_get_trading_days_matches_schedule_and_handles_edge_cases():
    cal = tc.mcal.get_calendar("NYSE")
    for start, end in [
        ("2024-01-01", "2024-12-31"),
        ("2020-01-01", "2025-12-31"),
        ("1950-01-01", "1950-01-31"),  # Pre-1952 Saturday trading sessions
    ]:
        expected = cal.schedule(start_date=start, end_date=end, tz=None).index
        actual = tc.get_trading_days(start, end, exchange="NYSE")
        assert actual.equals(expected)
        assert actual.tz is None

    # Reversed range returns empty instead of raising ValueError
    assert len(tc.get_trading_days("2024-01-10", "2024-01-05")) == 0
    assert tc.get_trading_days_set("2024-01-10", "2024-01-05") == set()


def test_is_trading_day_holidays_adhoc_closures_and_formats():
    assert tc.is_trading_day("2024-01-02") is True
    assert tc.is_trading_day("2024-01-01") is False  # New Year's Day
    assert tc.is_trading_day("2024-07-04") is False  # Independence Day
    assert tc.is_trading_day("2001-09-11") is False  # 9/11 adhoc closure
    assert tc.is_trading_day("2012-10-29") is False  # Hurricane Sandy
    assert tc.is_trading_day("2012-10-30") is False  # Hurricane Sandy
    assert tc.is_trading_day("2024-01-02 15:30:00") is True
    assert tc.is_trading_day(date(2024, 1, 2)) is True
    assert tc.is_trading_day(pd.Timestamp("2024-01-02")) is True
    assert tc.is_trading_day("2024-01-02T00:00:00Z") is True

    with pytest.raises(ValueError):
        tc.is_trading_day("not-a-date")
    with pytest.raises(ValueError):
        tc.is_trading_day(pd.NaT)


def test_filter_trading_days_dense_sparse_and_mixed_formats():
    assert tc.filter_trading_days([]) == []

    # Sparse wide span (must preserve order and duplicates without scanning decades)
    sparse = ["1961-01-04", "2024-01-01", "2024-01-02", "2024-12-25", "2024-01-02"]
    assert tc.filter_trading_days(sparse) == ["1961-01-04", "2024-01-02", "2024-01-02"]

    # Dense full-year parity with get_trading_days_set
    all_2024 = pd.date_range("2024-01-01", "2024-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    expected = [d for d in all_2024 if d in tc.get_trading_days_set("2024-01-01", "2024-12-31")]
    assert tc.filter_trading_days(all_2024) == expected

    # Mixed / timestamp / date inputs
    mixed = ["2024-1-2", "2024-01-02 09:30:00", date(2024, 1, 1), pd.Timestamp("2024-01-03")]
    assert tc.filter_trading_days(mixed) == ["2024-01-02", "2024-01-02", "2024-01-03"]


def test_get_missing_trading_days_normalizes_timestamps_and_caps_today():
    # Existing dates with timestamps & date objects must NOT be reported as missing
    all_td = tc.get_trading_days("2024-01-02", "2024-01-10")
    existing_mixed = [
        f"{all_td[0].strftime('%Y-%m-%d')} 00:00:00",
        all_td[1].to_pydatetime(),
        all_td[3].date(),
    ]
    expected_missing = [all_td[2].strftime("%Y-%m-%d")] + [
        d.strftime("%Y-%m-%d") for d in all_td[4:]
    ]
    assert tc.get_missing_trading_days(existing_mixed, "2024-01-02", "2024-01-10") == expected_missing

    # When end_date >= today in exchange timezone, end_date caps at latest existing <= end_date
    future_end = (date.today() + timedelta(days=5)).isoformat()
    recent_start = (date.today() - timedelta(days=10)).isoformat()
    all_recent = tc.get_trading_days(recent_start, future_end)
    assert len(all_recent) >= 4
    existing_recent = [
        all_recent[0].strftime("%Y-%m-%d 00:00:00"),
        all_recent[1].strftime("%Y-%m-%d"),
        all_recent[3].strftime("%Y-%m-%d 16:00:00"),
    ]
    capped_expected = [all_recent[2].strftime("%Y-%m-%d")]
    assert tc.get_missing_trading_days(existing_recent, recent_start, future_end) == capped_expected

    # When all existing dates precede start_date and end_date >= today, return [] instead of crashing
    assert tc.get_missing_trading_days(["2020-01-02"], recent_start, future_end) == []


def test_consolidate_date_ranges_unsorted_duplicates_non_padded_and_errors():
    assert tc.consolidate_date_ranges([]) == []
    assert tc.consolidate_date_ranges(["2024-01-02"]) == [("2024-01-02", "2024-01-02")]
    assert tc.consolidate_date_ranges(["2024-01-02", "2024-01-02", "2024-01-02"]) == [
        ("2024-01-02", "2024-01-02")
    ]

    # Non-padded dates must sort chronologically (not lexicographically where '2024-1-2' > '2024-01-10')
    assert tc.consolidate_date_ranges(["2024-01-10", "2024-1-2", "2024-01-03"]) == [
        ("2024-01-02", "2024-01-03"),
        ("2024-01-10", "2024-01-10"),
    ]

    # Unsorted with duplicates and leap-year boundary
    unsorted = ["2024-03-01", "2024-02-28", "2024-02-29", "2024-02-28", "2024-01-05"]
    assert tc.consolidate_date_ranges(unsorted) == [
        ("2024-01-05", "2024-01-05"),
        ("2024-02-28", "2024-03-01"),
    ]

    # pd.Series / DatetimeIndex inputs
    s = pd.Series(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"])
    assert tc.consolidate_date_ranges(s) == [
        ("2024-01-04", "2024-01-05"),
        ("2024-01-08", "2024-01-10"),
    ]

    # Invalid date or NaT raises ValueError
    with pytest.raises(ValueError):
        tc.consolidate_date_ranges(["2024-01-02", "2024-02-30"])
    with pytest.raises(ValueError):
        tc.consolidate_date_ranges([pd.NaT])


def test_exchange_calendars_and_weekday_fallbacks_work(monkeypatch):
    # Clear caches before switching backend
    tc._get_calendar_cached.cache_clear()
    tc._cached_trading_days_index.cache_clear()
    tc._cached_trading_days.cache_clear()

    # 1. exchange_calendars backend
    with patch.object(tc, "_calendar_lib", "exchange_calendars"):
        days = tc.get_trading_days("2024-01-01", "2024-01-10", exchange="NYSE")
        assert "2024-01-02" in days.strftime("%Y-%m-%d").tolist()
        assert "2024-01-01" not in days.strftime("%Y-%m-%d").tolist()
        assert tc.is_trading_day("2024-01-02", exchange="NYSE") is True
        assert tc.is_trading_day("2024-01-01", exchange="NYSE") is False

    tc._get_calendar_cached.cache_clear()
    tc._cached_trading_days_index.cache_clear()
    tc._cached_trading_days.cache_clear()

    # 2. Pure weekday business-day fallback when neither library is installed
    with patch.object(tc, "_calendar_lib", None):
        days = tc.get_trading_days("2024-01-01", "2024-01-07", exchange="NYSE")
        assert days.strftime("%Y-%m-%d").tolist() == [
            "2024-01-01",
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
        ]
        assert tc.is_trading_day("2024-01-06", exchange="NYSE") is False

    # Restore caches cleanly
    tc._get_calendar_cached.cache_clear()
    tc._cached_trading_days_index.cache_clear()
    tc._cached_trading_days.cache_clear()


def test_get_exchange_timezone_returns_zoneinfo_without_pytz():
    ny_tz = tc._get_exchange_timezone("NYSE")
    assert ny_tz.key == "America/New_York"
    jpx_tz = tc._get_exchange_timezone("JPX")
    assert jpx_tz.key == "Asia/Tokyo"
    lse_tz = tc._get_exchange_timezone("LSE")
    assert lse_tz.key == "Europe/London"
    cme_tz = tc._get_exchange_timezone("CME_Equity")
    assert cme_tz.key == "America/Chicago"


def test_get_missing_trading_days_caps_at_latest_existing_le_end():
    from zoneinfo import ZoneInfo

    # Ensure dates beyond end_str do not disable the cap when end_date >= exchange today
    with patch.object(tc, "_cached_trading_days", return_value=["2026-12-30", "2026-12-31", "2027-01-02"]) as mock_ctd:
        missing = tc.get_missing_trading_days(
            ["2026-12-29", "2026-12-30", "2026-12-31"],
            "2026-12-29",
            "2099-01-01",
            exchange="NYSE",
        )
        assert missing == ["2027-01-02"]
        mock_ctd.assert_called_once_with("NYSE", "2026-12-29", "2026-12-31")

    # Exact counterexample: today=2027-01-02, end_date=2027-01-02, existing includes 2027-01-03
    with (
        patch.object(tc, "datetime") as mock_dt,
        patch.object(tc, "_cached_trading_days", return_value=["2026-12-30", "2026-12-31", "2027-01-02"]) as mock_ctd2,
    ):
        mock_dt.now.return_value = datetime(2027, 1, 2, 12, 0, tzinfo=ZoneInfo("America/New_York"))
        mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
        missing2 = tc.get_missing_trading_days(
            ["2026-12-29", "2026-12-30", "2027-01-03"],
            "2026-12-29",
            "2027-01-02",
            exchange="NYSE",
        )
        assert missing2 == ["2026-12-31", "2027-01-02"]
        mock_ctd2.assert_called_once_with("NYSE", "2026-12-29", "2026-12-30")


def test_filter_trading_days_accepts_pandas_and_numpy_containers():
    expected = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    assert tc.filter_trading_days(pd.date_range("2024-01-01", "2024-01-05")) == expected
    assert tc.filter_trading_days(pd.Series(["2024-01-01", "2024-01-02"])) == ["2024-01-02"]
    assert tc.filter_trading_days(pd.Index(["2024-01-01", "2024-01-02"])) == ["2024-01-02"]
    assert tc.filter_trading_days(pd.date_range("2024-01-01", "2024-01-05").to_numpy()) == expected


def test_tz_aware_stdlib_datetime_converts_to_utc():
    dt = datetime(2024, 1, 1, 20, 0, tzinfo=timezone(timedelta(hours=-5)))  # 2024-01-02 01:00 UTC
    assert tc._parse_single_date(dt) == date(2024, 1, 2)
    assert tc.is_trading_day(dt) is True
    assert tc.is_trading_day(pd.Timestamp(dt)) is True


def test_consolidate_date_ranges_mixed_format_series():
    res = tc.consolidate_date_ranges(pd.Series(["2024-01-02", "2024/01/03"]))
    assert res == [("2024-01-02", "2024-01-03")]

