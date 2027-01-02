from datetime import date, datetime

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

from src.strategies.adaptive_rotation.utils import calendar_utils as cu
from src.strategies.adaptive_rotation.utils.calendar_utils import (
    TradingCalendarIndex,
    align_to_trading_day,
    get_available_exchanges,
    get_next_trading_day,
    get_previous_trading_day,
    get_trading_calendar,
    get_week_end_dates,
    is_trading_day,
    trading_days_between,
)


def _reference_schedule_index(start, end, exchange="NYSE") -> pd.DatetimeIndex:
    cal = mcal.get_calendar(exchange)
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    if s.tzinfo is not None:
        s = s.tz_localize(None)
    if e.tzinfo is not None:
        e = e.tz_localize(None)
    s = s.normalize()
    e = e.normalize()
    if s > e:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")
    sched = cal.schedule(start_date=s, end_date=e)
    if len(sched) == 0:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")
    return pd.DatetimeIndex(sched.index).tz_localize(None).normalize().unique()


def test_no_global_query_cache_state():
    assert not hasattr(cu, "_calendar_cache")


def test_get_trading_calendar_matches_schedule_across_exchanges():
    for ex in ("NYSE", "NASDAQ", "LSE", "JPX", "HKEX", "XSAU", "24/7"):
        got = get_trading_calendar("2024-01-01", "2024-06-30", exchange=ex)
        expected = _reference_schedule_index("2024-01-01", "2024-06-30", exchange=ex)
        assert got.equals(expected), f"Mismatch for exchange {ex}"
        assert got.is_monotonic_increasing
        assert got.is_unique
        assert got.tz is None
        assert (got == got.normalize()).all()

    # NYSE pre-1952 Saturday trading boundary must match pandas_market_calendars exactly
    got_pre = get_trading_calendar("1950-01-01", "1953-01-01", exchange="NYSE")
    expected_pre = (
        mcal.get_calendar("NYSE")
        .valid_days(pd.Timestamp("1950-01-01"), pd.Timestamp("1953-01-01"), tz="UTC")
        .tz_localize(None)
        .normalize()
    )
    assert got_pre.equals(expected_pre)


def test_timezone_naive_aware_mixed_and_time_of_day_normalization():
    expected = get_trading_calendar("2024-01-01", "2024-01-31")

    # Mixed tz-aware and tz-naive endpoints must not raise TypeError
    mixed_a = get_trading_calendar(
        pd.Timestamp("2024-01-01 16:30:00", tz="America/New_York"),
        pd.Timestamp("2024-01-31"),
    )
    mixed_b = get_trading_calendar(
        "2024-01-01",
        pd.Timestamp("2024-01-31 09:00:00", tz="UTC"),
    )
    both_tz = get_trading_calendar(
        datetime(2024, 1, 1, 12, 0),
        date(2024, 1, 31),
    )
    assert mixed_a.equals(expected)
    assert mixed_b.equals(expected)
    assert both_tz.equals(expected)

    # Reversed range with mixed tz must return empty DatetimeIndex instead of raising
    rev = get_trading_calendar(
        pd.Timestamp("2024-01-20", tz="UTC"),
        pd.Timestamp("2024-01-10"),
    )
    assert len(rev) == 0

    # Same day with reversed time-of-day components must normalize cleanly
    same_day = get_trading_calendar("2024-01-02 15:00:00", "2024-01-02 09:00:00")
    assert list(same_day) == [pd.Timestamp("2024-01-02")]

    # is_trading_day / trading_days_between / align with tz-aware inputs
    assert is_trading_day(pd.Timestamp("2024-01-02 15:00:00", tz="UTC")) is True
    assert is_trading_day(pd.Timestamp("2024-01-01 12:00:00", tz="America/New_York")) is False
    assert trading_days_between(
        pd.Timestamp("2024-01-01", tz="UTC"),
        pd.Timestamp("2024-01-31", tz="America/New_York"),
    ) == len(expected)

    aligned = align_to_trading_day(pd.Timestamp("2024-01-05 16:00:00", tz="America/New_York"))
    assert aligned == pd.Timestamp("2024-01-05")
    assert aligned.tzinfo is None


def test_reversed_and_invalid_inputs():
    # Reversed range returns 0 / empty cleanly
    assert len(get_trading_calendar("2024-02-01", "2024-01-01")) == 0
    assert len(get_week_end_dates("2024-02-01", "2024-01-01")) == 0
    assert trading_days_between("2024-02-01", "2024-01-01", inclusive="both") == 0
    assert trading_days_between("2024-02-01", "2024-01-01", inclusive="neither") == 0

    # Invalid inclusive / method / n_days / NaT must raise ValueError even when date is a trading day or start > end
    with pytest.raises(ValueError):
        trading_days_between("2024-02-01", "2024-01-01", inclusive="invalid")
    with pytest.raises(ValueError):
        trading_days_between("2024-01-02", "2024-01-05", inclusive="invalid")
    with pytest.raises(ValueError):
        align_to_trading_day("2024-01-02", method="invalid")
    with pytest.raises(ValueError):
        align_to_trading_day("2024-01-06", method="invalid")
    with pytest.raises(ValueError):
        get_next_trading_day("2024-01-05", n_days=0)
    with pytest.raises(ValueError):
        get_next_trading_day("2024-01-05", n_days=-2)
    with pytest.raises(ValueError):
        get_next_trading_day("2024-01-05", n_days=True)
    with pytest.raises(ValueError):
        get_previous_trading_day("2024-01-08", n_days=0)
    with pytest.raises(ValueError):
        get_previous_trading_day("2024-01-08", n_days=1.5)
    with pytest.raises(ValueError):
        is_trading_day(pd.NaT)
    with pytest.raises(ValueError):
        get_trading_calendar(None, "2024-01-31")


def test_get_week_end_dates_matches_isocalendar_over_125_years():
    # Exhaustively verify int64 ISO-week boundary logic against pandas isocalendar
    all_days = pd.date_range("1900-01-01", "2024-12-31", freq="D")
    iso = all_days.isocalendar()
    df = pd.DataFrame(
        {"date": all_days, "y": iso["year"].to_numpy(), "w": iso["week"].to_numpy()}
    )
    expected_days = pd.DatetimeIndex(df.groupby(["y", "w"])["date"].max().to_numpy())

    got_idx = cu._iso_week_end_mask(all_days)
    assert got_idx.equals(expected_days)

    # Holiday-shortened week (Christmas 2024: Dec 25 closed, Dec 27 open; Good Friday 2024: Mar 29 closed -> Mar 28)
    xmas_week = get_week_end_dates("2024-12-23", "2024-12-27")
    assert list(xmas_week) == [pd.Timestamp("2024-12-27")]

    good_friday_week = get_week_end_dates("2024-03-25", "2024-03-29")
    assert list(good_friday_week) == [pd.Timestamp("2024-03-28")]

    # 50-year NYSE exact parity with isocalendar groupby
    td_50y = get_trading_calendar("1975-01-01", "2024-12-31")
    got_50y = get_week_end_dates("1975-01-01", "2024-12-31")
    iso_50y = td_50y.isocalendar()
    df = pd.DataFrame({"date": td_50y, "y": iso_50y["year"].to_numpy(), "w": iso_50y["week"].to_numpy()})
    expected_50y = pd.DatetimeIndex(df.groupby(["y", "w"])["date"].max().to_numpy())
    assert got_50y.equals(expected_50y)


def test_trading_days_between_all_inclusive_modes():
    # 2024-01-02 (Tue, trading) to 2024-01-05 (Fri, trading): 4 trading days [2, 3, 4, 5]
    assert trading_days_between("2024-01-02", "2024-01-05", inclusive="both") == 4
    assert trading_days_between("2024-01-02", "2024-01-05", inclusive="left") == 3
    assert trading_days_between("2024-01-02", "2024-01-05", inclusive="right") == 3
    assert trading_days_between("2024-01-02", "2024-01-05", inclusive="neither") == 2

    # Same trading day
    assert trading_days_between("2024-01-02", "2024-01-02", inclusive="both") == 1
    assert trading_days_between("2024-01-02", "2024-01-02", inclusive="left") == 0
    assert trading_days_between("2024-01-02", "2024-01-02", inclusive="right") == 0
    assert trading_days_between("2024-01-02", "2024-01-02", inclusive="neither") == 0

    # Weekend-only range
    for inc in ("both", "left", "right", "neither"):
        assert trading_days_between("2024-01-06", "2024-01-07", inclusive=inc) == 0


def test_align_to_trading_day_all_methods_and_holidays():
    # Saturday 2024-01-06: prev=Fri 2024-01-05 (1d), next=Mon 2024-01-08 (2d)
    assert align_to_trading_day("2024-01-06", method="forward") == pd.Timestamp("2024-01-08")
    assert align_to_trading_day("2024-01-06", method="backward") == pd.Timestamp("2024-01-05")
    assert align_to_trading_day("2024-01-06", method="nearest") == pd.Timestamp("2024-01-05")

    # Sunday 2024-01-07: prev=Fri 2024-01-05 (2d), next=Mon 2024-01-08 (1d)
    assert align_to_trading_day("2024-01-07", method="nearest") == pd.Timestamp("2024-01-08")

    # New Year's Day 2024-01-01 (Mon holiday): prev=Fri 2023-12-29 (3d), next=Tue 2024-01-02 (1d)
    assert align_to_trading_day("2024-01-01", method="forward") == pd.Timestamp("2024-01-02")
    assert align_to_trading_day("2024-01-01", method="backward") == pd.Timestamp("2023-12-29")
    assert align_to_trading_day("2024-01-01", method="nearest") == pd.Timestamp("2024-01-02")

    # Large n_days forward and backward (exceeding naive 2*n + 10 buffer or crossing year boundary)
    assert get_next_trading_day("2024-12-24", n_days=20) == get_trading_calendar("2024-12-25", "2025-03-01")[19]
    assert get_previous_trading_day("2025-01-31", n_days=20) == get_trading_calendar("2024-11-15", "2025-01-30")[-20]


def test_trading_calendar_index_exact_parity_with_standalone_and_batch():
    cal_idx = TradingCalendarIndex("2020-01-01", "2025-12-31", exchange="NYSE")
    assert len(cal_idx) == len(get_trading_calendar("2020-01-01", "2025-12-31"))
    assert cal_idx.trading_days.equals(get_trading_calendar("2020-01-01", "2025-12-31"))

    rng = np.random.default_rng(123)
    sample_dates = pd.date_range("2020-06-01", "2025-06-01", freq="D")
    chosen = sample_dates[rng.choice(len(sample_dates), size=120, replace=False)]

    # Exact scalar parity against standalone functions
    for d in chosen:
        assert is_trading_day(d, calendar_index=cal_idx) == is_trading_day(d)
        assert (d in cal_idx) == is_trading_day(d)
        for method in ("forward", "backward", "nearest"):
            assert align_to_trading_day(d, method=method, calendar_index=cal_idx) == align_to_trading_day(d, method=method)
        assert get_next_trading_day(d, n_days=3, calendar_index=cal_idx) == get_next_trading_day(d, n_days=3)
        assert get_previous_trading_day(d, n_days=3, calendar_index=cal_idx) == get_previous_trading_day(d, n_days=3)

    # Vectorized batch parity
    vec_is = cal_idx.is_trading_days(chosen)
    scalar_is = np.array([is_trading_day(d) for d in chosen], dtype=bool)
    assert np.array_equal(vec_is, scalar_is)

    for method in ("forward", "backward", "nearest"):
        vec_aligned = cal_idx.align_to_trading_days(chosen, method=method)
        scalar_aligned = pd.DatetimeIndex([align_to_trading_day(d, method=method) for d in chosen])
        assert vec_aligned.equals(scalar_aligned)

    starts = chosen[:60]
    ends = chosen[60:]
    for inc in ("both", "left", "right", "neither"):
        vec_cnt = cal_idx.trading_days_between_batch(starts, ends, inclusive=inc)
        scalar_cnt = np.array(
            [trading_days_between(a, b, inclusive=inc) for a, b in zip(starts, ends)],
            dtype=np.int64,
        )
        assert np.array_equal(vec_cnt, scalar_cnt)

    assert cal_idx.get_next_trading_days(chosen[:20], n_days=2).equals(
        pd.DatetimeIndex([get_next_trading_day(d, n_days=2) for d in chosen[:20]])
    )
    assert cal_idx.get_previous_trading_days(chosen[:20], n_days=2).equals(
        pd.DatetimeIndex([get_previous_trading_day(d, n_days=2) for d in chosen[:20]])
    )

    # Exchange mismatch between standalone function and calendar_index raises ValueError
    with pytest.raises(ValueError):
        is_trading_day("2024-01-02", exchange="LSE", calendar_index=cal_idx)


def test_trading_calendar_index_edge_cases_and_duplicate_from_trading_days():
    # Duplicate / unsorted / tz-aware DatetimeIndex handled cleanly in from_trading_days
    raw = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-05", tz="UTC"),
            pd.Timestamp("2024-01-02", tz="UTC"),
            pd.Timestamp("2024-01-05", tz="UTC"),
            pd.Timestamp("2024-01-03", tz="UTC"),
        ]
    )
    idx = TradingCalendarIndex.from_trading_days(raw, exchange="NYSE")
    assert list(idx.trading_days) == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-05"),
    ]
    assert idx.is_trading_day("2024-01-05") is True
    assert idx.trading_days_between("2024-01-02", "2024-01-05", inclusive="both") == 3

    # Boundary IndexError checks on index
    with pytest.raises(IndexError):
        idx.get_previous_trading_day("2024-01-02")
    with pytest.raises(IndexError):
        idx.get_next_trading_day("2024-01-05")
    with pytest.raises(IndexError):
        idx.align_to_trading_day("2024-01-01", method="backward")
    with pytest.raises(IndexError):
        idx.align_to_trading_day("2024-01-06", method="forward")

    # Empty index and empty batch inputs
    empty_idx = TradingCalendarIndex("2024-02-01", "2024-01-01", exchange="NYSE")
    assert len(empty_idx) == 0
    assert empty_idx.is_trading_day("2024-01-02") is False
    assert empty_idx.trading_days_between("2024-01-01", "2024-01-10") == 0
    assert empty_idx.is_trading_days([]).size == 0
    assert empty_idx.trading_days_between_batch([], []).size == 0
    assert len(empty_idx.align_to_trading_days([])) == 0
    assert len(empty_idx.get_next_trading_days([])) == 0
    assert len(empty_idx.get_previous_trading_days([])) == 0

    # Batch with NaT or mismatched lengths raises ValueError
    with pytest.raises(ValueError):
        idx.is_trading_days([pd.Timestamp("2024-01-02"), pd.NaT])
    with pytest.raises(ValueError):
        idx.trading_days_between_batch(["2024-01-02"], ["2024-01-03", "2024-01-04"])


def test_available_exchanges_contains_nyse():
    exchanges = get_available_exchanges()
    assert "NYSE" in exchanges


def test_review_regressions_tz_series_nearest_bounds_overflow_and_adhoc():
    # 1. tz-aware pd.Series must work across all batch methods (no TypeError on DatetimeProperties)
    cal_idx = TradingCalendarIndex("2024-01-01", "2024-01-31", exchange="NYSE")
    tz_series = pd.Series(pd.date_range("2024-01-01", periods=6, freq="D", tz="America/New_York"))
    assert np.array_equal(
        cal_idx.is_trading_days(tz_series),
        np.array([False, True, True, True, True, False]),
    )
    assert cal_idx.trading_days_between_batch(tz_series, tz_series, inclusive="both").tolist() == [
        0, 1, 1, 1, 1, 0,
    ]
    aligned_s = cal_idx.align_to_trading_days(tz_series, method="forward")
    assert aligned_s.equals(
        pd.DatetimeIndex(
            [
                pd.Timestamp("2024-01-02"),
                pd.Timestamp("2024-01-02"),
                pd.Timestamp("2024-01-03"),
                pd.Timestamp("2024-01-04"),
                pd.Timestamp("2024-01-05"),
                pd.Timestamp("2024-01-08"),
            ]
        )
    )
    assert cal_idx.get_next_trading_days(tz_series.iloc[:3], n_days=1).equals(
        pd.DatetimeIndex([pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")])
    )
    assert cal_idx.get_previous_trading_days(tz_series.iloc[2:5], n_days=1).equals(
        pd.DatetimeIndex([pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")])
    )

    # 2. align_to_trading_day(method="nearest") at lower and upper calendar boundaries
    assert align_to_trading_day("1900-01-01", method="nearest") == pd.Timestamp("1900-01-02")
    assert align_to_trading_day("2261-12-31", method="nearest") == pd.Timestamp("2261-12-31")
    # Non-trading weekend date strictly beyond _MAX_CALENDAR_DATE resolves to last trading day <= _MAX_CALENDAR_DATE
    assert align_to_trading_day("2262-01-04", method="nearest") == pd.Timestamp("2261-12-31")

    # 3. Extreme n_days / near-boundary dates must raise IndexError (never OutOfBoundsTimedelta/Datetime)
    with pytest.raises(IndexError):
        get_next_trading_day("2024-01-01", n_days=100_000)
    with pytest.raises(IndexError):
        get_previous_trading_day("2024-01-01", n_days=100_000)
    with pytest.raises(IndexError):
        get_next_trading_day("2255-01-01", n_days=3000)
    with pytest.raises(IndexError):
        get_previous_trading_day("1920-01-01", n_days=8000)
    with pytest.raises(IndexError):
        get_next_trading_day("2261-12-31", n_days=1)
    with pytest.raises(IndexError):
        get_previous_trading_day("1900-01-01", n_days=1)

    # 4. _get_exchange_rules must not evaluate truthiness of a DatetimeIndex/ndarray adhoc_sessions
    nyse_cbd = mcal.get_calendar("NYSE").holidays()
    cu._get_exchange_rules.cache_clear()
    fake_cal = type(
        "_FakeCalWithDatetimeIndexAdhoc",
        (),
        {
            "holidays": lambda self: nyse_cbd,
            "adhoc_sessions": pd.DatetimeIndex(["2024-01-01"]),
        },
    )()
    orig_get_cal = cu.mcal.get_calendar
    try:
        cu.mcal.get_calendar = lambda name: fake_cal
        rules = cu._get_exchange_rules("_FAKE_IDX_ADHOC")
        assert rules.adhoc_sessions is not None
        assert list(rules.adhoc_sessions) == [pd.Timestamp("2024-01-01")]
    finally:
        cu.mcal.get_calendar = orig_get_cal
        cu._get_exchange_rules.cache_clear()


def test_review_regression_ns_unit_timestamps_and_large_span_no_overflow():
    # unit="ns" timestamps far from 1970-01-01 must never raise OutOfBoundsTimedelta
    ts_1950 = TradingCalendarIndex.from_trading_days(["1950-01-02"]).trading_days[0]
    assert ts_1950 == pd.Timestamp("1950-01-02")
    assert get_next_trading_day(ts_1950, n_days=1) == pd.Timestamp("1950-01-03")
    assert get_previous_trading_day(ts_1950, n_days=1) == pd.Timestamp("1949-12-31")
    assert align_to_trading_day(ts_1950, method="forward") == pd.Timestamp("1950-01-03")
    assert align_to_trading_day(ts_1950, method="backward") == pd.Timestamp("1949-12-31")
    assert align_to_trading_day(ts_1950, method="nearest") == pd.Timestamp("1950-01-03")

    ts_lo_ns = pd.Timestamp("1900-01-01").as_unit("ns")
    assert align_to_trading_day(ts_lo_ns, method="forward") == pd.Timestamp("1900-01-02")
    assert align_to_trading_day(ts_lo_ns, method="nearest") == pd.Timestamp("1900-01-02")
    with pytest.raises(IndexError):
        get_previous_trading_day(ts_lo_ns, n_days=1)

    ts_hi_ns = pd.Timestamp("2261-12-31").as_unit("ns")
    assert get_previous_trading_day(ts_hi_ns, n_days=1) == pd.Timestamp("2261-12-30")
    assert align_to_trading_day(ts_hi_ns, method="backward") == pd.Timestamp("2261-12-31")
    assert align_to_trading_day(ts_hi_ns, method="nearest") == pd.Timestamp("2261-12-31")
    with pytest.raises(IndexError):
        get_next_trading_day(ts_hi_ns, n_days=1)

    # Span > 106,751 days (int64 ns Timedelta limit): 110,010-day initial span & exhaustion
    full_cal = get_trading_calendar("1900-01-02", "2261-12-31", exchange="NYSE")
    next_55k = get_next_trading_day("1900-01-01", n_days=55_000)
    assert next_55k == full_cal[54_999]
    assert next_55k == pd.Timestamp("2109-10-11")
    prev_55k = get_previous_trading_day("2261-12-31", n_days=55_000)
    assert prev_55k == get_trading_calendar("1900-01-01", "2261-12-30", exchange="NYSE")[-55_000]
    assert prev_55k == pd.Timestamp("2045-04-19")

    # Exhausting calendar span with ns-unit input raises IndexError cleanly
    ts_2024_ns = pd.Timestamp("2024-01-01").as_unit("ns")
    with pytest.raises(IndexError):
        get_next_trading_day(ts_2024_ns, n_days=100_000)
    with pytest.raises(IndexError):
        get_previous_trading_day(ts_2024_ns, n_days=100_000)


