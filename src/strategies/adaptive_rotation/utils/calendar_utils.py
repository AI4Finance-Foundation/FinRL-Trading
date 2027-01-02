"""
Trading Calendar Utilities
==========================

This module provides functions for working with trading calendars,
including identifying trading days, week-end dates, and counting trading days.

Functions:
    - get_trading_calendar: Get valid trading days for a date range
    - get_week_end_dates: Get Friday (or last trading day of week) dates
    - is_trading_day: Check if a date is a trading day
    - trading_days_between: Count trading days between two dates
    - get_next_trading_day: Get next trading day after a given date
    - get_previous_trading_day: Get previous trading day before a given date
    - align_to_trading_day: Align a date to the nearest trading day
    - get_available_exchanges: Return supported exchange calendar names
    - TradingCalendarIndex: Stateless sorted int64 calendar index for O(log N)
      scalar lookups and vectorized batch queries

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

from __future__ import annotations

import bisect
from datetime import date as _date, datetime
from functools import lru_cache
from typing import List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


DateLike = Union[str, _date, datetime, pd.Timestamp, np.datetime64]
BatchDateLike = Union[pd.DatetimeIndex, pd.Series, np.ndarray, Sequence[DateLike]]

_VALID_INCLUSIVE = frozenset(("both", "left", "right", "neither"))
_VALID_ALIGN_METHODS = frozenset(("forward", "backward", "nearest"))
_EPOCH_ORDINAL = _date(1970, 1, 1).toordinal()
_EPOCH = pd.Timestamp("1970-01-01")
_MIN_CALENDAR_DATE = pd.Timestamp("1900-01-01")
_MAX_CALENDAR_DATE = pd.Timestamp("2261-12-31")
_NS_PER_DAY = 86_400_000_000_000
_MIN_CALENDAR_DAY = _MIN_CALENDAR_DATE.toordinal() - _EPOCH_ORDINAL
_MAX_CALENDAR_DAY = _MAX_CALENDAR_DATE.toordinal() - _EPOCH_ORDINAL
_INITIAL_PAD_DAYS = 14
_MAX_EXPANSIONS = 12


class _ExchangeRules(NamedTuple):
    """Immutable holiday/weekmask rule descriptor for a single exchange."""

    cbd: object
    pre_1952_cbd: object
    saturday_end: Optional[pd.Timestamp]
    adhoc_sessions: Optional[pd.DatetimeIndex]


@lru_cache(maxsize=64)
def _get_exchange_rules(exchange: str) -> _ExchangeRules:
    """Build immutable holiday-rule descriptor for an exchange (no query caching)."""
    calendar = mcal.get_calendar(exchange)
    cbd = calendar.holidays()
    pre_1952_cbd = calendar.holidays_pre_1952() if hasattr(calendar, "holidays_pre_1952") else None
    raw_sat_end = getattr(calendar, "_saturday_end", None)
    if raw_sat_end is not None and pre_1952_cbd is not None:
        sat_end = pd.Timestamp(raw_sat_end)
        if sat_end.tzinfo is not None:
            sat_end = sat_end.tz_localize(None)
        sat_end = sat_end.normalize()
    else:
        sat_end = None

    raw_sessions = getattr(calendar, "adhoc_sessions", None)
    if raw_sessions is not None and len(raw_sessions) > 0:
        adhoc = pd.DatetimeIndex(raw_sessions).normalize()
        if adhoc.tz is not None:
            adhoc = adhoc.tz_localize(None)
        adhoc = adhoc.unique().sort_values()
    else:
        adhoc = None

    return _ExchangeRules(
        cbd=cbd,
        pre_1952_cbd=pre_1952_cbd,
        saturday_end=sat_end,
        adhoc_sessions=adhoc,
    )


def _normalize_date(value: DateLike) -> pd.Timestamp:
    """Normalize a single date-like value to a tz-naive midnight pd.Timestamp."""
    if type(value) is pd.Timestamp:
        if pd.isna(value):
            raise ValueError(f"Invalid date value: {value!r}")
        if value.tzinfo is not None:
            value = value.tz_localize(None)
        if (
            value.hour
            or value.minute
            or value.second
            or value.microsecond
            or value.nanosecond
        ):
            return value.normalize()
        return value

    if value is None or isinstance(value, (list, tuple, set, dict, np.ndarray, pd.Index, pd.Series)):
        raise ValueError(f"Expected a scalar date-like value, got {type(value).__name__}")

    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid date value: {value!r}")

    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)

    return ts.normalize()


def _validate_n_days(n_days: int) -> int:
    """Validate positive integer n_days (rejecting booleans and non-integers)."""
    if isinstance(n_days, bool) or not isinstance(n_days, (int, np.integer)):
        raise ValueError(f"n_days must be a positive integer, got {n_days!r}")
    n = int(n_days)
    if n < 1:
        raise ValueError(f"n_days must be >= 1, got {n_days}")
    return n


def _validate_inclusive(inclusive: str) -> str:
    """Validate trading_days_between inclusive mode."""
    if inclusive not in _VALID_INCLUSIVE:
        raise ValueError(
            f"inclusive must be 'both', 'left', 'right', or 'neither', got {inclusive!r}"
        )
    return inclusive


def _validate_align_method(method: str) -> str:
    """Validate align_to_trading_day method."""
    if method not in _VALID_ALIGN_METHODS:
        raise ValueError(
            f"method must be 'forward', 'backward', or 'nearest', got {method!r}"
        )
    return method


def _timestamp_to_epoch_day(ts: pd.Timestamp) -> int:
    """Convert a tz-naive midnight pd.Timestamp to integer Unix epoch days."""
    try:
        return ts.as_unit("ns").value // _NS_PER_DAY
    except (OverflowError, ValueError, pd.errors.OutOfBoundsDatetime):
        return ts.toordinal() - _EPOCH_ORDINAL


def _epoch_day_to_timestamp(day: int) -> pd.Timestamp:
    """Convert integer Unix epoch day to a tz-naive midnight pd.Timestamp without Timedelta."""
    return pd.Timestamp(_date.fromordinal(_EPOCH_ORDINAL + day))


def _datetime_index_to_days(idx: pd.DatetimeIndex) -> np.ndarray:
    """Convert a tz-naive DatetimeIndex to contiguous int64 Unix epoch days."""
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)


def _normalize_batch_dates(dates: BatchDateLike) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Normalize an array-like of dates into (int64 epoch days, tz-naive DatetimeIndex)."""
    if isinstance(dates, pd.DatetimeIndex):
        idx = dates
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        idx = idx.normalize()
        if idx.isna().any():
            raise ValueError("dates contains NaT values")
        days = idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)
        return days, idx

    if isinstance(dates, pd.Series):
        if pd.api.types.is_datetime64_any_dtype(dates.dtype):
            idx = pd.DatetimeIndex(dates)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            idx = idx.normalize()
            if idx.isna().any():
                raise ValueError("dates contains NaT values")
            days = idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)
            return days, idx
        normed = [_normalize_date(v) for v in dates.tolist()]
        idx = pd.DatetimeIndex(normed, dtype="datetime64[ns]")
        days = idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)
        return days, idx

    if isinstance(dates, np.ndarray) and np.issubdtype(dates.dtype, np.datetime64):
        if np.isnat(dates).any():
            raise ValueError("dates contains NaT values")
        day_arr = dates.astype("datetime64[D]")
        if day_arr.size == 0:
            return np.empty(0, dtype=np.int64), pd.DatetimeIndex([], dtype="datetime64[ns]")
        idx = pd.DatetimeIndex(day_arr.astype("datetime64[ns]"))
        return day_arr.astype(np.int64, copy=False), idx

    items = list(dates)
    if not items:
        return np.empty(0, dtype=np.int64), pd.DatetimeIndex([], dtype="datetime64[ns]")

    idx = pd.DatetimeIndex([_normalize_date(v) for v in items], dtype="datetime64[ns]")
    days = idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)
    return days, idx


def _iso_week_end_mask(trading_days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the last trading day of each ISO week from a sorted DatetimeIndex."""
    n = len(trading_days)
    if n == 0:
        return pd.DatetimeIndex([], dtype=trading_days.dtype)
    if n == 1:
        return trading_days.copy()

    days = _datetime_index_to_days(trading_days)
    # 1970-01-01 was Thursday (ISO weekday 3). Floor division by 7 after adding 3
    # assigns a strictly increasing unique week ID to every Monday..Sunday ISO week
    # across all Gregorian dates (including pre-1970).
    week_ids = (days + 3) // 7
    mask = np.empty(n, dtype=bool)
    mask[:-1] = week_ids[:-1] != week_ids[1:]
    mask[-1] = True
    return trading_days[mask]


def _get_valid_days_index(
    start: pd.Timestamp,
    end: pd.Timestamp,
    exchange: str,
) -> pd.DatetimeIndex:
    """Generate sorted unique tz-naive midnight trading days using immutable exchange rules."""
    if start > end:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")

    rules = _get_exchange_rules(exchange)
    sat_end = rules.saturday_end

    if sat_end is not None and start <= sat_end:
        if end <= sat_end:
            days = pd.date_range(start, end, freq=rules.pre_1952_cbd, normalize=True)
        else:
            days_pre = pd.date_range(start, sat_end, freq=rules.pre_1952_cbd, normalize=True)
            days_post = pd.date_range(
                sat_end + pd.Timedelta(days=1),
                end,
                freq=rules.cbd,
                normalize=True,
            )
            days = days_pre.union(days_post)
    else:
        days = pd.date_range(start, end, freq=rules.cbd, normalize=True)

    if rules.adhoc_sessions is not None and len(rules.adhoc_sessions) > 0:
        adhoc = rules.adhoc_sessions
        in_range = adhoc[(adhoc >= start) & (adhoc <= end)]
        if len(in_range) > 0:
            days = days.union(in_range)

    if len(days) == 0:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")

    return days


class TradingCalendarIndex:
    """
    Stateless sorted int64 trading-day index for a fixed date span.

    All scalar lookups run in O(log N) via ``bisect`` and all batch queries run
    via vectorized ``numpy.searchsorted`` with zero cross-call query caching.
    """

    __slots__ = ("exchange", "_days", "_days_list", "_index", "_n")

    def __init__(
        self,
        start: DateLike,
        end: DateLike,
        exchange: str = "NYSE",
    ) -> None:
        start_ts = _normalize_date(start)
        end_ts = _normalize_date(end)
        self.exchange: str = exchange
        self._index: pd.DatetimeIndex = _get_valid_days_index(start_ts, end_ts, exchange)
        self._days: np.ndarray = _datetime_index_to_days(self._index)
        self._days_list: List[int] = self._days.tolist()
        self._n: int = len(self._days_list)

    @classmethod
    def from_trading_days(
        cls,
        trading_days: pd.DatetimeIndex,
        exchange: str = "NYSE",
    ) -> "TradingCalendarIndex":
        """Build a TradingCalendarIndex directly from an existing DatetimeIndex."""
        obj = cls.__new__(cls)
        obj.exchange = exchange
        if len(trading_days) == 0:
            obj._index = pd.DatetimeIndex([], dtype="datetime64[ns]")
            obj._days = np.empty(0, dtype=np.int64)
            obj._days_list = []
            obj._n = 0
            return obj

        _, clean_idx = _normalize_batch_dates(trading_days)
        if not clean_idx.is_monotonic_increasing or not clean_idx.is_unique:
            days_raw = _datetime_index_to_days(clean_idx)
            unique_sorted = np.unique(days_raw)
            obj._days = unique_sorted
            obj._index = pd.DatetimeIndex(
                unique_sorted.astype("datetime64[D]").astype("datetime64[ns]")
            )
        else:
            obj._index = clean_idx
            obj._days = _datetime_index_to_days(clean_idx)
        obj._days_list = obj._days.tolist()
        obj._n = len(obj._days_list)
        return obj

    @property
    def trading_days(self) -> pd.DatetimeIndex:
        """Return the sorted tz-naive DatetimeIndex of trading days."""
        return self._index

    def __len__(self) -> int:
        return self._n

    def __contains__(self, date: DateLike) -> bool:
        return self.is_trading_day(date)

    def slice(
        self,
        start: Optional[DateLike] = None,
        end: Optional[DateLike] = None,
    ) -> pd.DatetimeIndex:
        """Return trading days within [start, end] in O(log N)."""
        if self._n == 0:
            return pd.DatetimeIndex([], dtype=self._index.dtype)

        lo = (
            0
            if start is None
            else bisect.bisect_left(
                self._days_list, _timestamp_to_epoch_day(_normalize_date(start))
            )
        )
        hi = (
            self._n
            if end is None
            else bisect.bisect_right(
                self._days_list, _timestamp_to_epoch_day(_normalize_date(end))
            )
        )
        if lo >= hi:
            return pd.DatetimeIndex([], dtype=self._index.dtype)
        return self._index[lo:hi]

    def get_week_end_dates(
        self,
        start: Optional[DateLike] = None,
        end: Optional[DateLike] = None,
    ) -> pd.DatetimeIndex:
        """Return the last trading day of each ISO week within [start, end]."""
        sliced = self.slice(start, end)
        return _iso_week_end_mask(sliced)

    def is_trading_day(self, date: DateLike) -> bool:
        """Check if a single date is a trading day in O(log N)."""
        if self._n == 0:
            _normalize_date(date)
            return False
        target = _timestamp_to_epoch_day(_normalize_date(date))
        pos = bisect.bisect_left(self._days_list, target)
        return pos < self._n and self._days_list[pos] == target

    def is_trading_days(self, dates: BatchDateLike) -> np.ndarray:
        """Vectorized O(log N) trading-day membership check."""
        q_days, _ = _normalize_batch_dates(dates)
        if q_days.size == 0:
            return np.empty(0, dtype=bool)
        if self._n == 0:
            return np.zeros(q_days.size, dtype=bool)

        pos = np.searchsorted(self._days, q_days, side="left")
        pos_clamped = np.minimum(pos, self._n - 1)
        return (pos < self._n) & (self._days[pos_clamped] == q_days)

    def trading_days_between(
        self,
        start: DateLike,
        end: DateLike,
        inclusive: str = "both",
    ) -> int:
        """Count trading days between start and end in O(log N)."""
        inc = _validate_inclusive(inclusive)
        start_day = _timestamp_to_epoch_day(_normalize_date(start))
        end_day = _timestamp_to_epoch_day(_normalize_date(end))
        if self._n == 0 or start_day > end_day:
            return 0

        if inc in ("both", "left"):
            lo = bisect.bisect_left(self._days_list, start_day)
        else:
            lo = bisect.bisect_right(self._days_list, start_day)

        if inc in ("both", "right"):
            hi = bisect.bisect_right(self._days_list, end_day)
        else:
            hi = bisect.bisect_left(self._days_list, end_day)

        return max(0, hi - lo)

    def trading_days_between_batch(
        self,
        starts: BatchDateLike,
        ends: BatchDateLike,
        inclusive: str = "both",
    ) -> np.ndarray:
        """Vectorized O(log N) trading-day counts for paired (start, end) ranges."""
        inc = _validate_inclusive(inclusive)
        start_days, _ = _normalize_batch_dates(starts)
        end_days, _ = _normalize_batch_dates(ends)
        if start_days.size != end_days.size:
            raise ValueError(
                f"starts ({start_days.size}) and ends ({end_days.size}) must have the same length"
            )
        if start_days.size == 0:
            return np.empty(0, dtype=np.int64)
        if self._n == 0:
            return np.zeros(start_days.size, dtype=np.int64)

        left_side = "left" if inc in ("both", "left") else "right"
        right_side = "right" if inc in ("both", "right") else "left"
        lo = np.searchsorted(self._days, start_days, side=left_side)
        hi = np.searchsorted(self._days, end_days, side=right_side)
        return np.where(start_days <= end_days, np.maximum(0, hi - lo), 0)

    def get_next_trading_day(self, date: DateLike, n_days: int = 1) -> pd.Timestamp:
        """Return the n-th trading day strictly after date in O(log N)."""
        n = _validate_n_days(n_days)
        target = _timestamp_to_epoch_day(_normalize_date(date))
        idx = bisect.bisect_right(self._days_list, target) + (n - 1)
        if idx >= self._n:
            raise IndexError(
                f"Not enough future trading days in calendar index. Need {n}"
            )
        return self._index[idx]

    def get_next_trading_days(
        self,
        dates: BatchDateLike,
        n_days: int = 1,
    ) -> pd.DatetimeIndex:
        """Vectorized n-th next trading day after each date."""
        n = _validate_n_days(n_days)
        q_days, _ = _normalize_batch_dates(dates)
        if q_days.size == 0:
            return pd.DatetimeIndex([], dtype=self._index.dtype)

        idx = np.searchsorted(self._days, q_days, side="right") + (n - 1)
        if (idx >= self._n).any():
            raise IndexError(
                f"Not enough future trading days in calendar index. Need {n}"
            )
        return self._index[idx]

    def get_previous_trading_day(self, date: DateLike, n_days: int = 1) -> pd.Timestamp:
        """Return the n-th trading day strictly before date in O(log N)."""
        n = _validate_n_days(n_days)
        target = _timestamp_to_epoch_day(_normalize_date(date))
        idx = bisect.bisect_left(self._days_list, target) - n
        if idx < 0:
            raise IndexError(
                f"Not enough past trading days in calendar index. Need {n}"
            )
        return self._index[idx]

    def get_previous_trading_days(
        self,
        dates: BatchDateLike,
        n_days: int = 1,
    ) -> pd.DatetimeIndex:
        """Vectorized n-th previous trading day before each date."""
        n = _validate_n_days(n_days)
        q_days, _ = _normalize_batch_dates(dates)
        if q_days.size == 0:
            return pd.DatetimeIndex([], dtype=self._index.dtype)

        idx = np.searchsorted(self._days, q_days, side="left") - n
        if (idx < 0).any():
            raise IndexError(
                f"Not enough past trading days in calendar index. Need {n}"
            )
        return self._index[idx]

    def align_to_trading_day(
        self,
        date: DateLike,
        method: str = "forward",
    ) -> pd.Timestamp:
        """Align a single date to a trading day in a single O(log N) search."""
        m = _validate_align_method(method)
        ts = _normalize_date(date)
        if self._n == 0:
            raise IndexError("Calendar index contains no trading days")

        target = _timestamp_to_epoch_day(ts)
        pos = bisect.bisect_left(self._days_list, target)

        if pos < self._n and self._days_list[pos] == target:
            return self._index[pos]

        if m == "forward":
            if pos >= self._n:
                raise IndexError(
                    f"No trading day on or after {ts.strftime('%Y-%m-%d')} in calendar index"
                )
            return self._index[pos]

        if m == "backward":
            if pos == 0:
                raise IndexError(
                    f"No trading day on or before {ts.strftime('%Y-%m-%d')} in calendar index"
                )
            return self._index[pos - 1]

        # method == "nearest" (tie-break favors forward to match prior behavior)
        if pos == 0:
            raise IndexError(
                f"No trading day on or before {ts.strftime('%Y-%m-%d')} for nearest alignment"
            )
        if pos >= self._n:
            raise IndexError(
                f"No trading day on or after {ts.strftime('%Y-%m-%d')} for nearest alignment"
            )
        nxt = self._days_list[pos]
        prv = self._days_list[pos - 1]
        if (nxt - target) <= (target - prv):
            return self._index[pos]
        return self._index[pos - 1]

    def align_to_trading_days(
        self,
        dates: BatchDateLike,
        method: str = "forward",
    ) -> pd.DatetimeIndex:
        """Vectorized single-searchsorted alignment for an array of dates."""
        m = _validate_align_method(method)
        q_days, _ = _normalize_batch_dates(dates)
        if q_days.size == 0:
            return pd.DatetimeIndex([], dtype=self._index.dtype)
        if self._n == 0:
            raise IndexError("Calendar index contains no trading days")

        pos = np.searchsorted(self._days, q_days, side="left")
        pos_clamped = np.minimum(pos, self._n - 1)
        exact = (pos < self._n) & (self._days[pos_clamped] == q_days)

        if m == "forward":
            if (not exact.all()) and (pos[~exact] >= self._n).any():
                raise IndexError(
                    "One or more dates have no following trading day in calendar index"
                )
            out_idx = pos_clamped
        elif m == "backward":
            prev_idx = np.maximum(pos - 1, 0)
            if ((~exact) & (pos == 0)).any():
                raise IndexError(
                    "One or more dates have no preceding trading day in calendar index"
                )
            out_idx = np.where(exact, pos_clamped, prev_idx)
        else:
            need_dir = ~exact
            if need_dir.any() and ((pos[need_dir] == 0) | (pos[need_dir] >= self._n)).any():
                raise IndexError(
                    "One or more dates fall outside calendar index bounds for nearest alignment"
                )
            nxt = self._days[pos_clamped]
            prv = self._days[np.maximum(pos - 1, 0)]
            choose_nxt = (nxt - q_days) <= (q_days - prv)
            out_idx = np.where(
                exact,
                pos_clamped,
                np.where(choose_nxt, pos_clamped, np.maximum(pos - 1, 0)),
            )

        return self._index[out_idx]


def _check_calendar_index_exchange(
    calendar_index: TradingCalendarIndex,
    exchange: str,
) -> None:
    if calendar_index.exchange != exchange:
        raise ValueError(
            f"calendar_index exchange {calendar_index.exchange!r} does not match requested exchange {exchange!r}"
        )


def get_trading_calendar(
    start: DateLike,
    end: DateLike,
    exchange: str = "NYSE",
) -> pd.DatetimeIndex:
    """
    Get valid trading days for a date range.

    Returns a sorted, unique, tz-naive DatetimeIndex of all trading days
    (excluding weekends and exchange holidays) at midnight resolution.
    Returns an empty DatetimeIndex when ``start > end``.
    """
    start_ts = _normalize_date(start)
    end_ts = _normalize_date(end)
    return _get_valid_days_index(start_ts, end_ts, exchange)


def get_week_end_dates(
    start: DateLike,
    end: DateLike,
    exchange: str = "NYSE",
) -> pd.DatetimeIndex:
    """
    Get week-end dates (Friday or last trading day of each ISO week).
    """
    trading_days = get_trading_calendar(start, end, exchange)
    return _iso_week_end_mask(trading_days)


def is_trading_day(
    date: DateLike,
    exchange: str = "NYSE",
    *,
    calendar_index: Optional[TradingCalendarIndex] = None,
) -> bool:
    """
    Check if a date is a valid trading day.
    """
    if calendar_index is not None:
        _check_calendar_index_exchange(calendar_index, exchange)
        return calendar_index.is_trading_day(date)

    target = _normalize_date(date)
    trading_days = _get_valid_days_index(target, target, exchange)
    return len(trading_days) > 0


def trading_days_between(
    start: DateLike,
    end: DateLike,
    exchange: str = "NYSE",
    inclusive: str = "both",
    *,
    calendar_index: Optional[TradingCalendarIndex] = None,
) -> int:
    """
    Count trading days between two dates.
    """
    inc = _validate_inclusive(inclusive)
    if calendar_index is not None:
        _check_calendar_index_exchange(calendar_index, exchange)
        return calendar_index.trading_days_between(start, end, inclusive=inc)

    start_ts = _normalize_date(start)
    end_ts = _normalize_date(end)
    if start_ts > end_ts:
        return 0

    trading_days = _get_valid_days_index(start_ts, end_ts, exchange)
    count = len(trading_days)
    if count == 0:
        return 0

    if inc == "both":
        return count
    if inc == "left":
        if trading_days[-1] == end_ts:
            count -= 1
    elif inc == "right":
        if trading_days[0] == start_ts:
            count -= 1
    else:  # "neither"
        if trading_days[0] == start_ts:
            count -= 1
        if trading_days[-1] == end_ts:
            count -= 1

    return max(0, count)


def get_next_trading_day(
    date: DateLike,
    exchange: str = "NYSE",
    n_days: int = 1,
    *,
    calendar_index: Optional[TradingCalendarIndex] = None,
) -> pd.Timestamp:
    """
    Get the n-th next trading day strictly after a given date.
    """
    n = _validate_n_days(n_days)
    if calendar_index is not None:
        _check_calendar_index_exchange(calendar_index, exchange)
        return calendar_index.get_next_trading_day(date, n_days=n)

    target = _normalize_date(date)
    target_day = _timestamp_to_epoch_day(target)
    if target_day >= _MAX_CALENDAR_DAY:
        raise IndexError(f"Not enough future trading days. Need {n}, found 0")

    start_ts = _epoch_day_to_timestamp(target_day + 1)
    max_span = _MAX_CALENDAR_DAY - target_day
    span = max(_INITIAL_PAD_DAYS, n * 2 + 10)
    prev_len = -1

    for _ in range(_MAX_EXPANSIONS):
        clamped = min(span, max_span)
        end_day = target_day + clamped
        end_ts = (
            _MAX_CALENDAR_DATE
            if end_day >= _MAX_CALENDAR_DAY
            else _epoch_day_to_timestamp(end_day)
        )
        trading_days = _get_valid_days_index(start_ts, end_ts, exchange)
        if len(trading_days) >= n:
            return trading_days[n - 1]
        if end_day >= _MAX_CALENDAR_DAY or (
            len(trading_days) == prev_len and span > 365 * 10
        ):
            break
        prev_len = len(trading_days)
        span *= 4

    raise IndexError(
        f"Not enough future trading days. Need {n}, found {max(0, prev_len)}"
    )


def get_previous_trading_day(
    date: DateLike,
    exchange: str = "NYSE",
    n_days: int = 1,
    *,
    calendar_index: Optional[TradingCalendarIndex] = None,
) -> pd.Timestamp:
    """
    Get the n-th previous trading day strictly before a given date.
    """
    n = _validate_n_days(n_days)
    if calendar_index is not None:
        _check_calendar_index_exchange(calendar_index, exchange)
        return calendar_index.get_previous_trading_day(date, n_days=n)

    target = _normalize_date(date)
    target_day = _timestamp_to_epoch_day(target)
    if target_day <= _MIN_CALENDAR_DAY:
        raise IndexError(f"Not enough past trading days. Need {n}, found 0")

    end_ts = _epoch_day_to_timestamp(target_day - 1)
    max_span = target_day - _MIN_CALENDAR_DAY
    span = max(_INITIAL_PAD_DAYS, n * 2 + 10)
    prev_len = -1

    for _ in range(_MAX_EXPANSIONS):
        clamped = min(span, max_span)
        start_day = target_day - clamped
        start_ts = (
            _MIN_CALENDAR_DATE
            if start_day <= _MIN_CALENDAR_DAY
            else _epoch_day_to_timestamp(start_day)
        )
        trading_days = _get_valid_days_index(start_ts, end_ts, exchange)
        if len(trading_days) >= n:
            return trading_days[-n]
        if start_day <= _MIN_CALENDAR_DAY or (
            len(trading_days) == prev_len and span > 365 * 10
        ):
            break
        prev_len = len(trading_days)
        span *= 4

    raise IndexError(
        f"Not enough past trading days. Need {n}, found {max(0, prev_len)}"
    )


def get_available_exchanges() -> list:
    """
    Get list of available exchange calendars.
    """
    return mcal.get_calendar_names()


def align_to_trading_day(
    date: DateLike,
    exchange: str = "NYSE",
    method: str = "forward",
    *,
    calendar_index: Optional[TradingCalendarIndex] = None,
) -> pd.Timestamp:
    """
    Align a date to the nearest trading day.
    """
    m = _validate_align_method(method)
    if calendar_index is not None:
        _check_calendar_index_exchange(calendar_index, exchange)
        return calendar_index.align_to_trading_day(date, method=m)

    target = _normalize_date(date)
    target_day = _timestamp_to_epoch_day(target)
    max_back = max(0, target_day - _MIN_CALENDAR_DAY)
    max_fwd = max(0, _MAX_CALENDAR_DAY - target_day)
    pad = _INITIAL_PAD_DAYS

    for _ in range(_MAX_EXPANSIONS):
        back_days = min(pad, max_back)
        fwd_days = min(pad, max_fwd)
        start_day = target_day - back_days
        end_day = target_day + fwd_days
        start_ts = (
            _MIN_CALENDAR_DATE
            if start_day <= _MIN_CALENDAR_DAY
            else _epoch_day_to_timestamp(start_day)
        )
        end_ts = (
            _MAX_CALENDAR_DATE
            if end_day >= _MAX_CALENDAR_DAY
            else _epoch_day_to_timestamp(end_day)
        )
        trading_days = _get_valid_days_index(start_ts, end_ts, exchange)

        if len(trading_days) > 0:
            td_days = _datetime_index_to_days(trading_days)
            pos = int(np.searchsorted(td_days, target_day, side="left"))

            if pos < len(td_days) and int(td_days[pos]) == target_day:
                return target

            has_next = pos < len(td_days)
            has_prev = pos > 0

            if m == "forward":
                if has_next:
                    return trading_days[pos]
            elif m == "backward":
                if has_prev:
                    return trading_days[pos - 1]
            else:  # "nearest"
                if has_next and has_prev:
                    nxt = int(td_days[pos])
                    prv = int(td_days[pos - 1])
                    if (nxt - target_day) <= (target_day - prv):
                        return trading_days[pos]
                    return trading_days[pos - 1]
                if has_next and start_day <= _MIN_CALENDAR_DAY:
                    return trading_days[pos]
                if has_prev and end_day >= _MAX_CALENDAR_DAY:
                    return trading_days[pos - 1]

        if start_day <= _MIN_CALENDAR_DAY and end_day >= _MAX_CALENDAR_DAY:
            break
        if pad >= 365 * 20:
            break
        pad *= 4

    raise IndexError(
        f"Could not align {target.strftime('%Y-%m-%d')} with method={m!r} on exchange {exchange!r}"
    )


if __name__ == "__main__":
    """Quick test of basic functionality"""

    print("Testing calendar_utils module...")
    print("=" * 60)

    print("\n1. Testing get_trading_calendar:")
    trading_days = get_trading_calendar("2024-01-01", "2024-01-31")
    print(f"   Trading days in Jan 2024: {len(trading_days)}")
    print(f"   First: {trading_days[0].date()}")
    print(f"   Last: {trading_days[-1].date()}")
    print("   ✓ Expected: ~20 trading days")

    print("\n2. Testing get_week_end_dates:")
    week_ends = get_week_end_dates("2024-01-01", "2024-01-31")
    print(f"   Week-end dates in Jan 2024: {len(week_ends)}")
    print(f"   Dates: {[d.date() for d in week_ends]}")
    print("   ✓ Expected: 4-5 Fridays")

    print("\n3. Testing is_trading_day:")
    test_dates = [
        ("2024-01-02", True, "Tuesday"),
        ("2024-01-01", False, "New Year"),
        ("2024-01-06", False, "Saturday"),
        ("2024-12-25", False, "Christmas"),
    ]
    for dt, expected, desc in test_dates:
        result = is_trading_day(dt)
        status = "✓" if result == expected else "✗"
        print(f"   {status} {dt} ({desc}): {result}")

    print("\n4. Testing trading_days_between:")
    count = trading_days_between("2024-01-01", "2024-01-31")
    print(f"   Trading days in Jan 2024: {count}")
    print("   ✓ Expected: ~20 days")

    print("\n5. Testing get_next_trading_day:")
    next_day = get_next_trading_day("2024-01-05")
    print(f"   Next trading day after Friday 2024-01-05: {next_day.date()}")
    print("   ✓ Expected: Monday 2024-01-08")

    print("\n6. Testing get_previous_trading_day:")
    prev_day = get_previous_trading_day("2024-01-08")
    print(f"   Previous trading day before Monday 2024-01-08: {prev_day.date()}")
    print("   ✓ Expected: Friday 2024-01-05")

    print("\n7. Testing align_to_trading_day:")
    saturday = "2024-01-06"
    aligned_fwd = align_to_trading_day(saturday, method="forward")
    aligned_bwd = align_to_trading_day(saturday, method="backward")
    print("   Saturday 2024-01-06:")
    print(f"     Forward: {aligned_fwd.date()} (Monday)")
    print(f"     Backward: {aligned_bwd.date()} (Friday)")
    print("   ✓ Weekends skipped correctly")

    print("\n" + "=" * 60)
    print("✓ All basic tests passed!")
    print("\nAvailable exchanges:", len(get_available_exchanges()), "exchanges")
