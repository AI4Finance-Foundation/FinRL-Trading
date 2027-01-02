"""
Trading Calendar Module
=======================

Provides functions to get trading days and check if dates are trading days.
Uses pandas_market_calendars or exchange_calendars if available, with fallback to basic logic.
"""

from datetime import date, datetime, timezone
from functools import lru_cache
import logging
from typing import Iterable, List, Optional, Set, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DateLike = Union[str, date, datetime, pd.Timestamp]

_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_XCALS_EXCHANGE_MAP = {
    'NYSE': 'XNYS',
    'NASDAQ': 'XNAS',
    'AMEX': 'XNYS',
    'LSE': 'XLON',
    'JPX': 'XTKS',
}
_EXCHANGE_TZ_MAP = {
    'NYSE': 'America/New_York',
    'NASDAQ': 'America/New_York',
    'AMEX': 'America/New_York',
    'LSE': 'Europe/London',
    'JPX': 'Asia/Tokyo',
    'CME_EQUITY': 'America/Chicago',
    'XNYS': 'America/New_York',
    'XNAS': 'America/New_York',
    'XLON': 'Europe/London',
    'XTKS': 'Asia/Tokyo',
}

mcal = None
xcals = None
_calendar_lib: Optional[str] = None
_nyse_calendar = None

try:
    import pandas_market_calendars as _mcal_mod

    mcal = _mcal_mod
    _nyse_calendar = mcal.get_calendar('NYSE')
    _calendar_lib = 'pandas_market_calendars'
    logger.info("Using pandas_market_calendars for trading calendar")
except ImportError:
    try:
        import exchange_calendars as _xcals_mod

        xcals = _xcals_mod
        _calendar_lib = 'exchange_calendars'
        _nyse_calendar = xcals.get_calendar('XNYS')
        logger.info("Using exchange_calendars for trading calendar")
    except ImportError:
        logger.warning("Neither pandas_market_calendars nor exchange_calendars found. Using basic calendar logic.")
        logger.warning("Install with: pip install pandas-market-calendars  OR  pip install exchange-calendars")


def _to_zoneinfo(tz_val) -> Optional[ZoneInfo]:
    if tz_val is None:
        return None
    if isinstance(tz_val, ZoneInfo):
        return tz_val
    if isinstance(tz_val, str):
        try:
            return ZoneInfo(tz_val)
        except Exception:
            return None
    zone_attr = getattr(tz_val, 'zone', None)
    if isinstance(zone_attr, str):
        try:
            return ZoneInfo(zone_attr)
        except Exception:
            return None
    key_attr = getattr(tz_val, 'key', None)
    if isinstance(key_attr, str):
        try:
            return ZoneInfo(key_attr)
        except Exception:
            return None
    return None


@lru_cache(maxsize=64)
def _get_calendar_cached(exchange: str):
    global mcal, xcals
    if _calendar_lib == 'pandas_market_calendars':
        if mcal is None:
            import pandas_market_calendars as _mcal_mod

            mcal = _mcal_mod
        return mcal.get_calendar(exchange)
    if _calendar_lib == 'exchange_calendars':
        if xcals is None:
            import exchange_calendars as _xcals_mod

            xcals = _xcals_mod
        code = _XCALS_EXCHANGE_MAP.get(exchange.upper(), exchange)
        return xcals.get_calendar(code)
    return None


@lru_cache(maxsize=64)
def _get_exchange_timezone(exchange: str) -> ZoneInfo:
    if _calendar_lib == 'pandas_market_calendars':
        try:
            cal = _get_calendar_cached(exchange)
            zi = _to_zoneinfo(getattr(cal, 'tz', None))
            if zi is not None:
                return zi
        except Exception:
            pass
    tz_name = _EXCHANGE_TZ_MAP.get(exchange.upper(), 'America/New_York')
    return ZoneInfo(tz_name)


def _parse_single_date(value: DateLike) -> date:
    """Parse a date-like scalar into a ``datetime.date``, raising ``ValueError`` on invalid/NaT input."""
    t = type(value)
    if t is date:
        return value
    if t is str:
        s = value.strip()
        if len(s) == 10 and s[4] == '-' and s[7] == '-':
            return date.fromisoformat(s)
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            raise ValueError(f"Invalid date: {value!r}")
        if ts.tzinfo is not None:
            ts = ts.tz_convert('UTC').tz_localize(None)
        return date(ts.year, ts.month, ts.day)
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError(f"Invalid date: {value!r}")
        ts = value.tz_convert('UTC').tz_localize(None) if value.tzinfo is not None else value
        return date(ts.year, ts.month, ts.day)
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value.date()
    if isinstance(value, date):
        return value
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid date: {value!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return date(ts.year, ts.month, ts.day)


def _format_date(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def _epoch_day_to_iso(day_int: int) -> str:
    d = date.fromordinal(_EPOCH_ORDINAL + day_int)
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def _epoch_days_to_iso_tuple(epoch_days: np.ndarray) -> Tuple[str, ...]:
    ords = (epoch_days + _EPOCH_ORDINAL).tolist()
    return tuple(f"{d.year:04d}-{d.month:02d}-{d.day:02d}" for d in map(date.fromordinal, ords))


def _normalize_date_range_bounds(start_date: DateLike, end_date: DateLike) -> Tuple[str, str]:
    return _format_date(_parse_single_date(start_date)), _format_date(_parse_single_date(end_date))


def _parse_dates_to_epoch_days(dates: Iterable[DateLike]) -> np.ndarray:
    """Vectorized conversion of a sequence of date-like values to int64 Unix epoch days."""
    if isinstance(dates, (pd.Series, pd.Index, np.ndarray)):
        raw = dates
        if len(raw) == 0:
            return np.empty(0, dtype=np.int64)
        if raw.dtype.kind in ('U', 'S') or raw.dtype == object:
            try:
                d64 = np.asarray(raw, dtype='datetime64[D]')
                if not np.isnat(d64).any():
                    return d64.view('int64')
            except (ValueError, TypeError):
                pass
        try:
            dt_idx = pd.DatetimeIndex(pd.to_datetime(raw, format='%Y-%m-%d'))
        except (ValueError, TypeError):
            dt_idx = None
            for kwargs in ({}, {'format': 'mixed'}, {'format': 'mixed', 'utc': True}, {'utc': True}):
                try:
                    dt_idx = pd.DatetimeIndex(pd.to_datetime(raw, **kwargs))
                    break
                except (ValueError, TypeError):
                    continue
            if dt_idx is None:
                raise ValueError(f"Unable to parse dates: {raw!r}")
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_convert('UTC').tz_localize(None)
        d64 = dt_idx.to_numpy(dtype='datetime64[D]', copy=False)
        if np.isnat(d64).any():
            raise ValueError("Invalid or NaT date in dates")
        return d64.view('int64')

    date_list = dates if isinstance(dates, (list, tuple)) else list(dates)
    if not date_list:
        return np.empty(0, dtype=np.int64)

    # Fast path for homogeneous ISO YYYY-MM-DD string lists
    if all(type(x) is str and len(x) == 10 and x[4] == '-' and x[7] == '-' for x in date_list):
        try:
            d64 = np.array(date_list, dtype='datetime64[D]')
            if not np.isnat(d64).any():
                return d64.view('int64')
        except (ValueError, TypeError):
            pass

    # General path: handles mixed strings, date/datetime/Timestamp objects, and validates all entries
    ordinals = np.empty(len(date_list), dtype=np.int64)
    epoch_ord = _EPOCH_ORDINAL
    for i, item in enumerate(date_list):
        ordinals[i] = _parse_single_date(item).toordinal() - epoch_ord
    return ordinals


@lru_cache(maxsize=256)
def _cached_trading_days_index(exchange: str, start_str: str, end_str: str) -> pd.DatetimeIndex:
    if start_str > end_str:
        return pd.DatetimeIndex([], dtype='datetime64[ns]')

    if _calendar_lib == 'pandas_market_calendars':
        cal = _get_calendar_cached(exchange)
        days = cal.valid_days(start_date=start_str, end_date=end_str, tz=None)
        if getattr(days, 'tz', None) is not None:
            days = days.tz_convert('UTC').tz_localize(None)
        return days.normalize()

    if _calendar_lib == 'exchange_calendars':
        cal = _get_calendar_cached(exchange)
        sessions = cal.sessions_in_range(start_str, end_str)
        if getattr(sessions, 'tz', None) is not None:
            sessions = sessions.tz_convert('UTC').tz_localize(None)
        return sessions.normalize()

    return pd.bdate_range(start_str, end_str)


@lru_cache(maxsize=512)
def _cached_trading_days(exchange: str, start_date: str, end_date: str) -> tuple:
    start_str, end_str = _normalize_date_range_bounds(start_date, end_date)
    idx = _cached_trading_days_index(exchange, start_str, end_str)
    if idx.empty:
        return ()
    days_arr = idx.to_numpy(dtype='datetime64[D]').astype(np.int64, copy=False)
    return _epoch_days_to_iso_tuple(days_arr)


def get_trading_days(start_date: DateLike, end_date: DateLike, exchange: str = 'NYSE') -> pd.DatetimeIndex:
    """
    Get trading days between start_date and end_date.

    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        exchange: Exchange name (default: NYSE)

    Returns:
        DatetimeIndex of trading days
    """
    start_str, end_str = _normalize_date_range_bounds(start_date, end_date)
    return _cached_trading_days_index(exchange, start_str, end_str)


def is_trading_day(check_date: DateLike, exchange: str = 'NYSE') -> bool:
    """
    Check if a date is a trading day.

    Args:
        check_date: Date to check (YYYY-MM-DD)
        exchange: Exchange name (default: NYSE)

    Returns:
        True if it's a trading day, False otherwise
    """
    norm_str = _format_date(_parse_single_date(check_date))
    if _calendar_lib == 'pandas_market_calendars':
        cal = _get_calendar_cached(exchange)
        return not cal.valid_days(start_date=norm_str, end_date=norm_str, tz=None).empty
    return norm_str in get_trading_days_set(norm_str, norm_str, exchange)


def get_trading_days_set(start_date: DateLike, end_date: DateLike, exchange: str = 'NYSE') -> Set[str]:
    """
    Get a set of trading days (as strings) between start_date and end_date.
    Useful for fast membership testing.

    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        exchange: Exchange name (default: NYSE)

    Returns:
        Set of trading days in YYYY-MM-DD format
    """
    start_str, end_str = _normalize_date_range_bounds(start_date, end_date)
    return set(_cached_trading_days(exchange, start_str, end_str))


def filter_trading_days(dates: Iterable[DateLike], exchange: str = 'NYSE') -> List[str]:
    """
    Filter a list of dates to only include trading days.

    Args:
        dates: List of dates (YYYY-MM-DD or date-like)
        exchange: Exchange name (default: NYSE)

    Returns:
        List of trading-day dates in YYYY-MM-DD format (preserving input order)
    """
    if dates is None:
        return []

    date_list = dates if isinstance(dates, (list, tuple)) else list(dates)
    n = len(date_list)
    if n == 0:
        return []

    # Fast path for clean 10-char ISO YYYY-MM-DD string lists
    all_iso10 = all(type(d) is str and len(d) == 10 and d[4] == '-' and d[7] == '-' for d in date_list)
    if all_iso10:
        try:
            d64 = np.array(date_list, dtype='datetime64[D]')
            if not np.isnat(d64).any():
                days_arr = d64.view('int64')
                min_day = int(days_arr.min())
                max_day = int(days_arr.max())
                span_days = max_day - min_day

                # For sparse wide spans (e.g. a handful of dates across decades), check unique dates directly
                if span_days > 3652 and span_days > 32 * n:
                    unique_strs = set(date_list)
                    valid_strs = {s for s in unique_strs if is_trading_day(s, exchange)}
                    return [d for d in date_list if d in valid_strs]

                tdays_idx = _cached_trading_days_index(
                    exchange, _epoch_day_to_iso(min_day), _epoch_day_to_iso(max_day)
                )
                if tdays_idx.empty:
                    return []
                if n >= 32:
                    tdays_arr = tdays_idx.to_numpy(dtype='datetime64[D]').view('int64')
                    mask = np.isin(days_arr, tdays_arr)
                    return [date_list[i] for i in np.flatnonzero(mask).tolist()]
                tdays_set = set(_cached_trading_days(
                    exchange, _epoch_day_to_iso(min_day), _epoch_day_to_iso(max_day)
                ))
                return [d for d in date_list if d in tdays_set]
        except (ValueError, TypeError):
            pass

    # General path for mixed formats / date / Timestamp objects
    norm_dates = [_format_date(_parse_single_date(d)) for d in date_list]
    unique_ords = {d: date.fromisoformat(d).toordinal() for d in set(norm_dates)}
    min_ord = min(unique_ords.values())
    max_ord = max(unique_ords.values())
    span_days = max_ord - min_ord

    if span_days > 3652 and span_days > 32 * len(unique_ords):
        valid_set = {s for s in unique_ords if is_trading_day(s, exchange)}
    else:
        valid_set = get_trading_days_set(
            _epoch_day_to_iso(min_ord - _EPOCH_ORDINAL),
            _epoch_day_to_iso(max_ord - _EPOCH_ORDINAL),
            exchange,
        )
    return [d for d in norm_dates if d in valid_set]


def get_missing_trading_days(existing_dates: Iterable[DateLike], start_date: DateLike, end_date: DateLike,
                             exchange: str = 'NYSE') -> List[str]:
    """
    Get missing trading days from a list of existing dates.

    If end_date is today or later (in the exchange's timezone), adjust end_date to the latest date
    for which there is already price data (i.e., the latest in existing_dates <= end_date).

    Args:
        existing_dates: Iterable of existing dates (YYYY-MM-DD, timestamps, or date objects)
        start_date: Start date of range (YYYY-MM-DD)
        end_date: End date of range (YYYY-MM-DD)
        exchange: Exchange name (default: NYSE)

    Returns:
        Sorted list of missing trading days in YYYY-MM-DD format
    """
    start_str, end_str = _normalize_date_range_bounds(start_date, end_date)
    existing_list = existing_dates if isinstance(existing_dates, (list, tuple)) else list(existing_dates)

    exchange_tz = _get_exchange_timezone(exchange)
    now_exchange = datetime.now(exchange_tz).date()
    end_date_dt = date.fromisoformat(end_str)

    existing_set: Set[str] = set()
    if existing_list:
        if all(type(x) is str and len(x) == 10 and x[4] == '-' and x[7] == '-' for x in existing_list):
            try:
                d64 = np.array(existing_list, dtype='datetime64[D]')
                if not np.isnat(d64).any():
                    existing_set = set(existing_list)
            except (ValueError, TypeError):
                pass
        if not existing_set:
            for item in existing_list:
                if item is None or (isinstance(item, float) and np.isnan(item)) or pd.isna(item):
                    continue
                existing_set.add(_format_date(_parse_single_date(item)))

    # If end_date is today or later in exchange timezone, cap end_date at latest existing date <= end_date
    if end_date_dt >= now_exchange and existing_set:
        latest_existing = max((d for d in existing_set if d <= end_str), default=None)
        if latest_existing is not None:
            end_str = latest_existing

    if start_str > end_str:
        return []

    # _cached_trading_days returns trading days in ascending chronological order
    all_trading_days = _cached_trading_days(exchange, start_str, end_str)
    if not all_trading_days:
        return []
    if not existing_set:
        return list(all_trading_days)
    return [d for d in all_trading_days if d not in existing_set]


def consolidate_date_ranges(dates: Iterable[DateLike]) -> List[Tuple[str, str]]:
    """
    Consolidate a sequence of dates into continuous inclusive (start_date, end_date) ranges.

    Handles unsorted inputs, duplicate dates, and mixed date/string/Timestamp formats.

    Args:
        dates: Sequence of dates (YYYY-MM-DD or date-like)

    Returns:
        List of (start_date, end_date) tuples in YYYY-MM-DD format
    """
    if dates is None:
        return []

    epoch_days = _parse_dates_to_epoch_days(dates)
    if epoch_days.size == 0:
        return []

    unique_days = np.unique(epoch_days)
    if unique_days.size == 1:
        iso = _epoch_day_to_iso(int(unique_days[0]))
        return [(iso, iso)]

    breaks = np.flatnonzero(np.diff(unique_days) > 1) + 1
    n_ranges = breaks.size + 1
    starts = np.empty(n_ranges, dtype=np.int64)
    ends = np.empty(n_ranges, dtype=np.int64)
    starts[0] = unique_days[0]
    starts[1:] = unique_days[breaks]
    ends[:-1] = unique_days[breaks - 1]
    ends[-1] = unique_days[-1]

    epoch_ord = _EPOCH_ORDINAL
    fromordinal = date.fromordinal
    return [
        (f"{s.year:04d}-{s.month:02d}-{s.day:02d}", f"{e.year:04d}-{e.month:02d}-{e.day:02d}")
        for s, e in zip(
            map(fromordinal, (starts + epoch_ord).tolist()),
            map(fromordinal, (ends + epoch_ord).tolist()),
        )
    ]


if __name__ == "__main__":
    # Test the trading calendar
    logging.basicConfig(level=logging.INFO)

    print("=" * 70)
    print("Trading Calendar Test")
    print("=" * 70)

    # Test get_trading_days
    print("\nTest 1: Get trading days for January 2024")
    trading_days = get_trading_days('2024-01-01', '2024-01-31')
    print(f"Trading days count: {len(trading_days)}")
    print(f"First 5 days: {trading_days[:5].strftime('%Y-%m-%d').tolist()}")
    print(f"Last 5 days: {trading_days[-5:].strftime('%Y-%m-%d').tolist()}")

    # Test is_trading_day
    print("\nTest 2: Check specific dates")
    test_dates = [
        '2024-01-01',  # New Year (holiday)
        '2024-01-02',  # Tuesday
        '2024-01-06',  # Saturday
        '2024-01-08',  # Monday
    ]
    for d in test_dates:
        is_trading = is_trading_day(d)
        weekday = pd.to_datetime(d).strftime('%A')
        print(f"  {d} ({weekday}): {'? Trading day' if is_trading else '? Non-trading day'}")

    # Test get_missing_trading_days
    print("\nTest 3: Find missing trading days")
    existing = ['2024-01-02', '2024-01-03', '2024-01-08', '2024-01-09']
    missing = get_missing_trading_days(existing, '2024-01-02', '2024-01-10')
    print(f"Existing dates: {existing}")
    print(f"Missing trading days: {missing}")

    # Test consolidate_date_ranges
    print("\nTest 4: Consolidate date ranges")
    dates_to_consolidate = ['2024-01-04', '2024-01-05', '2024-01-08', '2024-01-09', '2024-01-10']
    ranges = consolidate_date_ranges(dates_to_consolidate)
    print(f"Dates: {dates_to_consolidate}")
    print(f"Consolidated ranges: {ranges}")
