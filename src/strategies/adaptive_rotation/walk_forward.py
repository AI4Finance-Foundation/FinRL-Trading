"""
Walk-Forward Analysis Framework
================================

This module provides the core walk-forward testing infrastructure for backtesting.
Ensures strict point-in-time data slicing to prevent lookahead bias.

Key Principles:
- Each decision point only sees data BEFORE or ON that decision date
- Pre-indexed O(log T) binary-search window slicing without full-history copies
- Timezone-, unit-, and duplicate-safe date boundary handling
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as _date
from datetime import datetime
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .config_loader import AdaptiveRotationConfig
from .data_preprocessor import DataPreprocessor
from .utils.calendar_utils import get_week_end_dates

DateInput = Union[str, _date, datetime, pd.Timestamp, np.datetime64]
_REAL_SCALARS = (int, float, np.floating, np.integer)
_INT_SCALARS = (int, np.integer)


# ============================================================================
# Validation, Timestamp & Pre-Indexing Helpers
# ============================================================================

def _coerce_int(value: Any, name: str, min_value: Optional[int] = 0) -> int:
    """Convert a non-bool integer scalar (optionally >= min_value) to int."""
    t = type(value)
    if t is int:
        ival = value
    elif isinstance(value, _INT_SCALARS) and not isinstance(value, (bool, np.bool_)):
        ival = int(value)
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return ival


def _coerce_real_scalar(value: Any, name: str) -> float:
    """Convert a finite non-bool real scalar to float."""
    t = type(value)
    if t is float:
        val = value
    elif t is int:
        val = float(value)
    elif isinstance(value, _REAL_SCALARS) and not isinstance(value, (bool, np.bool_)):
        val = float(value)
    else:
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _coerce_positive_real(value: Any, name: str) -> float:
    """Convert a strictly positive finite non-bool real scalar to float."""
    val = _coerce_real_scalar(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return val


def _validate_timestamp(value: DateInput, name: str = "date") -> pd.Timestamp:
    """Validate and normalize a scalar date-like value to pd.Timestamp, preserving tzinfo."""
    t = type(value)
    if t is pd.Timestamp:
        if pd.isna(value):
            raise ValueError(f"Invalid {name}: {value!r}")
        return value

    if value is None or isinstance(value, (list, tuple, set, dict, np.ndarray, pd.Index, pd.Series)):
        raise ValueError(f"Invalid {name}: {value!r}")

    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"Invalid {name}: {value!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"Invalid {name}: {value!r}")
    return ts


def _timestamps_le(lhs: pd.Timestamp, rhs: pd.Timestamp) -> bool:
    """Compare two Timestamps <= by exact UTC instant (strip tz only if mixed)."""
    if pd.isna(lhs) or pd.isna(rhs):
        return False
    lhs_tz = lhs.tzinfo is not None
    rhs_tz = rhs.tzinfo is not None
    if lhs_tz == rhs_tz:
        return bool(lhs <= rhs)
    if lhs_tz:
        return bool(lhs.tz_localize(None) <= rhs)
    return bool(lhs <= rhs.tz_localize(None))


def _timestamps_gt(lhs: pd.Timestamp, rhs: pd.Timestamp) -> bool:
    """Compare two Timestamps > by exact UTC instant (strip tz only if mixed)."""
    if pd.isna(lhs) or pd.isna(rhs):
        return False
    lhs_tz = lhs.tzinfo is not None
    rhs_tz = rhs.tzinfo is not None
    if lhs_tz == rhs_tz:
        return bool(lhs > rhs)
    if lhs_tz:
        return bool(lhs.tz_localize(None) > rhs)
    return bool(lhs > rhs.tz_localize(None))


def _timestamps_equal(lhs: pd.Timestamp, rhs: pd.Timestamp) -> bool:
    """Compare two Timestamps == by exact UTC instant (strip tz only if mixed)."""
    if pd.isna(lhs) or pd.isna(rhs):
        return False
    lhs_tz = lhs.tzinfo is not None
    rhs_tz = rhs.tzinfo is not None
    if lhs_tz == rhs_tz:
        return bool(lhs == rhs)
    if lhs_tz:
        return bool(lhs.tz_localize(None) == rhs)
    return bool(lhs == rhs.tz_localize(None))


def _normalize_ts_for_index(ts: pd.Timestamp, index_tz: Any) -> Tuple[int, bool]:
    """Convert a validated Timestamp to (epoch_ns, use_wall_clock_fallback) matching index_tz."""
    ts_tz = ts.tzinfo is not None
    idx_has_tz = index_tz is not None
    if ts_tz and idx_has_tz:
        # Exact UTC nanoseconds across any timezone and datetime64 unit
        return int(ts.tz_convert("UTC").as_unit("ns")._value), False
    if not ts_tz and not idx_has_tz:
        return int(ts.as_unit("ns")._value), False
    # Mixed tz-aware vs tz-naive: compare wall clock consistently
    wall = ts.tz_localize(None) if ts_tz else ts
    return int(wall.as_unit("ns")._value), True


def _datetime_index_to_ns(idx: pd.Index) -> Tuple[np.ndarray, Any]:
    """Extract sorted-safe int64 nanosecond epoch (UTC if tz-aware, wall if naive) view."""
    if not isinstance(idx, pd.DatetimeIndex):
        dt_idx = pd.DatetimeIndex(pd.to_datetime(idx))
    else:
        dt_idx = idx
    tz = dt_idx.tz
    if tz is not None:
        ns = dt_idx.tz_convert("UTC").as_unit("ns").asi8
    else:
        ns = dt_idx.as_unit("ns").asi8
    return ns, tz


class _PreindexedCommonDates:
    """Per-call sorted int64 nanosecond index over common_dates for O(log T) queries."""

    __slots__ = ("dates", "ns", "tz", "is_empty", "data_start", "data_end")

    def __init__(self, common_dates: Optional[pd.DatetimeIndex]):
        if common_dates is None or len(common_dates) == 0:
            self.dates: Optional[pd.DatetimeIndex] = None
            self.ns: np.ndarray = np.empty(0, dtype=np.int64)
            self.tz: Any = None
            self.is_empty = True
            self.data_start: Optional[pd.Timestamp] = None
            self.data_end: Optional[pd.Timestamp] = None
            return

        dt_idx = (
            common_dates
            if isinstance(common_dates, pd.DatetimeIndex)
            else pd.DatetimeIndex(pd.to_datetime(common_dates))
        )
        ns, tz = _datetime_index_to_ns(dt_idx)
        if not dt_idx.is_monotonic_increasing:
            order = np.argsort(ns, kind="mergesort")
            dt_idx = dt_idx[order]
            ns = ns[order]

        self.dates = dt_idx
        self.ns = ns
        self.tz = tz
        self.is_empty = False
        self.data_start = dt_idx[0]
        self.data_end = dt_idx[-1]

    def count_le(self, target: pd.Timestamp) -> int:
        """Return number of dates <= target in O(log T)."""
        if self.is_empty:
            return 0
        target_ns, _ = _normalize_ts_for_index(target, self.tz)
        return int(np.searchsorted(self.ns, target_ns, side="right"))


class _SymbolIndexEntry:
    """Pre-indexed metadata for a single symbol's DataFrame."""

    __slots__ = ("df", "is_dt_index", "is_monotonic", "idx_ns", "idx_tz", "index_obj_id")

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.index_obj_id = id(df.index)
        idx = df.index
        if isinstance(idx, pd.DatetimeIndex) and len(idx) > 0:
            self.is_dt_index = True
            self.idx_tz = idx.tz
            self.is_monotonic = bool(idx.is_monotonic_increasing)
            if self.is_monotonic:
                if self.idx_tz is not None:
                    self.idx_ns: Optional[np.ndarray] = idx.tz_convert("UTC").as_unit("ns").asi8
                else:
                    self.idx_ns = idx.as_unit("ns").asi8
            else:
                self.idx_ns = None
        else:
            self.is_dt_index = isinstance(idx, pd.DatetimeIndex)
            self.idx_tz = getattr(idx, "tz", None)
            self.is_monotonic = False
            self.idx_ns = None

    def slice_as_of(
        self,
        target: pd.Timestamp,
        lookback_periods: Optional[int],
        target_ns: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return point-in-time slice <= target (optionally trailing lookback_periods) in O(log T + W)."""
        df = self.df
        n_rows = len(df)
        if n_rows == 0:
            return df.copy()
        if lookback_periods is not None and lookback_periods <= 0:
            return df.iloc[0:0].copy()

        if self.is_monotonic and self.idx_ns is not None:
            t_ns = target_ns if target_ns is not None else _normalize_ts_for_index(target, self.idx_tz)[0]
            pos = int(np.searchsorted(self.idx_ns, t_ns, side="right"))
            if pos == 0:
                return df.iloc[0:0].copy()
            if lookback_periods is None or lookback_periods >= pos:
                return df.iloc[:pos].copy()
            return df.iloc[pos - lookback_periods : pos].copy()

        # Non-monotonic or non-DatetimeIndex fallback: avoid copying discarded prefix
        idx = df.index
        if self.is_dt_index:
            le_mask = np.array([_timestamps_le(ts, target) for ts in idx], dtype=bool)
        else:
            le_mask = np.asarray(idx <= target, dtype=bool)

        if lookback_periods is None:
            return df.loc[le_mask].copy()

        match_pos = np.flatnonzero(le_mask)
        if match_pos.size == 0:
            return df.iloc[0:0].copy()
        if match_pos.size <= lookback_periods:
            return df.iloc[match_pos].copy()
        return df.iloc[match_pos[-lookback_periods:]].copy()

    def split_at(self, split_date: pd.Timestamp) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split DataFrame into (index <= split_date, index > split_date) with a single O(log T) probe."""
        df = self.df
        n_rows = len(df)
        if n_rows == 0:
            return df.copy(), df.copy()

        if self.is_monotonic and self.idx_ns is not None:
            split_ns, _ = _normalize_ts_for_index(split_date, self.idx_tz)
            pos = int(np.searchsorted(self.idx_ns, split_ns, side="right"))
            return df.iloc[:pos].copy(), df.iloc[pos:].copy()

        idx = df.index
        if self.is_dt_index:
            le_mask = np.array([_timestamps_le(ts, split_date) for ts in idx], dtype=bool)
        else:
            le_mask = np.asarray(idx <= split_date, dtype=bool)
        return df.loc[le_mask].copy(), df.loc[~le_mask].copy()

    def has_date_after(self, decision_date: pd.Timestamp) -> bool:
        """Return True in O(1) (monotonic) or O(T) if any date in index exceeds decision_date."""
        df = self.df
        n_rows = len(df)
        if n_rows == 0:
            return False

        if self.is_monotonic and self.idx_ns is not None:
            # Check last element directly in O(1)!
            last_ts = df.index[-1]
            return _timestamps_gt(last_ts, decision_date)

        idx = df.index
        if self.is_dt_index:
            # Check for NaT corruption or any timestamp > decision_date
            if idx.isna().any():
                return True
            return any(_timestamps_gt(ts, decision_date) for ts in idx)

        max_val = idx.max()
        if pd.isna(max_val):
            return True
        return bool(max_val > decision_date)


def _select_monthly_rebalance_dates(week_end_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Select month-end rebalance dates from weekly dates in vectorized O(W) time."""
    n = len(week_end_dates)
    if n == 0:
        return week_end_dates
    if n == 1:
        return week_end_dates

    # A weekly Friday d is the last weekly date of its month iff the next Friday (d + 7d)
    # falls in a different month (or d itself is month-end). Compute vectorized via period month!
    months = week_end_dates.month.to_numpy()
    is_last_week_of_month = np.empty(n, dtype=bool)
    is_last_week_of_month[:-1] = months[:-1] != months[1:]
    is_last_week_of_month[-1] = True
    mask = is_last_week_of_month | np.asarray(week_end_dates.is_month_end, dtype=bool)
    return week_end_dates[mask]


# ============================================================================
# Data Classes for Walk-Forward Results
# ============================================================================

@dataclass(slots=True)
class WalkForwardPeriod:
    """
    Single walk-forward period (one decision point)

    Attributes:
        decision_date: Date of decision
        train_start: Start of training window
        train_end: End of training window (= decision_date)
        test_end: End of test/validation period (next rebalance date)
        train_data: Training data (as_of decision_date)
        is_valid: Whether this period has sufficient history
        metadata: Additional metadata
    """
    decision_date: pd.Timestamp
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_end: Optional[pd.Timestamp] = None
    train_data: Optional[Dict[str, pd.DataFrame]] = None
    is_valid: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"WalkForwardPeriod(decision={self.decision_date.date()}, "
            f"train=[{self.train_start.date()} to {self.train_end.date()}], "
            f"valid={self.is_valid})"
        )


@dataclass(slots=True)
class WalkForwardResult:
    """
    Complete walk-forward analysis result

    Attributes:
        periods: List of walk-forward periods
        start_date: Start date of analysis
        end_date: End date of analysis
        total_periods: Total number of periods
        valid_periods: Number of valid periods (sufficient history)
        invalid_periods: Number of invalid periods
        config_hash: Configuration hash for validation
    """
    periods: List[WalkForwardPeriod]
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    total_periods: int
    valid_periods: int
    invalid_periods: int
    config_hash: str
    _periods_sorted: Optional[bool] = field(default=None, init=False, repr=False, compare=False)

    def __repr__(self) -> str:
        return (
            f"WalkForwardResult({self.total_periods} periods, "
            f"{self.valid_periods} valid, "
            f"dates=[{self.start_date.date()} to {self.end_date.date()}])"
        )

    def get_decision_dates(self, valid_only: bool = True) -> List[pd.Timestamp]:
        """Get list of decision dates."""
        if valid_only:
            return [p.decision_date for p in self.periods if p.is_valid]
        return [p.decision_date for p in self.periods]

    def _check_periods_sorted(self) -> bool:
        """Lazily verify whether periods are sorted by decision_date."""
        if self._periods_sorted is None:
            n = len(self.periods)
            sorted_ok = True
            for i in range(1, n):
                if _timestamps_gt(self.periods[i - 1].decision_date, self.periods[i].decision_date):
                    sorted_ok = False
                    break
            self._periods_sorted = sorted_ok
        return self._periods_sorted

    def get_period_by_date(self, date: DateInput) -> Optional[WalkForwardPeriod]:
        """Get period for a specific decision date using O(log P) search on sorted periods."""
        if not self.periods or date is None:
            return None
        try:
            target = _validate_timestamp(date, "date")
        except ValueError:
            return None

        if self._check_periods_sorted():
            lo = 0
            hi = len(self.periods) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                mid_dt = self.periods[mid].decision_date
                if _timestamps_equal(mid_dt, target):
                    return self.periods[mid]
                if _timestamps_le(mid_dt, target):
                    lo = mid + 1
                else:
                    hi = mid - 1
            return None

        for period in self.periods:
            if _timestamps_equal(period.decision_date, target):
                return period
        return None

    def summary(self) -> str:
        """Generate summary string."""
        valid_pct = (self.valid_periods / self.total_periods * 100.0) if self.total_periods > 0 else 0.0
        lines = [
            "Walk-Forward Analysis Summary",
            "=" * 50,
            f"Start Date: {self.start_date.date()}",
            f"End Date: {self.end_date.date()}",
            f"Total Periods: {self.total_periods}",
            f"Valid Periods: {self.valid_periods} ({valid_pct:.1f}%)",
            f"Invalid Periods: {self.invalid_periods}",
            f"Config Hash: {self.config_hash[:16]}...",
        ]

        if self.valid_periods > 0:
            first_valid = next(p for p in self.periods if p.is_valid)
            lines.extend(
                [
                    "",
                    "First Valid Period:",
                    f"  Decision Date: {first_valid.decision_date.date()}",
                    f"  Training Window: {first_valid.train_start.date()} to {first_valid.train_end.date()}",
                    f"  Training Periods: {(first_valid.train_end - first_valid.train_start).days // 7} weeks",
                ]
            )

        return "\n".join(lines)


# ============================================================================
# Walk-Forward Generator
# ============================================================================

class WalkForwardAnalyzer:
    """
    Walk-forward analysis framework.

    Handles systematic iteration through historical data with strict
    point-in-time data slicing and O(log T) pre-indexed window lookup.
    """

    def __init__(
        self,
        config: AdaptiveRotationConfig,
        preprocessor: Optional[DataPreprocessor] = None,
    ):
        """
        Initialize walk-forward analyzer.

        Args:
            config: Strategy configuration
            preprocessor: Optional data preprocessor (will create if None)
        """
        self.config = config
        self.preprocessor = preprocessor

        if self.preprocessor is None:
            self.preprocessor = DataPreprocessor(config)

    def _has_custom_get_data_as_of(self) -> bool:
        """Detect overridden or mocked preprocessor.get_data_as_of implementations."""
        pp = self.preprocessor
        if pp is None:
            return True
        if "get_data_as_of" in getattr(pp, "__dict__", {}):
            return True
        return getattr(type(pp), "get_data_as_of", None) is not DataPreprocessor.get_data_as_of

    def _build_symbol_entries(self, weekly_data: Dict[str, pd.DataFrame]) -> Dict[str, _SymbolIndexEntry]:
        """Build per-symbol O(log T) index descriptors without caching across calls."""
        return {symbol: _SymbolIndexEntry(df) for symbol, df in weekly_data.items()}

    def generate_periods(
        self,
        start_date: Union[str, pd.Timestamp],
        end_date: Union[str, pd.Timestamp],
        min_train_periods: Optional[int] = None,
        window_type: str = "expanding",
        rolling_window_size: Optional[int] = None,
        rebalance_frequency: str = "weekly",
        verbose: bool = True,
    ) -> WalkForwardResult:
        """
        Generate walk-forward periods with upfront parameter validation and O(P log T) indexing.

        Args:
            start_date: Start date (YYYY-MM-DD or Timestamp)
            end_date: End date (YYYY-MM-DD or Timestamp)
            min_train_periods: Minimum training periods required
                (defaults to config.history.minimum_history_weeks)
            window_type: "expanding" or "rolling"
            rolling_window_size: Size of rolling window (required if window_type="rolling")
            rebalance_frequency: Rebalancing frequency ("weekly", "monthly")
            verbose: Print progress messages

        Returns:
            WalkForwardResult object

        Raises:
            ValueError: If invalid parameters
        """
        # Validate ALL parameters upfront BEFORE expensive data loading
        if window_type not in ("expanding", "rolling"):
            raise ValueError(f"Invalid window_type: {window_type}")
        if rebalance_frequency not in ("weekly", "monthly"):
            raise ValueError(f"Invalid rebalance_frequency: {rebalance_frequency}")

        validated_rolling: Optional[int] = None
        if window_type == "rolling":
            if rolling_window_size is None:
                raise ValueError("rolling_window_size required for rolling window")
            validated_rolling = _coerce_int(rolling_window_size, "rolling_window_size", min_value=1)

        if min_train_periods is None:
            min_train = _coerce_int(
                self.config.history.minimum_history_weeks,
                "min_train_periods",
                min_value=0,
            )
        else:
            min_train = _coerce_int(min_train_periods, "min_train_periods", min_value=0)

        start_ts = _validate_timestamp(start_date, "start_date")
        end_ts = _validate_timestamp(end_date, "end_date")

        # Ensure data is loaded
        if self.preprocessor.weekly_data is None:
            if verbose:
                print("[WalkForward] Loading data...")
            self.preprocessor.load_and_prepare()

        start_str = start_ts.strftime("%Y-%m-%d")
        end_str = end_ts.strftime("%Y-%m-%d")

        # Get rebalance dates
        if rebalance_frequency == "weekly":
            rebalance_dates = get_week_end_dates(start_str, end_str)
        else:
            all_weeks = get_week_end_dates(start_str, end_str)
            rebalance_dates = _select_monthly_rebalance_dates(all_weeks)

        if verbose:
            print(f"[WalkForward] Generating {len(rebalance_dates)} periods")
            print(f"[WalkForward] Window type: {window_type}")
            print(f"[WalkForward] Min train periods: {min_train}")

        # Build O(log T) pre-indexed view of common_dates once
        common_idx = _PreindexedCommonDates(self.preprocessor.common_dates)
        if common_idx.is_empty or len(rebalance_dates) == 0:
            result = WalkForwardResult(
                periods=[],
                start_date=start_ts,
                end_date=end_ts,
                total_periods=0,
                valid_periods=0,
                invalid_periods=0,
                config_hash=self.config.compute_config_hash(),
            )
            if verbose:
                print("[WalkForward] Generated 0 periods")
            return result

        data_start = common_idx.data_start
        data_end = common_idx.data_end
        assert data_start is not None and data_end is not None

        periods: List[WalkForwardPeriod] = []
        n_reb = len(rebalance_dates)
        valid_count = 0

        for i in range(n_reb):
            decision_date = rebalance_dates[i]

            # Skip if decision_date is before data availability
            if _timestamps_le(decision_date, data_start) and not _timestamps_equal(decision_date, data_start):
                continue

            # Stop once past data end
            if _timestamps_gt(decision_date, data_end):
                break

            # Single O(log T) lookup serves BOTH available_periods AND rolling train_start
            available_periods = common_idx.count_le(decision_date)

            if window_type == "expanding":
                train_start = data_start
            else:
                assert validated_rolling is not None
                if available_periods >= validated_rolling:
                    train_start = common_idx.dates[available_periods - validated_rolling]
                elif available_periods > 0:
                    train_start = common_idx.dates[0]
                else:
                    train_start = decision_date

            train_end = decision_date
            test_end = rebalance_dates[i + 1] if i + 1 < n_reb else None
            is_valid = available_periods >= min_train
            if is_valid:
                valid_count += 1

            periods.append(
                WalkForwardPeriod(
                    decision_date=decision_date,
                    train_start=train_start,
                    train_end=train_end,
                    test_end=test_end,
                    is_valid=is_valid,
                    metadata={
                        "available_periods": available_periods,
                        "min_required_periods": min_train,
                        "window_type": window_type,
                        "rolling_window_size": validated_rolling,
                    },
                )
            )

        result = WalkForwardResult(
            periods=periods,
            start_date=start_ts,
            end_date=end_ts,
            total_periods=len(periods),
            valid_periods=valid_count,
            invalid_periods=len(periods) - valid_count,
            config_hash=self.config.compute_config_hash(),
        )
        result._periods_sorted = True

        if verbose:
            print(f"[WalkForward] Generated {result.total_periods} periods")
            print(f"[WalkForward] Valid: {result.valid_periods}, Invalid: {result.invalid_periods}")

        return result

    def load_period_data(
        self,
        period: WalkForwardPeriod,
        lookback_periods: Optional[int] = None,
        symbol_entries: Optional[Dict[str, _SymbolIndexEntry]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Load training data for a specific period using O(log T) positional slicing.

        Args:
            period: WalkForwardPeriod object
            lookback_periods: Optional lookback limit
                (defaults to rolling_window_size from period.metadata or all data up to decision_date)
            symbol_entries: Optional pre-built per-symbol index descriptors from ``_build_symbol_entries``

        Returns:
            Dict mapping symbol -> DataFrame (training data)
        """
        if period is None:
            raise ValueError("period must be a WalkForwardPeriod, got None")
        decision_ts = _validate_timestamp(period.decision_date, "period.decision_date")
        if not period.is_valid:
            raise ValueError(f"Period {decision_ts} is not valid (insufficient history)")

        effective_lookback = lookback_periods
        if effective_lookback is None and period.metadata:
            effective_lookback = period.metadata.get("rolling_window_size")

        validated_lookback: Optional[int] = None
        if effective_lookback is not None:
            validated_lookback = _coerce_int(effective_lookback, "lookback_periods", min_value=None)

        # Delegate cleanly when preprocessor overrides or mocks get_data_as_of
        if symbol_entries is None and self._has_custom_get_data_as_of():
            return self.preprocessor.get_data_as_of(
                as_of_date=decision_ts,
                lookback_periods=validated_lookback,
            )

        weekly_data = self.preprocessor.weekly_data
        if weekly_data is None:
            raise RuntimeError("Data not loaded. Call load_and_prepare() first.")

        entries = symbol_entries if symbol_entries is not None else self._build_symbol_entries(weekly_data)
        ns_cache: Dict[Any, int] = {}
        train_data: Dict[str, pd.DataFrame] = {}
        for symbol, entry in entries.items():
            if entry.is_monotonic and entry.idx_ns is not None:
                tz_key = entry.idx_tz
                t_ns = ns_cache.get(tz_key)
                if t_ns is None:
                    t_ns = _normalize_ts_for_index(decision_ts, tz_key)[0]
                    ns_cache[tz_key] = t_ns
                train_data[symbol] = entry.slice_as_of(decision_ts, validated_lookback, target_ns=t_ns)
            else:
                train_data[symbol] = entry.slice_as_of(decision_ts, validated_lookback)
        return train_data

    def run_backtest(
        self,
        start_date: Union[str, pd.Timestamp],
        end_date: Union[str, pd.Timestamp],
        strategy_func: Callable[[WalkForwardPeriod, Dict[str, pd.DataFrame]], Any],
        min_train_periods: Optional[int] = None,
        window_type: str = "expanding",
        rolling_window_size: Optional[int] = None,
        rebalance_frequency: str = "weekly",
        verbose: bool = True,
    ) -> Tuple[WalkForwardResult, List[Any]]:
        """
        Run full walk-forward backtest with pre-indexed O(log T + W) point-in-time slicing.

        Args:
            start_date: Start date
            end_date: End date
            strategy_func: Strategy function that takes (period, data) and returns result
            min_train_periods: Minimum training periods
            window_type: "expanding" or "rolling"
            rolling_window_size: Size of rolling window
            rebalance_frequency: Rebalancing frequency
            verbose: Print progress

        Returns:
            (walk_forward_result, strategy_results)
        """
        result = self.generate_periods(
            start_date=start_date,
            end_date=end_date,
            min_train_periods=min_train_periods,
            window_type=window_type,
            rolling_window_size=rolling_window_size,
            rebalance_frequency=rebalance_frequency,
            verbose=verbose,
        )

        use_preindexed = not self._has_custom_get_data_as_of() and self.preprocessor.weekly_data is not None
        symbol_entries = self._build_symbol_entries(self.preprocessor.weekly_data) if use_preindexed else None

        strategy_results: List[Any] = []
        n_periods = len(result.periods)

        for i, period in enumerate(result.periods):
            if not period.is_valid:
                strategy_results.append(None)
                continue

            if verbose and i % 10 == 0:
                print(f"[WalkForward] Processing period {i + 1}/{n_periods}: {period.decision_date.date()}")

            train_data = self.load_period_data(period, symbol_entries=symbol_entries)

            try:
                strategy_result = strategy_func(period, train_data)
                strategy_results.append(strategy_result)
            except Exception as e:
                if verbose:
                    print(f"[WalkForward] Error in period {period.decision_date.date()}: {e}")
                strategy_results.append(None)

        if verbose:
            valid_results = sum(1 for r in strategy_results if r is not None)
            print(f"[WalkForward] Completed: {valid_results}/{result.valid_periods} successful")

        return result, strategy_results


# ============================================================================
# Utility Functions & Out-of-Sample Evaluation
# ============================================================================

def get_train_test_split(
    data: Dict[str, pd.DataFrame],
    split_date: DateInput,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Split data into train and test sets at a specific date using O(log T) binary search.

    Args:
        data: Dict mapping symbol -> DataFrame
        split_date: Date to split at (train includes split_date, test strictly after)

    Returns:
        (train_data, test_data)
    """
    split_ts = _validate_timestamp(split_date, "split_date")
    train_data: Dict[str, pd.DataFrame] = {}
    test_data: Dict[str, pd.DataFrame] = {}

    for symbol, df in data.items():
        entry = _SymbolIndexEntry(df)
        tr, te = entry.split_at(split_ts)
        train_data[symbol] = tr
        test_data[symbol] = te

    return train_data, test_data


def validate_no_lookahead(
    decision_date: DateInput,
    data: Dict[str, pd.DataFrame],
) -> bool:
    """
    Validate that data has no lookahead bias in O(S) time for monotonic indices.

    Args:
        decision_date: Decision date
        data: Data to validate

    Returns:
        True if no lookahead detected

    Raises:
        ValueError: If lookahead bias detected or decision_date is invalid
    """
    if type(decision_date) is pd.Timestamp:
        if pd.isna(decision_date):
            raise ValueError(f"Invalid decision_date: {decision_date!r}")
        decision_ts = decision_date
    else:
        decision_ts = _validate_timestamp(decision_date, "decision_date")

    dt_has_tz = decision_ts.tzinfo is not None
    dt_unit = decision_ts.unit if dt_has_tz is False else ""
    dt_val = decision_ts._value if dt_has_tz is False else 0
    wall_dt: Optional[pd.Timestamp] = None

    for symbol, df in data.items():
        if df is None or df.empty:
            continue
        idx = df.index
        has_lookahead: bool
        if isinstance(idx, pd.DatetimeIndex) and idx.is_monotonic_increasing:
            idx_has_tz = idx.tz is not None
            if not idx_has_tz and not dt_has_tz and idx.unit == dt_unit:
                has_lookahead = bool(idx.asi8[-1] > dt_val)
            elif idx_has_tz == dt_has_tz:
                # Exact UTC instant comparison across timezones and datetime64 units
                has_lookahead = bool(idx[-1] > decision_ts)
            else:
                if wall_dt is None:
                    wall_dt = decision_ts.tz_localize(None) if dt_has_tz else decision_ts
                last_ts = idx[-1]
                wall_last = last_ts.tz_localize(None) if idx_has_tz else last_ts
                has_lookahead = bool(wall_last > wall_dt)
        elif isinstance(idx, pd.DatetimeIndex):
            if idx.isna().any():
                has_lookahead = True
            else:
                has_lookahead = any(_timestamps_gt(ts, decision_ts) for ts in idx)
        else:
            max_val = idx.max()
            has_lookahead = True if pd.isna(max_val) else bool(max_val > decision_ts)

        if has_lookahead:
            raise ValueError(
                f"Lookahead bias detected for {symbol}: "
                f"data contains dates after {decision_ts.date()}"
            )

    return True


def aggregate_oos_metrics(
    period_returns: Union[pd.Series, Sequence[float], np.ndarray],
    periods_per_year: float = 52.0,
    risk_free_rate: float = 0.02,
) -> Dict[str, float]:
    """Aggregate out-of-sample walk-forward period returns into annualized risk metrics.

    Uses overflow-safe log-compounding and strictly finite guards (zero warnings).

    Returns dictionary with keys:
    - ``total_return`` (%)
    - ``annual_return`` (%)
    - ``annual_volatility`` (%)
    - ``sharpe_ratio``
    - ``sortino_ratio``
    - ``max_drawdown`` (%)
    - ``calmar_ratio``
    - ``win_rate`` (%)
    - ``n_periods``
    """
    ppy = _coerce_positive_real(periods_per_year, "periods_per_year")
    rfr = _coerce_real_scalar(risk_free_rate, "risk_free_rate")

    result: Dict[str, float] = {
        "total_return": 0.0,
        "annual_return": 0.0,
        "annual_volatility": 0.0,
        "sharpe_ratio": 0.0,
        "sortino_ratio": 0.0,
        "max_drawdown": 0.0,
        "calmar_ratio": 0.0,
        "win_rate": 0.0,
        "n_periods": 0,
    }

    if period_returns is None:
        return result

    if isinstance(period_returns, pd.Series):
        if len(period_returns) == 0:
            return result
        dt = period_returns.dtype
        if pd.api.types.is_complex_dtype(dt) or pd.api.types.is_bool_dtype(dt):
            raise ValueError(f"period_returns must be real numeric, got {dt}")
        if dt == object:
            for item in period_returns:
                if item is None or item is pd.NA:
                    continue
                if isinstance(item, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
                    raise ValueError(f"period_returns contains unsupported value {item!r}")
        arr = period_returns.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    elif isinstance(period_returns, np.ndarray):
        raw = period_returns
        if raw.ndim != 1:
            raise ValueError(f"period_returns must be 1-dimensional, got shape {raw.shape}")
        if raw.size == 0:
            return result
        if np.iscomplexobj(raw) or np.issubdtype(raw.dtype, np.bool_) or raw.dtype.kind in ("U", "S"):
            raise ValueError(f"period_returns must be real numeric, got {raw.dtype}")
        if raw.dtype == object:
            for item in raw:
                if item is None or item is pd.NA:
                    continue
                if isinstance(item, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
                    raise ValueError(f"period_returns contains unsupported value {item!r}")
        arr = np.asarray(raw, dtype=np.float64)
    else:
        seq = list(period_returns)
        if len(seq) == 0:
            return result
        for item in seq:
            if item is None or item is pd.NA:
                continue
            if isinstance(item, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
                raise ValueError(f"period_returns contains unsupported value {item!r}")
        arr = np.asarray(seq, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"period_returns must be 1-dimensional, got shape {arr.shape}")

    rets = arr[np.isfinite(arr)]
    n = rets.size
    result["n_periods"] = int(n)
    if n == 0:
        return result

    result["win_rate"] = float(np.count_nonzero(rets > 0.0)) / n * 100.0

    # Geometric wealth curve (clamped at >= 0 for bankruptcy periods)
    has_bankruptcy = bool((rets <= -1.0).any())
    if has_bankruptcy:
        wealth = np.empty(n + 1, dtype=np.float64)
        wealth[0] = 1.0
        for i in range(n):
            if wealth[i] <= 0.0 or rets[i] <= -1.0:
                wealth[i + 1] = 0.0
            else:
                nxt = wealth[i] * (1.0 + rets[i])
                wealth[i + 1] = nxt if math.isfinite(nxt) and nxt > 0.0 else 0.0
        total_ret_dec = float(wealth[-1] - 1.0)
        ann_ret_dec = -1.0 if wealth[-1] <= 0.0 else float(math.expm1(min(math.log(wealth[-1]) * (ppy / n), 700.0)))
    else:
        log_sum = float(np.sum(np.log1p(rets)))
        total_ret_dec = float(math.expm1(min(log_sum, 700.0))) if log_sum < 700.0 else math.inf
        ann_arg = log_sum * (ppy / n)
        ann_ret_dec = float(math.expm1(ann_arg)) if -750.0 < ann_arg < 700.0 else (-1.0 if ann_arg <= -750.0 else math.inf)

    result["total_return"] = float(total_ret_dec * 100.0) if math.isfinite(total_ret_dec) else 0.0
    result["annual_return"] = float(ann_ret_dec * 100.0) if math.isfinite(ann_ret_dec) else 0.0

    # Overflow-proof equity curve & max drawdown via shifted log-wealth
    if has_bankruptcy:
        running_peak = np.maximum.accumulate(wealth)
        dd = np.divide(wealth, running_peak, out=np.zeros_like(wealth), where=running_peak > 0.0) - 1.0
        dd[running_peak <= 0.0] = 0.0
    else:
        log_w = np.empty(n + 1, dtype=np.float64)
        log_w[0] = 0.0
        np.cumsum(np.log1p(rets), out=log_w[1:])
        shifted = np.exp(log_w - float(log_w.max()))
        running_peak = np.maximum.accumulate(shifted)
        dd = np.divide(shifted, running_peak, out=np.ones_like(shifted), where=running_peak > 0.0) - 1.0
    np.minimum(dd, 0.0, out=dd)
    max_dd_dec = float(dd.min())
    result["max_drawdown"] = max_dd_dec * 100.0

    if max_dd_dec < -1e-12 and math.isfinite(ann_ret_dec):
        result["calmar_ratio"] = float(ann_ret_dec / abs(max_dd_dec))

    sqrt_ppy = math.sqrt(ppy)
    vol_dec = float(np.std(rets, ddof=0)) * sqrt_ppy
    result["annual_volatility"] = vol_dec * 100.0

    excess_ann = ann_ret_dec - rfr
    if vol_dec > 1e-12 and math.isfinite(excess_ann):
        result["sharpe_ratio"] = float(excess_ann / vol_dec)

    rfr_per_period = math.expm1(math.log1p(rfr) / ppy) if rfr > -1.0 else rfr / ppy
    downside = np.minimum(rets - rfr_per_period, 0.0)
    downside_dev = math.sqrt(float(np.dot(downside, downside)) / n) * sqrt_ppy
    if downside_dev > 1e-12 and math.isfinite(excess_ann):
        result["sortino_ratio"] = float(excess_ann / downside_dev)

    return result
