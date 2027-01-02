import bisect
from datetime import date as _date
import math
import random
from typing import Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    try:
        from src.strategies.strategylogger import StrategyLogger
        from src.strategies.universe_manager import UniverseManager
        from src.strategies.base_signal import BaseSignalEngine
    except ImportError:
        from strategies.strategylogger import StrategyLogger
        from strategies.universe_manager import UniverseManager
        from strategies.base_signal import BaseSignalEngine


_EPOCH_ORDINAL = _date(1970, 1, 1).toordinal()
_VALID_REBALANCE_FREQS = frozenset(("D", "W", "M"))
_REAL_SCALARS = (int, float, np.floating, np.integer)


def _validate_non_negative_real(value: object, name: str) -> float:
    """Validate a finite non-negative real scalar (rejecting bool and complex)."""
    if isinstance(value, bool) or not isinstance(value, _REAL_SCALARS):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return val


def _validate_non_negative_int(value: object, name: str) -> int:
    """Validate a non-negative integer (rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return iv


def _timestamp_to_naive_midnight(value) -> pd.Timestamp:
    """Convert a scalar date-like value to a tz-naive midnight pd.Timestamp."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid date: {value!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    if ts.hour or ts.minute or ts.second or ts.microsecond or ts.nanosecond:
        ts = ts.normalize()
    return ts


def _timestamp_to_epoch_day(ts: pd.Timestamp) -> int:
    """Convert a tz-naive midnight pd.Timestamp to integer Unix epoch days."""
    return ts.toordinal() - _EPOCH_ORDINAL


def _calendar_to_sorted_days(cal) -> Tuple[np.ndarray, list]:
    """
    Normalize any trading calendar collection into sorted unique int64 Unix epoch days.

    Returns ``(days_arr, days_list)`` with zero cross-call caching.
    """
    if cal is None or len(cal) == 0:
        return np.empty(0, dtype=np.int64), []

    if isinstance(cal, pd.DatetimeIndex):
        idx = cal
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        if idx.hasnans:
            idx = idx[idx.notna()]
        if not (idx.is_monotonic_increasing and idx.is_unique):
            idx = idx.normalize().unique().sort_values()
        elif (
            (idx.hour != 0).any()
            or (idx.minute != 0).any()
            or (idx.second != 0).any()
            or (idx.microsecond != 0).any()
            or (idx.nanosecond != 0).any()
        ):
            idx = idx.normalize()
        days = idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)
        return days, days.tolist()

    idx = pd.DatetimeIndex(cal)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    if idx.hasnans:
        idx = idx[idx.notna()]
    idx = idx.normalize().unique().sort_values()
    days = idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)
    return days, days.tolist()


def _build_schedule_sets(
    cal,
    freq: str,
) -> Tuple[Optional[Set[int]], Optional[Set[int]], Optional[Set[int]]]:
    """
    Pre-index rebalance days for a single backtest pass in O(C).

    Returns ``(all_rebal_days, signal_days, month_end_days)`` as sets of int64 epoch days:
      - freq == "D": ``(None, None, None)`` (every trading day rebalances)
      - freq == "W": ``(week_first_days, None, None)`` keyed by exact ISO (year, week)
      - freq == "M": ``(all_month_days, signal_days, month_end_days)``
    """
    if freq == "D":
        return None, None, None

    days_arr, _ = _calendar_to_sorted_days(cal)
    n = days_arr.size
    if n == 0:
        return set(), set(), set()

    if freq == "W":
        fromordinal = _date.fromordinal
        epoch_ord = _EPOCH_ORDINAL
        week_first_days: Set[int] = set()
        prev_key = None
        for d in days_arr.tolist():
            iso = fromordinal(epoch_ord + d).isocalendar()
            key = (iso[0], iso[1])
            if key != prev_key:
                week_first_days.add(d)
                prev_key = key
        return week_first_days, None, None

    fromordinal = _date.fromordinal
    epoch_ord = _EPOCH_ORDINAL
    signal_days: Set[int] = set()
    month_end_days: Set[int] = set()

    cur_ym = None
    cur_count = 0
    cur_last = 0
    for d in days_arr.tolist():
        dt = fromordinal(epoch_ord + d)
        ym = (dt.year, dt.month)
        if ym != cur_ym:
            if cur_ym is not None:
                month_end_days.add(cur_last)
            cur_ym = ym
            cur_count = 1
            signal_days.add(d)
        else:
            cur_count += 1
            if cur_count == 2:
                signal_days.add(d)
        cur_last = d
    if cur_ym is not None:
        month_end_days.add(cur_last)

    return signal_days | month_end_days, signal_days, month_end_days


class ExecutionManager:
    def __init__(
        self,
        universe_mgr,
        max_positions: int = 20,
        max_weight: float = 0.20,
        min_weight: float = 0.05,
        weight_step: float = 0.05,
        allow_short: bool = True,
        gross_leverage: float = 1.0,
        cooling_days: int = 0,
        rebalance_freq: str = "D",
        logger: Optional[object] = None,
        ratio: float = 1.0,
        seed: int = 42,
    ):
        self.universe_mgr = universe_mgr
        self.max_positions = _validate_non_negative_int(max_positions, "max_positions")
        self.max_weight = _validate_non_negative_real(max_weight, "max_weight")
        self.min_weight = _validate_non_negative_real(min_weight, "min_weight")
        self.weight_step = _validate_non_negative_real(weight_step, "weight_step")
        self.allow_short = bool(allow_short)
        self.gross_leverage = _validate_non_negative_real(gross_leverage, "gross_leverage")
        self.cooling_days = _validate_non_negative_int(cooling_days, "cooling_days")
        freq_upper = str(rebalance_freq).upper()
        if freq_upper not in _VALID_REBALANCE_FREQS:
            raise ValueError(
                f"Unsupported rebalance_freq {rebalance_freq!r}; expected one of {sorted(_VALID_REBALANCE_FREQS)}"
            )
        self.rebalance_freq = freq_upper
        self.logger = logger
        self.ratio = _validate_non_negative_real(ratio, "ratio")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        self.seed = int(seed)

        self.current_weights: Dict[str, float] = {}
        self.cooldown: Dict[str, int] = {}
        self.prev_date: Optional[pd.Timestamp] = None

    def set_rebalance_frequency(self, freq: str):
        """Set rebalance frequency: 'D' / 'W' / 'M'."""
        freq_upper = str(freq).upper()
        if freq_upper not in _VALID_REBALANCE_FREQS:
            raise ValueError(
                f"Unsupported rebalance_freq {freq!r}; expected one of {sorted(_VALID_REBALANCE_FREQS)}"
            )
        self.rebalance_freq = freq_upper

    # =========================================================
    # Public entry point: generate full historical weight matrix
    # =========================================================
    def generate_weight_matrix(self, signal_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate a weight matrix (index=date, columns=tic_name, value=weight)
        based on the daily signal_df (index=date, columns=tic_name, value=-1/0/1).
        """
        if signal_df.empty:
            return pd.DataFrame(
                index=pd.DatetimeIndex([]),
                columns=signal_df.columns.unique(),
                dtype=np.float64,
            )

        norm_idx = pd.DatetimeIndex(pd.to_datetime(signal_df.index))
        if norm_idx.tz is not None:
            norm_idx = norm_idx.tz_localize(None)

        if not norm_idx.is_unique:
            keep_first = ~norm_idx.duplicated(keep="first")
            sig_clean = signal_df.iloc[keep_first]
            norm_idx = norm_idx[keep_first]
        else:
            sig_clean = signal_df

        if not norm_idx.is_monotonic_increasing:
            order = np.argsort(norm_idx.asi8, kind="mergesort")
            sig_clean = sig_clean.iloc[order]
            norm_idx = norm_idx[order]

        if not sig_clean.columns.is_unique:
            sig_clean = sig_clean.loc[:, ~sig_clean.columns.duplicated(keep="first")]

        dates_arr = norm_idx.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False)
        dates_list = dates_arr.tolist()
        n_dates = len(dates_list)
        all_tics = sig_clean.columns
        tics_list = all_tics.tolist()
        tic_to_col = {tic: idx for idx, tic in enumerate(tics_list)}
        n_tics = len(tics_list)

        cal = getattr(self.universe_mgr, "trading_calendar", None)
        rebal_days, signal_days, month_end_days = _build_schedule_sets(cal, self.rebalance_freq)

        sig_rows = sig_clean.to_numpy(dtype=np.float64, na_value=0.0, copy=False)
        weights_mat = np.zeros((n_dates, n_tics), dtype=np.float64)

        get_uni = getattr(self.universe_mgr, "get_universe", None)
        has_get_uni = callable(get_uni)

        for i in range(n_dates):
            row_vals = sig_rows[i]
            self._step_fast(
                date=norm_idx[i],
                date_epoch_day=dates_list[i],
                tics_list=tics_list,
                tic_to_col=tic_to_col,
                row_vals=row_vals,
                rebal_days=rebal_days,
                has_get_uni=has_get_uni,
            )
            cur = self.current_weights
            if cur:
                out_row = weights_mat[i]
                for tic, w in cur.items():
                    if w != 0.0:
                        col = tic_to_col.get(tic)
                        if col is not None:
                            out_row[col] = w

        weights_df = pd.DataFrame(weights_mat, index=norm_idx, columns=all_tics, copy=False)

        if hasattr(self, "_compute_target_weights"):
            try:
                target_df = self._compute_target_weights(
                    sig_clean,
                    _precomputed_dates=(norm_idx, dates_list),
                    _precomputed_month_sets=(signal_days, month_end_days)
                    if self.rebalance_freq == "M"
                    else None,
                )
                if target_df.index.equals(weights_df.index) and target_df.columns.equals(weights_df.columns):
                    t_arr = target_df.to_numpy(dtype=np.float64, na_value=0.0, copy=False)
                    if not np.isfinite(t_arr).all():
                        t_arr = np.where(np.isfinite(t_arr), t_arr, 0.0)
                    weights_df = pd.DataFrame(t_arr, index=norm_idx, columns=all_tics, copy=False)
                else:
                    target_df = target_df.reindex_like(weights_df).fillna(0.0)
                    weights_df.update(target_df)
                if self.logger:
                    self.logger.log_info("[ExecutionManager] Applied _compute_target_weights successfully.")
            except Exception as e:
                if self.logger:
                    self.logger.log_error(f"[ExecutionManager] _compute_target_weights failed: {e}")
                else:
                    print(f"[WARN] _compute_target_weights failed: {e}")

        return weights_df

    # =========================================================
    # O(log C) standalone rebalance calendar check
    # =========================================================
    def _should_rebalance(self, date: pd.Timestamp) -> bool:
        """
        Determine whether ``date`` is a rebalance day based on ``rebalance_freq``:
          - "D": always True
          - "W": first trading day of the date's ISO week (exact ISO year+week, O(log C))
          - "M": 2nd trading day (or 1st if only 1 trading day) or last trading day of month (O(log C))
        """
        freq = self.rebalance_freq
        if freq == "D":
            return True

        cal = getattr(self.universe_mgr, "trading_calendar", None)
        if cal is None or len(cal) == 0:
            return False

        date_norm = _timestamp_to_naive_midnight(date)

        # Fast O(log C) binary search directly on sorted unique tz-naive DatetimeIndex
        if (
            type(cal) is pd.DatetimeIndex
            and cal.tz is None
            and not cal.hasnans
            and cal.is_monotonic_increasing
            and cal.is_unique
        ):
            if freq == "W":
                monday = date_norm - pd.Timedelta(days=date_norm.weekday())
                lo = int(cal.searchsorted(monday, side="left"))
                if lo >= len(cal):
                    return False
                first_ts = cal[lo]
                if first_ts == date_norm:
                    return True
                if first_ts.hour or first_ts.minute or first_ts.second or first_ts.microsecond or first_ts.nanosecond:
                    return first_ts.normalize() == date_norm
                return False

            # freq == "M"
            y, m = date_norm.year, date_norm.month
            m_start = pd.Timestamp(year=y, month=m, day=1)
            m_next = (
                pd.Timestamp(year=y + 1, month=1, day=1)
                if m == 12
                else pd.Timestamp(year=y, month=m + 1, day=1)
            )
            lo = int(cal.searchsorted(m_start, side="left"))
            hi = int(cal.searchsorted(m_next, side="left"))
            if lo >= hi:
                return False
            first_ts = cal[lo]
            second_ts = cal[lo + 1] if (hi - lo) >= 2 else first_ts
            if (hi - lo) >= 2 and (
                second_ts == first_ts
                or (
                    (first_ts.hour or first_ts.minute or first_ts.second or first_ts.microsecond or first_ts.nanosecond)
                    and second_ts.normalize() == first_ts.normalize()
                )
            ):
                _, days_list = _calendar_to_sorted_days(cal)
                target_day = _timestamp_to_epoch_day(date_norm)
                return self._check_month_day_list(days_list, target_day, y, m)
            last_ts = cal[hi - 1]
            if second_ts == date_norm or last_ts == date_norm:
                return True
            if (
                (second_ts.hour or second_ts.minute or second_ts.second or second_ts.microsecond or second_ts.nanosecond)
                and second_ts.normalize() == date_norm
            ):
                return True
            if (
                (last_ts.hour or last_ts.minute or last_ts.second or last_ts.microsecond or last_ts.nanosecond)
                and last_ts.normalize() == date_norm
            ):
                return True
            return False

        _, days_list = _calendar_to_sorted_days(cal)
        n = len(days_list)
        if n == 0:
            return False

        target_day = _timestamp_to_epoch_day(date_norm)
        if freq == "W":
            monday = target_day - date_norm.weekday()
            lo = bisect.bisect_left(days_list, monday)
            return lo < n and days_list[lo] == target_day

        return self._check_month_day_list(days_list, target_day, date_norm.year, date_norm.month)

    @staticmethod
    def _check_month_day_list(days_list: list, target_day: int, y: int, m: int) -> bool:
        m_start = _date(y, m, 1).toordinal() - _EPOCH_ORDINAL
        m_next = (
            _date(y + 1, 1, 1).toordinal() - _EPOCH_ORDINAL
            if m == 12
            else _date(y, m + 1, 1).toordinal() - _EPOCH_ORDINAL
        )
        lo = bisect.bisect_left(days_list, m_start)
        hi = bisect.bisect_left(days_list, m_next)
        if lo >= hi:
            return False
        second_day = days_list[lo + 1] if (hi - lo) >= 2 else days_list[lo]
        last_day = days_list[hi - 1]
        return target_day == second_day or target_day == last_day

    # =========================================================
    # Internal fast step implementation
    # =========================================================
    def _step_fast(
        self,
        date: pd.Timestamp,
        date_epoch_day: int,
        tics_list: list,
        tic_to_col: Dict[str, int],
        row_vals: np.ndarray,
        rebal_days: Optional[Set[int]],
        has_get_uni: bool,
    ) -> None:
        cd = self.cooldown
        if cd:
            expired = []
            for tic, rem in cd.items():
                if rem > 1:
                    cd[tic] = rem - 1
                else:
                    expired.append(tic)
            for tic in expired:
                del cd[tic]

        prev_date = self.prev_date
        self.prev_date = date

        if rebal_days is not None:
            if date_epoch_day not in rebal_days:
                return
        elif self.rebalance_freq != "D":
            if not self._should_rebalance(date):
                return

        today_universe = self.universe_mgr.get_universe(date)
        yday_universe = (
            self.universe_mgr.get_universe(prev_date)
            if (prev_date is not None and has_get_uni)
            else (set() if prev_date is None else None)
        )

        cur_weights = self.current_weights
        nz_signals = np.flatnonzero(row_vals != 0.0)

        # Quick exit if no current holdings and no signals today
        has_any_cur = False
        for w in cur_weights.values():
            if w != 0.0:
                has_any_cur = True
                break
        if not has_any_cur and nz_signals.size == 0:
            return

        max_weight = self.max_weight
        allow_short = self.allow_short
        cooling_days = self.cooling_days
        logger = self.logger
        new_weights = cur_weights.copy()
        today_in = today_universe.__contains__
        yday_in = yday_universe.__contains__ if yday_universe is not None else None
        cd_has = cd.__contains__
        isfinite = math.isfinite
        nz_positions = []

        if yday_in is not None:
            if nz_signals.size > 0:
                sig_indices = nz_signals.tolist()
                seen = set()
                for idx in sig_indices:
                    tic = tics_list[idx]
                    seen.add(tic)
                    old_w = cur_weights.get(tic, 0.0)
                    has_pos = old_w != 0.0
                    raw_sig = float(row_vals[idx])
                    sig = int(raw_sig) if isfinite(raw_sig) else 0
                    in_today = today_in(tic)
                    close_only = has_pos and (not in_today) and yday_in(tic)
                    if (not has_pos) and cd_has(tic):
                        effective_sig = 0
                    else:
                        effective_sig = sig

                    if effective_sig == 0:
                        new_w = 0.0
                    elif close_only:
                        new_w = old_w
                    elif effective_sig > 0 and in_today:
                        new_w = max_weight
                    elif effective_sig < 0 and in_today and allow_short:
                        new_w = -max_weight
                    else:
                        new_w = 0.0

                    new_weights[tic] = new_w
                    if new_w != 0.0:
                        nz_positions.append((tic, new_w))
                    elif has_pos and cooling_days > 0:
                        cd[tic] = cooling_days

                    if logger is not None and abs(old_w - new_w) > 1e-8:
                        self._log_signal_action(
                            logger, date, tic, effective_sig, old_w, new_w, close_only, cd.get(tic, 0)
                        )

                # Also process held positions that had 0 signal today
                for tic, old_w in cur_weights.items():
                    if old_w != 0.0 and tic not in seen:
                        in_today = today_in(tic)
                        close_only = (not in_today) and yday_in(tic)
                        if close_only:
                            new_w = old_w
                        else:
                            new_w = 0.0
                        new_weights[tic] = new_w
                        if new_w != 0.0:
                            nz_positions.append((tic, new_w))
                        elif cooling_days > 0:
                            cd[tic] = cooling_days
                        if logger is not None and abs(old_w - new_w) > 1e-8:
                            self._log_signal_action(
                                logger, date, tic, 0, old_w, new_w, close_only, cd.get(tic, 0)
                            )
            else:
                # No signals today: only check existing holdings
                for tic, old_w in cur_weights.items():
                    if old_w != 0.0:
                        in_today = today_in(tic)
                        close_only = (not in_today) and yday_in(tic)
                        if close_only:
                            new_w = old_w
                        else:
                            new_w = 0.0
                        new_weights[tic] = new_w
                        if new_w != 0.0:
                            nz_positions.append((tic, new_w))
                        elif cooling_days > 0:
                            cd[tic] = cooling_days
                        if logger is not None and abs(old_w - new_w) > 1e-8:
                            self._log_signal_action(
                                logger, date, tic, 0, old_w, new_w, close_only, cd.get(tic, 0)
                            )
        else:
            candidates = {tic for tic, w in cur_weights.items() if w != 0.0}
            for idx in nz_signals.tolist():
                candidates.add(tics_list[idx])
            is_in_uni = self.universe_mgr.is_in_universe
            for tic in candidates:
                old_w = cur_weights.get(tic, 0.0)
                has_pos = old_w != 0.0
                col = tic_to_col.get(tic)
                raw_sig = float(row_vals[col]) if col is not None else 0.0
                sig = int(raw_sig) if isfinite(raw_sig) else 0
                in_today = today_in(tic)
                in_yday = is_in_uni(tic, prev_date) if prev_date is not None else False
                close_only = has_pos and (not in_today) and in_yday
                if (not has_pos) and cd_has(tic):
                    effective_sig = 0
                else:
                    effective_sig = sig

                if effective_sig == 0:
                    new_w = 0.0
                elif close_only:
                    new_w = old_w
                elif effective_sig > 0 and in_today:
                    new_w = max_weight
                elif effective_sig < 0 and in_today and allow_short:
                    new_w = -max_weight
                else:
                    new_w = 0.0

                new_weights[tic] = new_w
                if new_w != 0.0:
                    nz_positions.append((tic, new_w))
                elif has_pos and cooling_days > 0:
                    cd[tic] = cooling_days

                if logger is not None and abs(old_w - new_w) > 1e-8:
                    self._log_signal_action(
                        logger, date, tic, effective_sig, old_w, new_w, close_only, cd.get(tic, 0)
                    )

        if len(nz_positions) > self.max_positions:
            nz_positions.sort(key=lambda x: abs(x[1]), reverse=True)
            for tic, _ in nz_positions[self.max_positions :]:
                new_weights[tic] = 0.0
            nz_positions = nz_positions[: self.max_positions]

        gross = sum(abs(w) for _, w in nz_positions)
        if gross > 0.0 and gross > self.gross_leverage:
            scale = self.gross_leverage / gross
            for tic, w in nz_positions:
                new_weights[tic] = w * scale

        self.current_weights = new_weights

    @staticmethod
    def _log_signal_action(
        logger,
        date: pd.Timestamp,
        tic: str,
        effective_sig: int,
        old_w: float,
        new_w: float,
        close_only: bool,
        cooldown_left: int,
    ) -> None:
        if old_w == 0.0 and new_w != 0.0:
            action = "OPEN_LONG" if new_w > 0.0 else "OPEN_SHORT"
        elif old_w != 0.0 and new_w == 0.0:
            action = "CLOSE"
        elif old_w * new_w < 0.0:
            action = "FLIP"
        else:
            action = "ADJUST"
        logger.log_signal(
            date=date,
            symbol=tic,
            signal=effective_sig,
            action=action,
            old_weight=old_w,
            new_weight=new_w,
            close_only=close_only,
            cooldown_left=cooldown_left,
        )

    # =========================================================
    # Daily execution logic (public API)
    # =========================================================
    def step(self, date, signal_series: pd.Series):
        """
        Single day execution logic:
          1. Decrement cooldown period for each stock.
          2. Check if today is a rebalance day based on the strategy's settings.
          3. If today is a rebalance day:
             - Adjust weights according to Universe membership, signals, close-only rule, and cooldown status
             - Apply portfolio constraints such as max_positions and gross_leverage
        """
        ts = pd.Timestamp(date)
        epoch_day = _timestamp_to_epoch_day(_timestamp_to_naive_midnight(ts))
        tics_list = signal_series.index.tolist()
        tic_to_col = {tic: idx for idx, tic in enumerate(tics_list)}
        row_vals = signal_series.to_numpy(dtype=np.float64, na_value=0.0, copy=False)
        has_get_uni = callable(getattr(self.universe_mgr, "get_universe", None))
        self._step_fast(
            date=ts,
            date_epoch_day=epoch_day,
            tics_list=tics_list,
            tic_to_col=tic_to_col,
            row_vals=row_vals,
            rebal_days=None,
            has_get_uni=has_get_uni,
        )

    # =========================================================
    # Single stock weight adjustment helpers
    # =========================================================
    def _update_weight_one_name(
        self,
        old_weight: float,
        target_sign: int,
        close_only: bool,
        target_weight: float,
    ) -> float:
        w = float(old_weight)
        if close_only and target_sign != 0:
            return w
        if target_sign == 0:
            return 0.0
        return target_sign * target_weight

    def _apply_min_weight_threshold(self, w: float) -> float:
        """Zero out positions whose absolute weight is below min_weight."""
        if abs(w) < self.min_weight:
            return 0.0
        return w

    def _compute_target_weights(
        self,
        signal_df: pd.DataFrame,
        *,
        _precomputed_dates: Optional[Tuple[pd.DatetimeIndex, list]] = None,
        _precomputed_month_sets: Optional[Tuple[Optional[Set[int]], Optional[Set[int]]]] = None,
    ) -> pd.DataFrame:
        """
        Compute target weight matrix respecting:
          1. Per-ticker absolute weight <= max_weight (never lifted above budget)
          2. Total gross exposure <= ratio (and short positions respect allow_short)
          3. At most max_positions holdings (sampled with local RNG, never mutating global random)
          4. Signal entry on 2nd trading day of month; equal-weight rebalance of active holdings on month-end
        """
        all_tics = signal_df.columns
        if signal_df.empty:
            return pd.DataFrame(
                index=pd.DatetimeIndex([]),
                columns=all_tics,
                dtype=np.float64,
            )

        if _precomputed_dates is not None:
            dates, dates_list = _precomputed_dates
            sig_clean = signal_df
        else:
            norm_idx = pd.DatetimeIndex(pd.to_datetime(signal_df.index))
            if norm_idx.tz is not None:
                norm_idx = norm_idx.tz_localize(None)
            if not norm_idx.is_unique:
                keep_first = ~norm_idx.duplicated(keep="first")
                sig_clean = signal_df.iloc[keep_first]
                norm_idx = norm_idx[keep_first]
            else:
                sig_clean = signal_df
            if not norm_idx.is_monotonic_increasing:
                order = np.argsort(norm_idx.asi8, kind="mergesort")
                sig_clean = sig_clean.iloc[order]
                norm_idx = norm_idx[order]
            dates = norm_idx
            dates_list = dates.to_numpy(dtype="datetime64[D]").astype(np.int64, copy=False).tolist()

        if _precomputed_month_sets is not None:
            signal_days, month_end_days = _precomputed_month_sets
        else:
            _, signal_days, month_end_days = _build_schedule_sets(
                getattr(self.universe_mgr, "trading_calendar", None),
                "M",
            )

        n_dates = len(dates_list)
        n_tics = len(all_tics)
        sig_mat = sig_clean.to_numpy(dtype=np.float64, na_value=0.0, copy=False)
        if not np.isfinite(sig_mat).all():
            sig_mat = np.where(np.isfinite(sig_mat), sig_mat, 0.0)

        out = np.zeros((n_dates, n_tics), dtype=np.float64)
        last_w = np.zeros(n_tics, dtype=np.float64)

        max_weight = self.max_weight
        ratio = self.ratio
        max_positions = self.max_positions
        allow_short = self.allow_short
        rng = random.Random(self.seed)
        flatnonzero = np.flatnonzero
        isfinite = np.isfinite
        where = np.where
        sign = np.sign

        seg_start = 0
        for i in range(n_dates):
            d = dates_list[i]
            if d in signal_days:
                if i > seg_start:
                    out[seg_start:i] = last_w
                sig_row = sig_mat[i]
                cand = flatnonzero((sig_row != 0.0) & isfinite(sig_row)) if allow_short else flatnonzero((sig_row > 0.0) & isfinite(sig_row))
                k_cand = cand.size
                if k_cand > 0:
                    if k_cand > max_positions:
                        chosen = np.asarray(rng.sample(cand.tolist(), max_positions), dtype=np.int64)
                        k = max_positions
                    else:
                        chosen = cand
                        k = k_cand

                    if k > 0:
                        equal_w = min(max_weight, ratio / k)
                        last_w = np.zeros(n_tics, dtype=np.float64)
                        last_w[chosen] = sign(sig_row[chosen]) * equal_w
                seg_start = i
            elif d in month_end_days:
                if i > seg_start:
                    out[seg_start:i] = last_w
                held = last_w != 0.0
                k = int(held.sum())
                if k > 0:
                    equal_w = min(max_weight, ratio / k)
                    last_w = where(held, sign(last_w) * equal_w, 0.0)
                seg_start = i

        if seg_start < n_dates:
            out[seg_start:n_dates] = last_w

        return pd.DataFrame(out, index=dates, columns=all_tics, copy=False)
