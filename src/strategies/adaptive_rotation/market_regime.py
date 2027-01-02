"""
Market Regime Detection
=======================

Implements two-layer market regime system:
1. Slow Regime Gate (weekly, structural)
2. Fast Risk-Off Overlay (daily, emergency)

Market regime controls risk budget, not asset selection.

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Literal, Sequence
from dataclasses import dataclass
from enum import Enum

from .utils.robust_stats import robust_zscore
from .config_loader import AdaptiveRotationConfig


_MIN_MAD_THRESHOLD = 1e-6


# ============================================================================
# Enums and Data Classes
# ============================================================================

class SlowRegimeState(Enum):
    """Slow regime states"""
    RISK_ON = "risk_on"
    NEUTRAL = "neutral"
    RISK_OFF = "risk_off"


@dataclass
class SlowRegimeSignals:
    """Slow regime component signals"""
    trend_deterioration: bool
    drawdown_stress: bool
    volatility_stress: bool
    risk_score: int

    # Raw metrics for debugging
    spx_price: float
    spx_ma_26w: float
    spx_drawdown_13w: float
    vix_z_score: float


@dataclass
class SlowRegimeResult:
    """Slow regime detection result"""
    state: SlowRegimeState
    signals: SlowRegimeSignals
    group_cap: float
    cash_floor: float
    is_persistent: bool  # Whether state has persisted for required weeks
    metadata: Dict


@dataclass
class FastRiskOffResult:
    """Fast risk-off overlay result"""
    is_active: bool
    days_remaining: int  # Days until expiry
    trigger_date: Optional[pd.Timestamp]

    # Signals
    price_shock: bool
    volatility_shock: bool

    # Effective constraints when active
    effective_group_cap: Optional[float]
    effective_cash_floor: Optional[float]

    metadata: Dict


@dataclass
class MarketRegimeResult:
    """Complete market regime result"""
    slow_regime: SlowRegimeResult
    fast_risk_off: FastRiskOffResult

    # Effective constraints (after fast overlay)
    effective_group_cap: float
    effective_cash_floor: float
    effective_state: str  # "risk_on", "neutral", "risk_off", "fast_risk_off"

    as_of_date: pd.Timestamp


# ============================================================================
# Internal Fast Tail-Slicing & Single-Point Robust Z-Score Helpers
# ============================================================================

def _extract_1d_series(series: pd.Series) -> Tuple[np.ndarray, int, pd.Index]:
    """Extract underlying 1D array view, length, and Index with minimal overhead."""
    mgr = series._mgr
    blocks = mgr.blocks
    if len(blocks) == 1:
        blk = blocks[0]
        vals = blk.values
        if type(vals) is np.ndarray and vals.ndim == 1:
            return vals, vals.shape[0], mgr.axes[0]
    vals = series.to_numpy(copy=False)
    return vals, len(vals), series.index


def _as_of_tail_array(
    series: pd.Series,
    as_of_date: pd.Timestamp,
    max_needed: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Slice trailing observations with `index <= as_of_date` in O(log N + max_needed).

    Returns:
        (tail_float64_array, total_count_as_of_date)
    """
    if len(series) == 0:
        return np.empty(0, dtype=np.float64), 0

    vals, n, idx = _extract_1d_series(series)
    end_pos: Optional[int] = None
    if idx.is_monotonic_increasing and not idx.hasnans:
        try:
            end_pos = int(idx.searchsorted(as_of_date, side="right"))
        except TypeError:
            end_pos = None

    if end_pos is not None:
        count = end_pos
        if count == 0:
            return np.empty(0, dtype=np.float64), 0
        start = (count - max_needed) if (max_needed is not None and count > max_needed) else 0
        arr = vals[start:count]
    else:
        filtered = series[series.index <= as_of_date]
        count = len(filtered)
        if count == 0:
            return np.empty(0, dtype=np.float64), 0
        if max_needed is not None and count > max_needed:
            arr = filtered.iloc[-max_needed:].to_numpy(copy=False)
        else:
            arr = filtered.to_numpy(copy=False)

    if arr.dtype != np.float64:
        arr = arr.astype(np.float64, copy=False)
    return arr, count


def _count_days_elapsed(
    series: pd.Series,
    trigger_date: pd.Timestamp,
    as_of_date: pd.Timestamp,
) -> Tuple[int, np.ndarray]:
    """
    Count observations with `trigger_date < index <= as_of_date` and return
    (days_elapsed, trailing_4_values_float64).
    """
    if len(series) == 0 or as_of_date <= trigger_date:
        return 0, np.empty(0, dtype=np.float64)

    vals, n, idx = _extract_1d_series(series)
    if idx.is_monotonic_increasing and not idx.hasnans:
        try:
            start_pos = int(idx.searchsorted(trigger_date, side="right"))
            end_pos = int(idx.searchsorted(as_of_date, side="right"))
        except TypeError:
            start_pos = None
        if start_pos is not None:
            days_elapsed = end_pos - start_pos if end_pos > start_pos else 0
            if days_elapsed == 0:
                return 0, np.empty(0, dtype=np.float64)
            tail_start = end_pos - 4 if days_elapsed >= 4 else start_pos
            arr = vals[tail_start:end_pos]
            if arr.dtype != np.float64:
                arr = arr.astype(np.float64, copy=False)
            return days_elapsed, arr

    spx = series[(series.index > trigger_date) & (series.index <= as_of_date)]
    days_elapsed = len(spx)
    if days_elapsed == 0:
        return 0, np.empty(0, dtype=np.float64)
    tail = spx.iloc[-4:] if days_elapsed >= 4 else spx
    arr = tail.to_numpy(copy=False)
    if arr.dtype != np.float64:
        arr = arr.astype(np.float64, copy=False)
    return days_elapsed, arr


def _median_1d_partition(arr: np.ndarray) -> float:
    """Compute exact median of a 1D finite float64 array in-place via np.partition."""
    n = arr.shape[0]
    k = n // 2
    if n & 1:
        arr.partition(k)
        return float(arr[k])
    arr.partition((k - 1, k))
    return 0.5 * (float(arr[k - 1]) + float(arr[k]))


def _robust_zscore_latest(
    window_vals: np.ndarray,
    min_mad: float = _MIN_MAD_THRESHOLD,
) -> float:
    """
    Compute the latest robust Z-score over a 1D window, matching
    `robust_zscore(series, window=len(window_vals), center_metric="median").iloc[-1]`.

    Returns np.nan when `window_vals` is empty or contains any non-finite value.
    """
    n = len(window_vals)
    if n == 0 or not np.isfinite(window_vals).all():
        return np.nan
    buf = window_vals.copy()
    center = _median_1d_partition(buf)
    buf -= center
    np.abs(buf, out=buf)
    mad = _median_1d_partition(buf)
    diff = float(window_vals[-1]) - center
    if mad < min_mad:
        return 0.0 if abs(diff) < min_mad else 10.0 * float(np.sign(diff))
    return diff / mad


# ============================================================================
# Slow Regime Detection
# ============================================================================

def compute_slow_regime_signals(
    spx_prices: pd.Series,
    vix_prices: pd.Series,
    as_of_date: pd.Timestamp,
    trend_ma_weeks: int = 26,
    drawdown_weeks: int = 13,
    drawdown_threshold: float = 0.10,
    vix_lookback_years: int = 3,
    vix_z_threshold: float = 3.0,
) -> SlowRegimeSignals:
    """
    Compute slow regime component signals

    Args:
        spx_prices: SPX weekly close prices (DatetimeIndex)
        vix_prices: VIX weekly close prices (DatetimeIndex)
        as_of_date: Current decision date
        trend_ma_weeks: MA period for trend (default 26)
        drawdown_weeks: Drawdown lookback (default 13)
        drawdown_threshold: Drawdown threshold (default 0.10)
        vix_lookback_years: VIX normalization lookback (default 3 years)
        vix_z_threshold: VIX Z-score threshold (default 3.0)

    Returns:
        SlowRegimeSignals object

    Note:
        All inputs should be point-in-time (≤ as_of_date)
    """
    spx_need = max(trend_ma_weeks, drawdown_weeks, 1)
    spx_tail, spx_count = _as_of_tail_array(spx_prices, as_of_date, max_needed=spx_need)
    vix_lookback_periods = max(0, vix_lookback_years * 52)
    vix_tail, vix_count = _as_of_tail_array(
        vix_prices,
        as_of_date,
        max_needed=max(vix_lookback_periods, 1),
    )

    if spx_count == 0 or vix_count == 0:
        raise ValueError(f"No data available as of {as_of_date}")

    # Current values
    spx_current = float(spx_tail[-1])

    # 1. Trend Signal: SPX < 26-week MA
    if trend_ma_weeks >= 1 and len(spx_tail) >= trend_ma_weeks:
        spx_ma = float(spx_tail[-trend_ma_weeks:].mean())
        if np.isfinite(spx_current) and np.isfinite(spx_ma):
            trend_deterioration = spx_current < spx_ma
        else:
            trend_deterioration = False
    else:
        spx_ma = np.nan
        trend_deterioration = False

    # 2. Drawdown Signal: 13-week drawdown >= 10%
    if drawdown_weeks >= 1 and len(spx_tail) >= drawdown_weeks:
        peak = float(np.max(spx_tail[-drawdown_weeks:]))
        if np.isfinite(spx_current) and np.isfinite(peak) and peak > 0.0:
            drawdown = (spx_current - peak) / peak
            if np.isfinite(drawdown):
                drawdown_stress = drawdown <= -drawdown_threshold
                spx_drawdown_13w = drawdown
            else:
                spx_drawdown_13w = 0.0
                drawdown_stress = False
        else:
            spx_drawdown_13w = 0.0
            drawdown_stress = False
    else:
        spx_drawdown_13w = 0.0
        drawdown_stress = False

    # 3. Volatility Signal: VIX robust Z-score >= 3.0
    if vix_lookback_periods >= 1 and vix_count >= 52:
        vix_z_val = _robust_zscore_latest(vix_tail)
        vix_z_current = 0.0 if not np.isfinite(vix_z_val) else float(vix_z_val)
        volatility_stress = vix_z_current >= vix_z_threshold
    else:
        vix_z_current = 0.0
        volatility_stress = False

    # Calculate risk score
    risk_score = int(trend_deterioration) + int(drawdown_stress) + int(volatility_stress)

    return SlowRegimeSignals(
        trend_deterioration=bool(trend_deterioration),
        drawdown_stress=bool(drawdown_stress),
        volatility_stress=bool(volatility_stress),
        risk_score=int(risk_score),
        spx_price=spx_current,
        spx_ma_26w=float(spx_ma),
        spx_drawdown_13w=float(spx_drawdown_13w),
        vix_z_score=float(vix_z_current),
    )


def map_risk_score_to_regime(
    risk_score: int,
    config: AdaptiveRotationConfig,
) -> Tuple[SlowRegimeState, float, float]:
    """
    Map risk score to regime state and constraints

    Args:
        risk_score: Risk score (0-3)
        config: Strategy configuration

    Returns:
        (state, group_cap, cash_floor)
    """
    mapping = config.market_regime.slow_regime.mapping

    if risk_score == 0:
        return (
            SlowRegimeState.RISK_ON,
            mapping.risk_on.group_cap,
            mapping.risk_on.cash_floor,
        )
    elif risk_score == 1:
        return (
            SlowRegimeState.NEUTRAL,
            mapping.neutral.group_cap,
            mapping.neutral.cash_floor,
        )
    else:  # risk_score >= 2
        return (
            SlowRegimeState.RISK_OFF,
            mapping.risk_off.group_cap,
            mapping.risk_off.cash_floor,
        )


def check_regime_persistence(
    current_state: SlowRegimeState,
    previous_states: Optional[Sequence[SlowRegimeState]],
    persistence_weeks: int = 2,
) -> bool:
    """
    Check if regime has persisted for required weeks

    Args:
        current_state: Current regime state
        previous_states: Sequence of previous states (most recent first)
        persistence_weeks: Required consecutive weeks including current_state (default 2)

    Returns:
        True if state has persisted for at least `persistence_weeks` consecutive weeks
    """
    if persistence_weeks <= 0:
        return False

    required_previous = persistence_weeks - 1
    if required_previous == 0:
        return True

    if previous_states is None or len(previous_states) < required_previous:
        return False

    for i in range(required_previous):
        if previous_states[i] != current_state:
            return False

    return True


def detect_slow_regime(
    spx_prices: pd.Series,
    vix_prices: pd.Series,
    as_of_date: pd.Timestamp,
    config: AdaptiveRotationConfig,
    previous_states: Optional[list[SlowRegimeState]] = None,
) -> SlowRegimeResult:
    """
    Detect slow regime state

    Args:
        spx_prices: SPX weekly close prices
        vix_prices: VIX weekly close prices
        as_of_date: Current decision date
        config: Strategy configuration
        previous_states: Previous regime states for persistence check (most recent first)

    Returns:
        SlowRegimeResult object

    Examples:
        >>> result = detect_slow_regime(spx_prices, vix_prices, date, config)
        >>> print(f"Regime: {result.state.value}, Group Cap: {result.group_cap}")
    """
    slow_config = config.market_regime.slow_regime

    signals = compute_slow_regime_signals(
        spx_prices=spx_prices,
        vix_prices=vix_prices,
        as_of_date=as_of_date,
        trend_ma_weeks=slow_config.trend_ma_weeks,
        drawdown_weeks=slow_config.drawdown_weeks,
        drawdown_threshold=slow_config.drawdown_threshold,
        vix_lookback_years=slow_config.volatility.vix_lookback_years,
        vix_z_threshold=slow_config.volatility.vix_z_threshold,
    )

    state, group_cap, cash_floor = map_risk_score_to_regime(signals.risk_score, config)

    prior_states = previous_states or []
    is_persistent = check_regime_persistence(
        current_state=state,
        previous_states=prior_states,
        persistence_weeks=slow_config.persistence_weeks,
    )

    consecutive_weeks = 1
    for prev_state in prior_states:
        if prev_state == state:
            consecutive_weeks += 1
        else:
            break

    return SlowRegimeResult(
        state=state,
        signals=signals,
        group_cap=group_cap,
        cash_floor=cash_floor,
        is_persistent=is_persistent,
        metadata={
            "as_of_date": as_of_date,
            "persistence_weeks_required": slow_config.persistence_weeks,
            "persistence_weeks_observed": len(prior_states) + 1,
            "consecutive_weeks": consecutive_weeks,
        }
    )


# ============================================================================
# Fast Risk-Off Overlay
# ============================================================================

def detect_price_shock(
    prices: pd.Series,
    as_of_date: pd.Timestamp,
    lookback_days: int = 3,
    threshold: float = -0.03,
) -> Tuple[bool, float]:
    """
    Detect price shock (3-day return <= -3%)

    Args:
        prices: Daily close prices
        as_of_date: Current date
        lookback_days: Lookback period (default 3)
        threshold: Return threshold (default -0.03)

    Returns:
        (is_shock, return_value)
    """
    if lookback_days <= 0:
        return False, 0.0

    tail, _ = _as_of_tail_array(prices, as_of_date, max_needed=lookback_days + 1)

    if len(tail) < lookback_days + 1:
        return False, 0.0

    current_price = float(tail[-1])
    past_price = float(tail[0])

    if not (np.isfinite(current_price) and np.isfinite(past_price) and past_price > 0.0):
        return False, 0.0

    ret = (current_price - past_price) / past_price
    if not np.isfinite(ret):
        return False, 0.0

    is_shock = ret <= threshold

    return bool(is_shock), float(ret)


def detect_volatility_shock(
    vix_prices: pd.Series,
    as_of_date: pd.Timestamp,
    vix_z_threshold: float = 3.0,
    delta_vix_z_threshold: float = 3.5,
    lookback_years: int = 3,
) -> Tuple[bool, float, float]:
    """
    Detect volatility shock (VIX_Z >= 3.0 AND ΔVIX_Z >= 3.5)

    Args:
        vix_prices: Daily VIX close prices
        as_of_date: Current date
        vix_z_threshold: VIX Z-score threshold (default 3.0)
        delta_vix_z_threshold: VIX change Z-score threshold (default 3.5)
        lookback_years: Lookback for normalization (default 3 years)

    Returns:
        (is_shock, vix_z, delta_vix_z)
    """
    if lookback_years <= 0:
        return False, 0.0, 0.0

    lookback_periods = lookback_years * 252  # trading days
    tail, vix_count = _as_of_tail_array(
        vix_prices,
        as_of_date,
        max_needed=lookback_periods + 1,
    )

    if vix_count < 252:  # At least 1 year of daily data
        return False, 0.0, 0.0

    w = min(lookback_periods, vix_count)
    vix_z_current = _robust_zscore_latest(tail[-w:])

    if not np.isfinite(vix_z_current):
        return False, 0.0, 0.0

    # Compute ΔVIX Z-score over the exact trailing `w` first differences
    # (only finite across all `w` slots when `vix_count > w`, matching `vix.diff().tail(w)`).
    if len(tail) == w + 1:
        vix_delta = np.diff(tail)
        delta_z_val = _robust_zscore_latest(vix_delta)
        delta_vix_z_current = float(delta_z_val) if np.isfinite(delta_z_val) else 0.0
    else:
        delta_vix_z_current = 0.0

    is_shock = (vix_z_current >= vix_z_threshold) and (delta_vix_z_current >= delta_vix_z_threshold)

    return bool(is_shock), float(vix_z_current), float(delta_vix_z_current)


def check_fast_risk_off_trigger(
    spx_daily: pd.Series,
    qqq_daily: pd.Series,
    vix_daily: pd.Series,
    as_of_date: pd.Timestamp,
    config: AdaptiveRotationConfig,
) -> Tuple[bool, Dict]:
    """
    Check if fast risk-off should be triggered

    Args:
        spx_daily: SPX daily close prices
        qqq_daily: QQQ daily close prices
        vix_daily: VIX daily close prices
        as_of_date: Current date
        config: Strategy configuration

    Returns:
        (should_trigger, signal_details)
    """
    fro_config = config.fast_risk_off

    # Check price shock for SPX
    spx_shock, spx_ret = detect_price_shock(
        spx_daily,
        as_of_date,
        lookback_days=fro_config.price_shock.lookback_days,
        threshold=fro_config.price_shock.drawdown_threshold,
    )

    # Check price shock for QQQ
    qqq_shock, qqq_ret = detect_price_shock(
        qqq_daily,
        as_of_date,
        lookback_days=fro_config.price_shock.lookback_days,
        threshold=fro_config.price_shock.drawdown_threshold,
    )

    # Price shock = SPX OR QQQ
    price_shock = spx_shock or qqq_shock

    # Check volatility shock
    vol_shock, vix_z, delta_vix_z = detect_volatility_shock(
        vix_daily,
        as_of_date,
        vix_z_threshold=fro_config.volatility_shock.vix_z_threshold,
        delta_vix_z_threshold=fro_config.volatility_shock.delta_vix_z_threshold,
    )

    # Trigger = Price Shock OR Volatility Shock
    should_trigger = price_shock or vol_shock

    signal_details = {
        "price_shock": price_shock,
        "spx_shock": spx_shock,
        "qqq_shock": qqq_shock,
        "spx_return": spx_ret,
        "qqq_return": qqq_ret,
        "volatility_shock": vol_shock,
        "vix_z": vix_z,
        "delta_vix_z": delta_vix_z,
    }

    return should_trigger, signal_details


def _evaluate_fast_risk_off_exit(
    spx_daily: pd.Series,
    as_of_date: pd.Timestamp,
    trigger_date: pd.Timestamp,
    duration_days: int = 5,
    exit_return_threshold: float = 0.01,
) -> Tuple[bool, str, int]:
    """Single-pass exit evaluation returning (should_exit, reason, days_elapsed)."""
    days_elapsed, tail = _count_days_elapsed(spx_daily, trigger_date, as_of_date)

    if days_elapsed >= duration_days:
        return True, "duration_expired", days_elapsed

    # Check recovery (3-day return > +1%)
    if len(tail) >= 3:
        current_price = float(tail[-1])
        past_price = float(tail[0])
        if np.isfinite(current_price) and np.isfinite(past_price) and past_price > 0.0:
            recovery_return = (current_price - past_price) / past_price
            if np.isfinite(recovery_return) and recovery_return > exit_return_threshold:
                return True, "recovery", days_elapsed

    return False, "active", days_elapsed


def check_fast_risk_off_exit(
    spx_daily: pd.Series,
    as_of_date: pd.Timestamp,
    trigger_date: pd.Timestamp,
    duration_days: int = 5,
    exit_return_threshold: float = 0.01,
) -> Tuple[bool, str]:
    """
    Check if fast risk-off should exit

    Exit conditions:
    1. Duration elapsed (5 trading days)
    2. SPX 3-day return > +1%

    Args:
        spx_daily: SPX daily close prices
        as_of_date: Current date
        trigger_date: Date when fast risk-off was triggered
        duration_days: Maximum duration (default 5)
        exit_return_threshold: Recovery threshold (default 0.01)

    Returns:
        (should_exit, reason)
    """
    should_exit, reason, _ = _evaluate_fast_risk_off_exit(
        spx_daily=spx_daily,
        as_of_date=as_of_date,
        trigger_date=trigger_date,
        duration_days=duration_days,
        exit_return_threshold=exit_return_threshold,
    )
    return should_exit, reason


def update_fast_risk_off_state(
    spx_daily: pd.Series,
    qqq_daily: pd.Series,
    vix_daily: pd.Series,
    as_of_date: pd.Timestamp,
    config: AdaptiveRotationConfig,
    current_fast_state: Optional[FastRiskOffResult] = None,
) -> FastRiskOffResult:
    """
    Update fast risk-off overlay state

    Args:
        spx_daily: SPX daily prices
        qqq_daily: QQQ daily prices
        vix_daily: VIX daily prices
        as_of_date: Current date
        config: Strategy configuration
        current_fast_state: Current fast risk-off state (if any)

    Returns:
        FastRiskOffResult object
    """
    fro_config = config.fast_risk_off

    # If currently active, check exit conditions
    if current_fast_state and current_fast_state.is_active:
        should_exit, reason, days_elapsed = _evaluate_fast_risk_off_exit(
            spx_daily=spx_daily,
            as_of_date=as_of_date,
            trigger_date=current_fast_state.trigger_date,
            duration_days=fro_config.behavior.duration_days,
        )

        if should_exit:
            return FastRiskOffResult(
                is_active=False,
                days_remaining=0,
                trigger_date=None,
                price_shock=False,
                volatility_shock=False,
                effective_group_cap=None,
                effective_cash_floor=None,
                metadata={"exit_reason": reason, "previous_trigger": current_fast_state.trigger_date},
            )
        else:
            days_remaining = fro_config.behavior.duration_days - days_elapsed

            return FastRiskOffResult(
                is_active=True,
                days_remaining=max(0, days_remaining),
                trigger_date=current_fast_state.trigger_date,
                price_shock=current_fast_state.price_shock,
                volatility_shock=current_fast_state.volatility_shock,
                effective_group_cap=fro_config.behavior.group_cap,
                effective_cash_floor=fro_config.behavior.cash_floor,
                metadata={"status": "active", "days_elapsed": days_elapsed},
            )

    # Not currently active, check trigger
    should_trigger, signal_details = check_fast_risk_off_trigger(
        spx_daily, qqq_daily, vix_daily, as_of_date, config
    )

    if should_trigger:
        return FastRiskOffResult(
            is_active=True,
            days_remaining=fro_config.behavior.duration_days,
            trigger_date=as_of_date,
            price_shock=signal_details["price_shock"],
            volatility_shock=signal_details["volatility_shock"],
            effective_group_cap=fro_config.behavior.group_cap,
            effective_cash_floor=fro_config.behavior.cash_floor,
            metadata={"status": "triggered", "signals": signal_details},
        )
    else:
        return FastRiskOffResult(
            is_active=False,
            days_remaining=0,
            trigger_date=None,
            price_shock=signal_details["price_shock"],
            volatility_shock=signal_details["volatility_shock"],
            effective_group_cap=None,
            effective_cash_floor=None,
            metadata={"status": "inactive", "signals": signal_details},
        )


# ============================================================================
# Complete Market Regime Detection
# ============================================================================

def detect_market_regime(
    spx_weekly: pd.Series,
    vix_weekly: pd.Series,
    spx_daily: pd.Series,
    qqq_daily: pd.Series,
    vix_daily: pd.Series,
    as_of_date: pd.Timestamp,
    config: AdaptiveRotationConfig,
    previous_slow_states: Optional[list[SlowRegimeState]] = None,
    current_fast_state: Optional[FastRiskOffResult] = None,
) -> MarketRegimeResult:
    """
    Detect complete market regime (slow + fast overlay)

    Args:
        spx_weekly: SPX weekly close prices
        vix_weekly: VIX weekly close prices
        spx_daily: SPX daily close prices
        qqq_daily: QQQ daily close prices
        vix_daily: VIX daily close prices
        as_of_date: Current decision date
        config: Strategy configuration
        previous_slow_states: Previous slow regime states
        current_fast_state: Current fast risk-off state

    Returns:
        MarketRegimeResult object

    Examples:
        >>> regime = detect_market_regime(
        ...     spx_weekly, vix_weekly,
        ...     spx_daily, qqq_daily, vix_daily,
        ...     pd.Timestamp("2024-02-01"),
        ...     config
        ... )
        >>> print(f"Effective state: {regime.effective_state}")
        >>> print(f"Group cap: {regime.effective_group_cap}")
    """
    slow_result = detect_slow_regime(
        spx_weekly, vix_weekly, as_of_date, config, previous_slow_states
    )

    fast_result = update_fast_risk_off_state(
        spx_daily, qqq_daily, vix_daily, as_of_date, config, current_fast_state
    )

    if fast_result.is_active:
        effective_group_cap = (
            min(slow_result.group_cap, fast_result.effective_group_cap)
            if fast_result.effective_group_cap is not None
            else slow_result.group_cap
        )
        effective_cash_floor = (
            max(slow_result.cash_floor, fast_result.effective_cash_floor)
            if fast_result.effective_cash_floor is not None
            else slow_result.cash_floor
        )
        effective_state = "fast_risk_off"
    else:
        effective_group_cap = slow_result.group_cap
        effective_cash_floor = slow_result.cash_floor
        effective_state = slow_result.state.value

    return MarketRegimeResult(
        slow_regime=slow_result,
        fast_risk_off=fast_result,
        effective_group_cap=effective_group_cap,
        effective_cash_floor=effective_cash_floor,
        effective_state=effective_state,
        as_of_date=as_of_date,
    )


if __name__ == "__main__":
    """Quick test of market regime detection"""

    print("Testing Market Regime Detection")
    print("=" * 60)

    # Create sample data
    dates_weekly = pd.date_range("2020-01-01", "2024-12-31", freq="W-FRI")
    dates_daily = pd.date_range("2020-01-01", "2024-12-31", freq="B")

    # Simulate SPX (uptrend with volatility)
    spx_weekly = pd.Series(
        2000 + np.random.randn(len(dates_weekly)).cumsum() * 50,
        index=dates_weekly
    )
    spx_daily = pd.Series(
        2000 + np.random.randn(len(dates_daily)).cumsum() * 10,
        index=dates_daily
    )

    # Simulate VIX (mean-reverting)
    vix_weekly = pd.Series(
        20 + np.random.randn(len(dates_weekly)) * 5,
        index=dates_weekly
    ).clip(lower=10)

    vix_daily = pd.Series(
        20 + np.random.randn(len(dates_daily)) * 5,
        index=dates_daily
    ).clip(lower=10)

    # QQQ similar to SPX
    qqq_daily = spx_daily * 0.8

    # Load config
    from config_loader import load_config
    config = load_config("src/strategies/AdaptiveRotationConf_v1.2.1.yaml")

    # Test detection
    test_date = pd.Timestamp("2024-06-30")

    regime = detect_market_regime(
        spx_weekly, vix_weekly,
        spx_daily, qqq_daily, vix_daily,
        test_date,
        config
    )

    print(f"\n[Test Date: {test_date.date()}]")
    print(f"\nSlow Regime:")
    print(f"  State: {regime.slow_regime.state.value}")
    print(f"  Risk Score: {regime.slow_regime.signals.risk_score}")
    print(f"  Trend Deterioration: {regime.slow_regime.signals.trend_deterioration}")
    print(f"  Drawdown Stress: {regime.slow_regime.signals.drawdown_stress}")
    print(f"  Volatility Stress: {regime.slow_regime.signals.volatility_stress}")
    print(f"  Group Cap: {regime.slow_regime.group_cap}")
    print(f"  Cash Floor: {regime.slow_regime.cash_floor}")

    print(f"\nFast Risk-Off:")
    print(f"  Active: {regime.fast_risk_off.is_active}")
    print(f"  Price Shock: {regime.fast_risk_off.price_shock}")
    print(f"  Volatility Shock: {regime.fast_risk_off.volatility_shock}")

    print(f"\nEffective Constraints:")
    print(f"  State: {regime.effective_state}")
    print(f"  Group Cap: {regime.effective_group_cap}")
    print(f"  Cash Floor: {regime.effective_cash_floor}")

    print(f"\n{'='*60}")
    print("[PASS] Market regime detection test complete!")
