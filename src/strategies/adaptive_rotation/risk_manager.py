"""
Risk Manager
============

Manages stop-loss rules for positions in the portfolio.

Key Features:
- Absolute stop-loss (e.g., -5% from entry)
- Trailing stop-loss (e.g., -10% from peak)
- Cooldown period after stop-loss
- Position tracking (entry price, peak price)

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date as _date, datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .config_loader import AdaptiveRotationConfig


DateLike = Union[str, _date, datetime, pd.Timestamp, np.datetime64]
_INF = math.inf
_NAN = math.nan
_MISSING = object()


def _normalize_timestamp(value: DateLike) -> pd.Timestamp:
    """Normalize a scalar date-like value to a tz-naive pd.Timestamp."""
    if type(value) is pd.Timestamp:
        if pd.isna(value):
            raise ValueError(f"Invalid timestamp value: {value!r}")
        if value.tzinfo is not None:
            return value.tz_localize(None)
        return value

    if value is None or isinstance(value, (list, tuple, set, dict, np.ndarray, pd.Index, pd.Series)):
        raise ValueError(f"Expected a scalar date-like value, got {type(value).__name__}")

    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp value: {value!r}")
    if ts.tzinfo is not None:
        return ts.tz_localize(None)
    return ts


def _validate_cooldown_weeks(cooldown_weeks: Union[int, float]) -> float:
    """Validate non-negative finite cooldown duration in weeks."""
    if isinstance(cooldown_weeks, bool) or not isinstance(cooldown_weeks, (int, float, np.number)):
        raise ValueError(f"cooldown_weeks must be a non-negative number, got {cooldown_weeks!r}")
    weeks = float(cooldown_weeks)
    if not math.isfinite(weeks) or weeks < 0.0:
        raise ValueError(f"cooldown_weeks must be finite and >= 0, got {cooldown_weeks!r}")
    return weeks


def _validate_threshold(threshold: float, name: str) -> float:
    """Validate a finite non-positive stop-loss threshold."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number <= 0, got {threshold!r}")
    val = float(threshold)
    if not math.isfinite(val) or val > 0.0:
        raise ValueError(f"{name} must be finite and <= 0, got {threshold!r}")
    return val


def _is_valid_positive_price(value: object) -> bool:
    """Return True if value is a finite real number strictly greater than zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return False
    fval = float(value)
    return 0.0 < fval < _INF


# ============================================================================
# Data Classes
# ============================================================================

@dataclass(slots=True)
class StopLossSignal:
    """Stop-loss trigger signal"""
    symbol: str
    trigger_type: str          # "absolute" | "trailing"
    trigger_date: pd.Timestamp

    # Price levels
    entry_price: float
    current_price: float
    peak_price: float

    # Loss metrics
    loss_from_entry_pct: float     # (current - entry) / entry
    loss_from_peak_pct: float      # (current - peak) / peak

    # Threshold that was breached
    threshold_breached: float

    def __str__(self) -> str:
        return (
            f"StopLoss[{self.symbol}]: {self.trigger_type} "
            f"@ {self.current_price:.2f} "
            f"({self.loss_from_entry_pct:.2%} from entry, "
            f"{self.loss_from_peak_pct:.2%} from peak)"
        )


@dataclass(slots=True)
class PositionState:
    """State of a position for stop-loss tracking"""
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    peak_price: float
    peak_date: pd.Timestamp

    # Cooldown tracking
    in_cooldown: bool = False
    cooldown_until: Optional[pd.Timestamp] = None

    def update_peak(self, current_price: float, current_date: DateLike) -> bool:
        """
        Update peak price if current price is finite, positive, and higher.

        Returns:
            True if peak was updated
        """
        if isinstance(current_price, bool) or not isinstance(current_price, (int, float, np.number)):
            return False

        price = float(current_price)
        if not (0.0 < price < _INF):
            return False

        if not (0.0 < self.peak_price < _INF) or price > self.peak_price:
            self.peak_price = price
            self.peak_date = _normalize_timestamp(current_date)
            return True
        return False

    def is_in_cooldown(self, as_of_date: DateLike) -> bool:
        """Check if position is in cooldown period"""
        if not self.in_cooldown:
            return False

        if self.cooldown_until is None:
            return False

        cd_raw = self.cooldown_until
        if type(cd_raw) is pd.Timestamp:
            if pd.isna(cd_raw):
                return False
            cd_ts = cd_raw.tz_localize(None) if cd_raw.tzinfo is not None else cd_raw
        else:
            try:
                cd_ts = _normalize_timestamp(cd_raw)
            except ValueError:
                return False

        as_of_ts = _normalize_timestamp(as_of_date)
        return as_of_ts < cd_ts


@dataclass
class RiskCheckResult:
    """Result of risk check"""
    as_of_date: pd.Timestamp
    triggered_stops: List[StopLossSignal]
    updated_positions: Dict[str, PositionState]
    cooldowns_active: Dict[str, pd.Timestamp]  # symbol → cooldown_until

    def has_stops(self) -> bool:
        """Check if any stops were triggered"""
        return len(self.triggered_stops) > 0

    def get_stopped_symbols(self) -> List[str]:
        """Get list of symbols that triggered stops"""
        return [sig.symbol for sig in self.triggered_stops]


# ============================================================================
# Stop-Loss Logic
# ============================================================================

def check_absolute_stop(
    entry_price: float,
    current_price: float,
    threshold: float,
) -> Tuple[bool, float]:
    """
    Check if absolute stop-loss is triggered.

    Returns ``(False, nan)`` safely when ``entry_price <= 0``, ``current_price < 0``,
    any input is non-finite, or inputs are non-numeric.
    """
    if (
        isinstance(entry_price, bool)
        or isinstance(current_price, bool)
        or isinstance(threshold, bool)
        or not isinstance(entry_price, (int, float, np.number))
        or not isinstance(current_price, (int, float, np.number))
        or not isinstance(threshold, (int, float, np.number))
    ):
        return False, _NAN

    entry = float(entry_price)
    current = float(current_price)
    thr = float(threshold)

    if not (0.0 < entry < _INF) or not (0.0 <= current < _INF) or not (-_INF < thr < _INF):
        return False, _NAN

    loss_pct = (current - entry) / entry
    is_triggered = loss_pct <= thr
    return is_triggered, loss_pct


def check_trailing_stop(
    peak_price: float,
    current_price: float,
    threshold: float,
) -> Tuple[bool, float]:
    """
    Check if trailing stop-loss is triggered.

    Returns ``(False, nan)`` safely when ``peak_price <= 0``, ``current_price < 0``,
    any input is non-finite, or inputs are non-numeric.
    """
    if (
        isinstance(peak_price, bool)
        or isinstance(current_price, bool)
        or isinstance(threshold, bool)
        or not isinstance(peak_price, (int, float, np.number))
        or not isinstance(current_price, (int, float, np.number))
        or not isinstance(threshold, (int, float, np.number))
    ):
        return False, _NAN

    peak = float(peak_price)
    current = float(current_price)
    thr = float(threshold)

    if not (0.0 < peak < _INF) or not (0.0 <= current < _INF) or not (-_INF < thr < _INF):
        return False, _NAN

    loss_from_peak_pct = (current - peak) / peak
    is_triggered = loss_from_peak_pct <= thr
    return is_triggered, loss_from_peak_pct


def check_position_stops(
    symbol: str,
    position: PositionState,
    current_price: float,
    current_date: DateLike,
    absolute_threshold: float,
    trailing_threshold: float,
) -> Optional[StopLossSignal]:
    """
    Check both stop-loss rules for a single position.

    If both stops trigger, absolute takes priority. Each reference return is
    computed at most once, and invalid/non-positive reference prices are guarded
    without raising ZeroDivisionError.
    """
    if isinstance(current_price, bool) or not isinstance(current_price, (int, float, np.number)):
        return None

    price = float(current_price)
    if not (0.0 <= price < _INF):
        return None

    trigger_ts = _normalize_timestamp(current_date)

    entry = position.entry_price
    peak = position.peak_price

    loss_from_entry = (price - entry) / entry if (0.0 < entry < _INF) else _NAN
    loss_from_peak = (price - peak) / peak if (0.0 < peak < _INF) else _NAN

    abs_thr = float(absolute_threshold)
    if (-_INF < abs_thr < _INF) and loss_from_entry <= abs_thr:
        return StopLossSignal(
            symbol=symbol,
            trigger_type="absolute",
            trigger_date=trigger_ts,
            entry_price=entry,
            current_price=price,
            peak_price=peak,
            loss_from_entry_pct=loss_from_entry,
            loss_from_peak_pct=loss_from_peak,
            threshold_breached=abs_thr,
        )

    trail_thr = float(trailing_threshold)
    if (-_INF < trail_thr < _INF) and loss_from_peak <= trail_thr:
        return StopLossSignal(
            symbol=symbol,
            trigger_type="trailing",
            trigger_date=trigger_ts,
            entry_price=entry,
            current_price=price,
            peak_price=peak,
            loss_from_entry_pct=loss_from_entry,
            loss_from_peak_pct=loss_from_peak,
            threshold_breached=trail_thr,
        )

    return None


# ============================================================================
# Peak Price Management
# ============================================================================

def update_position_peaks(
    positions: Dict[str, PositionState],
    current_prices: Dict[str, float],
    current_date: DateLike,
) -> Dict[str, PositionState]:
    """
    Update peak prices for all positions without mutating input objects.
    """
    as_of_ts = _normalize_timestamp(current_date)
    updated_positions: Dict[str, PositionState] = {}
    price_get = current_prices.get
    pos_cls = PositionState
    inf = _INF
    missing = _MISSING

    for symbol, position in positions.items():
        peak = position.peak_price
        peak_date = position.peak_date

        raw_price = price_get(symbol, missing)
        if raw_price is not missing:
            if type(raw_price) is float:
                price = raw_price
                if 0.0 < price < inf and (not (0.0 < peak < inf) or price > peak):
                    peak = price
                    peak_date = as_of_ts
            elif not isinstance(raw_price, bool) and isinstance(raw_price, (int, np.floating, np.integer)):
                price = float(raw_price)
                if 0.0 < price < inf and (not (0.0 < peak < inf) or price > peak):
                    peak = price
                    peak_date = as_of_ts

        updated_positions[symbol] = pos_cls(
            position.symbol,
            position.entry_date,
            position.entry_price,
            peak,
            peak_date,
            position.in_cooldown,
            position.cooldown_until,
        )

    return updated_positions


# ============================================================================
# Cooldown Management
# ============================================================================

def activate_cooldown(
    symbol: str,
    trigger_date: DateLike,
    cooldown_weeks: Union[int, float],
) -> pd.Timestamp:
    """
    Activate cooldown period for a symbol.
    """
    weeks = _validate_cooldown_weeks(cooldown_weeks)
    trigger_ts = _normalize_timestamp(trigger_date)
    return trigger_ts + timedelta(weeks=weeks)


def is_symbol_in_cooldown(
    symbol: str,
    cooldowns: Dict[str, pd.Timestamp],
    as_of_date: DateLike,
) -> bool:
    """
    Check if symbol is in cooldown period.
    """
    cooldown_until = cooldowns.get(symbol)
    if cooldown_until is None:
        return False

    if type(cooldown_until) is pd.Timestamp:
        if pd.isna(cooldown_until):
            return False
        cd_ts = cooldown_until.tz_localize(None) if cooldown_until.tzinfo is not None else cooldown_until
    else:
        try:
            cd_ts = _normalize_timestamp(cooldown_until)
        except ValueError:
            return False

    as_of_ts = _normalize_timestamp(as_of_date)
    return as_of_ts < cd_ts


# ============================================================================
# High-Level API
# ============================================================================

class RiskManager:
    """
    Manages stop-loss rules and position risk.
    """

    def __init__(
        self,
        absolute_threshold: float = -0.05,
        trailing_threshold: float = -0.10,
        cooldown_weeks: Union[int, float] = 2,
        *,
        absolute_enabled: bool = True,
        trailing_enabled: bool = True,
    ):
        """
        Initialize risk manager.
        """
        self.absolute_threshold = _validate_threshold(absolute_threshold, "absolute_threshold")
        self.trailing_threshold = _validate_threshold(trailing_threshold, "trailing_threshold")
        self.cooldown_weeks = _validate_cooldown_weeks(cooldown_weeks)
        self.absolute_enabled = bool(absolute_enabled)
        self.trailing_enabled = bool(trailing_enabled)

    def check_stops(
        self,
        positions: Dict[str, PositionState],
        current_prices: Dict[str, float],
        as_of_date: DateLike,
    ) -> RiskCheckResult:
        """
        Check all positions for stop-loss triggers in a single pass.

        - Positions currently in cooldown do not have their peak prices updated
          and are not re-triggered.
        - Expired cooldown flags are cleared on the returned PositionState copies.
        - Non-finite or negative prices are ignored safely without corrupting peaks.
        - Input PositionState instances are never mutated.
        """
        as_of_ts = _normalize_timestamp(as_of_date)
        cooldown_delta = timedelta(weeks=self.cooldown_weeks)

        abs_thr = self.absolute_threshold
        trail_thr = self.trailing_threshold
        abs_ok = self.absolute_enabled and (-_INF < abs_thr < _INF)
        trail_ok = self.trailing_enabled and (-_INF < trail_thr < _INF)

        triggered_stops: List[StopLossSignal] = []
        updated_positions: Dict[str, PositionState] = {}
        cooldowns: Dict[str, pd.Timestamp] = {}

        price_get = current_prices.get
        pos_cls = PositionState
        stop_cls = StopLossSignal
        inf = _INF
        nan = _NAN
        missing = _MISSING

        for symbol, position in positions.items():
            entry = position.entry_price
            peak = position.peak_price
            peak_date = position.peak_date

            # Inline cooldown check first: skip peak updates and stop checks while active
            if position.in_cooldown:
                cd_raw = position.cooldown_until
                if cd_raw is not None:
                    if type(cd_raw) is pd.Timestamp and cd_raw.tzinfo is None and cd_raw == cd_raw:
                        cd_ts = cd_raw
                    elif type(cd_raw) is pd.Timestamp and pd.isna(cd_raw):
                        cd_ts = None
                    else:
                        try:
                            cd_ts = _normalize_timestamp(cd_raw)
                        except ValueError:
                            cd_ts = None

                    if cd_ts is not None and as_of_ts < cd_ts:
                        updated_positions[symbol] = pos_cls(
                            symbol,
                            position.entry_date,
                            entry,
                            peak,
                            peak_date,
                            True,
                            cd_ts,
                        )
                        cooldowns[symbol] = cd_ts
                        continue

            # Single price lookup with fast float path
            raw_price = price_get(symbol, missing)
            if raw_price is missing:
                updated_positions[symbol] = pos_cls(
                    symbol, position.entry_date, entry, peak, peak_date, False, None
                )
                continue

            if type(raw_price) is float:
                price = raw_price
            elif type(raw_price) is int or (not isinstance(raw_price, bool) and isinstance(raw_price, (np.floating, np.integer))):
                price = float(raw_price)
            else:
                updated_positions[symbol] = pos_cls(
                    symbol, position.entry_date, entry, peak, peak_date, False, None
                )
                continue

            if not (0.0 <= price < inf):
                updated_positions[symbol] = pos_cls(
                    symbol, position.entry_date, entry, peak, peak_date, False, None
                )
                continue

            # Update peak only on strictly positive finite prices
            if price > 0.0 and (not (0.0 < peak < inf) or price > peak):
                peak = price
                peak_date = as_of_ts

            if not (abs_ok or trail_ok):
                updated_positions[symbol] = pos_cls(
                    symbol, position.entry_date, entry, peak, peak_date, False, None
                )
                continue

            loss_from_entry = (price - entry) / entry if (0.0 < entry < inf) else nan
            loss_from_peak = (price - peak) / peak if (0.0 < peak < inf) else nan

            if abs_ok and loss_from_entry <= abs_thr:
                triggered_stops.append(
                    stop_cls(
                        symbol,
                        "absolute",
                        as_of_ts,
                        entry,
                        price,
                        peak,
                        loss_from_entry,
                        loss_from_peak,
                        abs_thr,
                    )
                )
                if cooldown_delta:
                    cooldown_until = as_of_ts + cooldown_delta
                    cooldowns[symbol] = cooldown_until
                    updated_positions[symbol] = pos_cls(
                        symbol, position.entry_date, entry, peak, peak_date, True, cooldown_until
                    )
                else:
                    updated_positions[symbol] = pos_cls(
                        symbol, position.entry_date, entry, peak, peak_date, False, None
                    )
            elif trail_ok and loss_from_peak <= trail_thr:
                triggered_stops.append(
                    stop_cls(
                        symbol,
                        "trailing",
                        as_of_ts,
                        entry,
                        price,
                        peak,
                        loss_from_entry,
                        loss_from_peak,
                        trail_thr,
                    )
                )
                if cooldown_delta:
                    cooldown_until = as_of_ts + cooldown_delta
                    cooldowns[symbol] = cooldown_until
                    updated_positions[symbol] = pos_cls(
                        symbol, position.entry_date, entry, peak, peak_date, True, cooldown_until
                    )
                else:
                    updated_positions[symbol] = pos_cls(
                        symbol, position.entry_date, entry, peak, peak_date, False, None
                    )
            else:
                updated_positions[symbol] = pos_cls(
                    symbol, position.entry_date, entry, peak, peak_date, False, None
                )

        return RiskCheckResult(
            as_of_date=as_of_ts,
            triggered_stops=triggered_stops,
            updated_positions=updated_positions,
            cooldowns_active=cooldowns,
        )

    def create_position(
        self,
        symbol: str,
        entry_date: DateLike,
        entry_price: float,
    ) -> PositionState:
        """
        Create a new position state with validated positive finite entry price.
        """
        if not _is_valid_positive_price(entry_price):
            raise ValueError(f"entry_price must be finite and > 0, got {entry_price!r}")
        ts = _normalize_timestamp(entry_date)
        price = float(entry_price)
        return PositionState(
            symbol=symbol,
            entry_date=ts,
            entry_price=price,
            peak_price=price,
            peak_date=ts,
        )

    @classmethod
    def from_config(cls, config: AdaptiveRotationConfig) -> "RiskManager":
        """
        Create risk manager from configuration.
        """
        cooldown_days = config.cooldown.after_stop_days
        cooldown_weeks = (cooldown_days + 6) // 7

        return cls(
            absolute_threshold=config.stop_loss.absolute.threshold,
            trailing_threshold=config.stop_loss.trailing.threshold,
            cooldown_weeks=cooldown_weeks,
            absolute_enabled=config.stop_loss.absolute.enabled,
            trailing_enabled=config.stop_loss.trailing.enabled,
        )


if __name__ == "__main__":
    """Quick test of risk management"""

    print("Testing Risk Management")
    print("=" * 60)

    risk_mgr = RiskManager(
        absolute_threshold=-0.05,
        trailing_threshold=-0.10,
        cooldown_weeks=2,
    )

    test_date = pd.Timestamp("2024-02-01")
    positions = {
        "AAPL": risk_mgr.create_position("AAPL", test_date, 100.0),
        "MSFT": risk_mgr.create_position("MSFT", test_date, 200.0),
    }
    positions["AAPL"].peak_price = 110.0

    print("\n[Test 1: Normal prices]")
    result = risk_mgr.check_stops(positions, {"AAPL": 105.0, "MSFT": 205.0}, test_date)
    assert len(result.triggered_stops) == 0
    print("  ✓ PASS")

    print("\n[Test 2: Absolute stop]")
    result = risk_mgr.check_stops(positions, {"AAPL": 94.0, "MSFT": 205.0}, test_date)
    assert len(result.triggered_stops) == 1
    assert result.triggered_stops[0].trigger_type == "absolute"
    print("  ✓ PASS")

    print("\n[Test 3: Trailing stop]")
    positions["AAPL"] = risk_mgr.create_position("AAPL", test_date, 100.0)
    positions["AAPL"].peak_price = 110.0
    result = risk_mgr.check_stops(positions, {"AAPL": 98.0, "MSFT": 205.0}, test_date)
    assert len(result.triggered_stops) == 1
    assert result.triggered_stops[0].trigger_type == "trailing"
    print("  ✓ PASS")

    print(f"\n{'=' * 60}")
    print("[PASS] Risk management test complete!")
