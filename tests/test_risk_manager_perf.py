import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.config_loader import load_config
from src.strategies.adaptive_rotation.risk_manager import (
    PositionState,
    RiskManager,
    activate_cooldown,
    check_absolute_stop,
    check_position_stops,
    check_trailing_stop,
    is_symbol_in_cooldown,
    update_position_peaks,
)


def test_absolute_and_trailing_stops_handle_zero_negative_and_non_finite_prices():
    # Zero / negative / non-finite reference prices must never raise ZeroDivisionError
    for bad_ref in (0.0, -100.0, float("nan"), float("inf"), float("-inf"), True):
        triggered, loss = check_absolute_stop(bad_ref, 90.0, -0.05)
        assert triggered is False
        assert math.isnan(loss)

        triggered_t, loss_t = check_trailing_stop(bad_ref, 90.0, -0.10)
        assert triggered_t is False
        assert math.isnan(loss_t)

    # Negative / non-finite current price or threshold returns (False, nan)
    for bad_cur in (-1.0, float("nan"), float("inf"), float("-inf"), True):
        triggered, loss = check_absolute_stop(100.0, bad_cur, -0.05)
        assert triggered is False
        assert math.isnan(loss)

        triggered_t, loss_t = check_trailing_stop(110.0, bad_cur, -0.10)
        assert triggered_t is False
        assert math.isnan(loss_t)

    for bad_thr in (float("nan"), float("inf"), float("-inf"), True):
        triggered, loss = check_absolute_stop(100.0, 90.0, bad_thr)
        assert triggered is False
        assert math.isnan(loss)

    # Bankruptcy price current_price == 0.0 is a valid -100% total loss and triggers stop
    triggered, loss = check_absolute_stop(100.0, 0.0, -0.05)
    assert triggered is True
    assert loss == pytest.approx(-1.0)

    triggered_t, loss_t = check_trailing_stop(110.0, 0.0, -0.10)
    assert triggered_t is True
    assert loss_t == pytest.approx(-1.0)


def test_check_position_stops_priority_and_corrupted_reference_isolation():
    dt = pd.Timestamp("2024-02-01")

    # Both triggered -> absolute takes priority
    pos = PositionState("AAPL", dt, 100.0, 110.0, dt)
    sig = check_position_stops("AAPL", pos, 94.0, dt, -0.05, -0.10)
    assert sig is not None
    assert sig.trigger_type == "absolute"
    assert sig.loss_from_entry_pct == pytest.approx(-0.06)
    assert sig.loss_from_peak_pct == pytest.approx((94.0 - 110.0) / 110.0)

    # Corrupted peak_price == 0.0 must NOT crash when absolute stop triggers
    pos_bad_peak = PositionState("AAPL", dt, 100.0, 0.0, dt)
    sig_abs = check_position_stops("AAPL", pos_bad_peak, 94.0, dt, -0.05, -0.10)
    assert sig_abs is not None
    assert sig_abs.trigger_type == "absolute"
    assert math.isnan(sig_abs.loss_from_peak_pct)

    # Corrupted entry_price == 0.0 must NOT crash when trailing stop triggers
    pos_bad_entry = PositionState("AAPL", dt, 0.0, 110.0, dt)
    sig_trail = check_position_stops("AAPL", pos_bad_entry, 95.0, dt, -0.05, -0.10)
    assert sig_trail is not None
    assert sig_trail.trigger_type == "trailing"
    assert math.isnan(sig_trail.loss_from_entry_pct)
    assert sig_trail.loss_from_peak_pct == pytest.approx((95.0 - 110.0) / 110.0)

    # Non-finite current price returns None
    assert check_position_stops("AAPL", pos, float("nan"), dt, -0.05, -0.10) is None
    assert check_position_stops("AAPL", pos, float("inf"), dt, -0.05, -0.10) is None


def test_update_peak_rejects_non_finite_and_non_positive_and_repairs_bad_peak():
    dt = pd.Timestamp("2024-02-01")
    pos = PositionState("AAPL", dt, 100.0, 100.0, dt)

    # +inf / NaN / 0 / negative must never poison peak_price
    for bad in (float("inf"), float("-inf"), float("nan"), 0.0, -50.0, True):
        assert pos.update_peak(bad, dt) is False
        assert pos.peak_price == 100.0
        assert pos.peak_date == dt

    # Higher finite price updates peak
    dt2 = pd.Timestamp("2024-02-08")
    assert pos.update_peak(115.0, dt2) is True
    assert pos.peak_price == 115.0
    assert pos.peak_date == dt2

    # Equal/lower price does not update
    assert pos.update_peak(115.0, pd.Timestamp("2024-02-15")) is False
    assert pos.peak_date == dt2

    # Corrupted initial peak is safely repaired by a valid positive finite price
    bad_pos = PositionState("MSFT", dt, 100.0, float("nan"), dt)
    assert bad_pos.update_peak(99.0, dt2) is True
    assert bad_pos.peak_price == 99.0
    assert bad_pos.peak_date == dt2


def test_cooldown_timezone_safety_peak_freeze_expiry_and_zero_weeks():
    dt_tz = pd.Timestamp("2024-02-01", tz="America/New_York")
    dt_naive = pd.Timestamp("2024-02-01")
    cd_until_tz = activate_cooldown("AAPL", dt_tz, cooldown_weeks=2)
    assert cd_until_tz == pd.Timestamp("2024-02-15", tz="America/New_York")
    assert cd_until_tz.tzinfo is not None

    # Mixed tz-naive vs tz-aware cooldown comparison must not raise TypeError
    assert is_symbol_in_cooldown("AAPL", {"AAPL": pd.Timestamp("2024-02-15", tz="UTC")}, dt_naive) is True
    assert is_symbol_in_cooldown("AAPL", {"AAPL": pd.Timestamp("2024-02-01", tz="UTC")}, dt_naive) is False
    assert is_symbol_in_cooldown("AAPL", {"AAPL": pd.NaT}, dt_naive) is False

    # Cross-timezone tz-aware comparisons must compare exact UTC instants (not stripped wall clock)
    # 2024-02-15 01:00 UTC == 2024-02-14 20:00 EST -> 4h BEFORE 2024-02-15 00:00 EST -> still in cooldown
    assert (
        is_symbol_in_cooldown(
            "AAPL",
            {"AAPL": pd.Timestamp("2024-02-15 00:00:00", tz="America/New_York")},
            pd.Timestamp("2024-02-15 01:00:00", tz="UTC"),
        )
        is True
    )
    # 2024-02-14 20:00 EST == 2024-02-15 01:00 UTC -> 1h AFTER 2024-02-15 00:00 UTC -> cooldown expired
    assert (
        is_symbol_in_cooldown(
            "AAPL",
            {"AAPL": pd.Timestamp("2024-02-15 00:00:00", tz="UTC")},
            pd.Timestamp("2024-02-14 20:00:00", tz="America/New_York"),
        )
        is False
    )

    pos_cd = PositionState("AAPL", dt_naive, 100.0, 110.0, dt_naive)
    pos_cd.in_cooldown = True
    pos_cd.cooldown_until = pd.Timestamp("2024-02-15")
    assert pos_cd.is_in_cooldown(pd.Timestamp("2024-02-14 23:59:59", tz="UTC")) is True
    assert pos_cd.is_in_cooldown(pd.Timestamp("2024-02-15 00:00:00", tz="UTC")) is False

    # Cooldown position peak_price must NOT be updated even when market price exceeds peak during cooldown
    rm = RiskManager(absolute_threshold=-0.05, trailing_threshold=-0.10, cooldown_weeks=2)

    res_during = rm.check_stops({"AAPL": pos_cd}, {"AAPL": 150.0}, pd.Timestamp("2024-02-08"))
    assert len(res_during.triggered_stops) == 0
    assert "AAPL" in res_during.cooldowns_active
    assert res_during.updated_positions["AAPL"].peak_price == 110.0  # frozen at 110.0 despite 150.0 price
    assert res_during.updated_positions["AAPL"].in_cooldown is True

    # On exact cooldown_until boundary (2024-02-15), cooldown expires and stale flag is cleared
    res_after = rm.check_stops({"AAPL": pos_cd}, {"AAPL": 108.0}, pd.Timestamp("2024-02-15"))
    assert len(res_after.triggered_stops) == 0
    assert "AAPL" not in res_after.cooldowns_active
    assert res_after.updated_positions["AAPL"].in_cooldown is False
    assert res_after.updated_positions["AAPL"].cooldown_until is None
    assert res_after.updated_positions["AAPL"].peak_price == 110.0

    # Input PositionState must remain completely unmutated
    assert pos_cd.in_cooldown is True
    assert pos_cd.cooldown_until == pd.Timestamp("2024-02-15")

    # cooldown_weeks == 0 triggers stop without setting stale in_cooldown
    rm0 = RiskManager(absolute_threshold=-0.05, trailing_threshold=-0.10, cooldown_weeks=0)
    pos_ok = rm0.create_position("MSFT", dt_naive, 100.0)
    res0 = rm0.check_stops({"MSFT": pos_ok}, {"MSFT": 90.0}, dt_naive)
    assert len(res0.triggered_stops) == 1
    assert res0.updated_positions["MSFT"].in_cooldown is False
    assert "MSFT" not in res0.cooldowns_active


def test_review_regressions_update_peak_atomicity_position_guards_and_complex_rejection():
    dt = pd.Timestamp("2024-02-01")

    # 1. PositionState.update_peak must validate current_date BEFORE mutating peak_price/peak_date
    pos = PositionState("AAPL", dt, 100.0, 110.0, dt)
    with pytest.raises(ValueError):
        pos.update_peak(150.0, pd.NaT)
    assert pos.peak_price == 110.0
    assert pos.peak_date == dt

    # 2. check_position_stops must reject bool/None/complex thresholds and bool entry/peak prices
    pos_gain = PositionState("AAPL", dt, 100.0, 100.0, dt)
    assert check_position_stops("AAPL", pos_gain, 150.0, dt, True, -0.10) is None
    assert check_position_stops("AAPL", pos_gain, 98.0, dt, None, -0.10) is None
    assert check_position_stops("AAPL", pos_gain, 98.0, dt, -0.05, None) is None
    assert check_position_stops("AAPL", pos_gain, 50.0, dt, None, -0.10).trigger_type == "trailing"
    assert check_position_stops("AAPL", pos_gain, 98.0, dt, np.complex128(-0.01), -0.10) is None
    assert check_position_stops("AAPL", pos_gain, 50.0, dt, np.complex128(-0.05), -0.10).trigger_type == "trailing"
    pos_bool_entry = PositionState("AAPL", dt, True, 100.0, dt)
    assert check_position_stops("AAPL", pos_bool_entry, 96.0, dt, -0.05, -0.10) is None
    pos_bool_peak = PositionState("AAPL", dt, 100.0, True, dt)
    assert check_position_stops("AAPL", pos_bool_peak, 96.0, dt, -0.05, -0.05) is None

    # 3. Complex scalars rejected cleanly across validators and stop checks (no TypeError on float())
    for bad_complex in (np.complex64(1 + 2j), np.complex128(-0.05)):
        trig_a, loss_a = check_absolute_stop(bad_complex, 90.0, -0.05)
        assert trig_a is False and math.isnan(loss_a)
        trig_c, loss_c = check_trailing_stop(100.0, 90.0, bad_complex)
        assert trig_c is False and math.isnan(loss_c)
        with pytest.raises(ValueError):
            RiskManager(absolute_threshold=bad_complex)
        with pytest.raises(ValueError):
            RiskManager(cooldown_weeks=bad_complex)
        with pytest.raises(ValueError):
            activate_cooldown("AAPL", dt, bad_complex)
        assert pos.update_peak(bad_complex, dt) is False

    # 4. Cross-timezone cooldown comparison inside RiskManager.check_stops respects exact UTC instant
    rm = RiskManager(absolute_threshold=-0.25, trailing_threshold=-0.10, cooldown_weeks=2)
    pos_ny = rm.create_position("AAPL", pd.Timestamp("2024-02-01", tz="America/New_York"), 100.0)
    assert pos_ny.entry_date.tzinfo is not None
    pos_ny.in_cooldown = True
    pos_ny.cooldown_until = pd.Timestamp("2024-02-15 00:00:00", tz="America/New_York")
    # 2024-02-15 01:00 UTC == 2024-02-14 20:00 EST -> MUST remain in cooldown
    res_still = rm.check_stops({"AAPL": pos_ny}, {"AAPL": 80.0}, pd.Timestamp("2024-02-15 01:00:00", tz="UTC"))
    assert len(res_still.triggered_stops) == 0
    assert "AAPL" in res_still.cooldowns_active
    assert res_still.updated_positions["AAPL"].in_cooldown is True
    assert res_still.updated_positions["AAPL"].peak_price == 100.0
    # 2024-02-15 06:00 UTC == 2024-02-15 01:00 EST -> cooldown expired -> trailing stop triggers
    res_done = rm.check_stops({"AAPL": pos_ny}, {"AAPL": 80.0}, pd.Timestamp("2024-02-15 06:00:00", tz="UTC"))
    assert len(res_done.triggered_stops) == 1
    assert res_done.triggered_stops[0].trigger_type == "trailing"



def test_validation_and_from_config_respects_enabled_flags():
    with pytest.raises(ValueError):
        RiskManager(absolute_threshold=0.01)
    with pytest.raises(ValueError):
        RiskManager(trailing_threshold=float("nan"))
    with pytest.raises(ValueError):
        RiskManager(cooldown_weeks=-1)
    with pytest.raises(ValueError):
        RiskManager(cooldown_weeks=True)
    with pytest.raises(ValueError):
        activate_cooldown("AAPL", "2024-02-01", -1)

    rm = RiskManager()
    with pytest.raises(ValueError):
        rm.create_position("AAPL", "2024-02-01", 0.0)
    with pytest.raises(ValueError):
        rm.create_position("AAPL", "2024-02-01", float("inf"))

    # from_config honors disabled stop rules
    cfg_path = Path(__file__).parents[1] / "src" / "strategies" / "AdaptiveRotationConf_v1.2.2.yaml"
    cfg = load_config(str(cfg_path))
    cfg.stop_loss.absolute.enabled = False
    cfg.stop_loss.trailing.enabled = True
    rm_cfg = RiskManager.from_config(cfg)
    assert rm_cfg.absolute_enabled is False
    assert rm_cfg.trailing_enabled is True

    dt = pd.Timestamp("2024-02-01")
    pos = rm_cfg.create_position("AAPL", dt, 100.0)
    # -6% from entry/peak does NOT trigger trailing (-10%), and absolute (-5%) is disabled
    res_abs_only = rm_cfg.check_stops({"AAPL": pos}, {"AAPL": 94.0}, dt)
    assert len(res_abs_only.triggered_stops) == 0
    # -20% triggers trailing (-10%) even with absolute disabled
    res_trail = rm_cfg.check_stops({"AAPL": pos}, {"AAPL": 80.0}, dt)
    assert len(res_trail.triggered_stops) == 1
    assert res_trail.triggered_stops[0].trigger_type == "trailing"


def test_check_stops_and_update_peaks_exact_equivalence_and_immutability():
    rm = RiskManager(absolute_threshold=-0.05, trailing_threshold=-0.10, cooldown_weeks=2)
    rng = np.random.default_rng(7)
    n = 200
    dates = pd.date_range("2022-01-07", periods=40, freq="W-FRI")
    syms = [f"SYM{i:03d}" for i in range(n)]
    positions = {
        s: rm.create_position(s, dates[0], float(100.0 + rng.uniform(-10.0, 10.0)))
        for s in syms
    }
    orig_entry = {s: (p.entry_price, p.peak_price, p.in_cooldown, p.cooldown_until) for s, p in positions.items()}

    cur_positions = positions
    for dt in dates:
        px = {s: float(90.0 + rng.uniform(0.0, 30.0)) for s in syms}
        # Reference two-pass check using standalone helpers
        ref_peaks = update_position_peaks(cur_positions, px, dt)
        expected_stops = []
        for s, p in ref_peaks.items():
            if p.is_in_cooldown(dt):
                continue
            sig = check_position_stops(s, p, px[s], dt, rm.absolute_threshold, rm.trailing_threshold)
            if sig is not None:
                expected_stops.append(s)

        res = rm.check_stops(cur_positions, px, dt)
        assert res.get_stopped_symbols() == expected_stops
        cur_positions = res.updated_positions

    # Original input positions must never have been mutated
    for s, snap in orig_entry.items():
        p = positions[s]
        assert (p.entry_price, p.peak_price, p.in_cooldown, p.cooldown_until) == snap


def test_review_regression_check_stops_guards_bool_none_complex_entry_peak_and_thresholds():
    dt = pd.Timestamp("2024-02-01")

    # 1. bool entry_price must NOT be treated as $1.00 -> matches check_position_stops (no stop)
    pos1 = PositionState("AAPL", dt, entry_price=True, peak_price=100.0, peak_date=dt)
    rm1 = RiskManager(-0.05, -0.999)
    assert check_position_stops("AAPL", pos1, 0.5, dt, -0.05, -0.999) is None
    res1 = rm1.check_stops({"AAPL": pos1}, {"AAPL": 0.5}, dt)
    assert res1.triggered_stops == []

    # 2. None entry_price must isolate entry loss and still trigger trailing stop (no TypeError)
    pos2 = PositionState("AAPL", dt, entry_price=None, peak_price=100.0, peak_date=dt)
    rm2 = RiskManager(-0.05, -0.10)
    sig2 = check_position_stops("AAPL", pos2, 80.0, dt, -0.05, -0.10)
    res2 = rm2.check_stops({"AAPL": pos2}, {"AAPL": 80.0}, dt)
    assert len(res2.triggered_stops) == 1
    assert res2.triggered_stops[0].trigger_type == "trailing"
    assert math.isnan(res2.triggered_stops[0].loss_from_entry_pct)
    assert sig2 is not None and sig2.trigger_type == "trailing"

    # 3. np.complex128 peak_price must be repaired safely (no TypeError), matching update_position_peaks
    pos3 = PositionState("AAPL", dt, entry_price=100.0, peak_price=np.complex128(100), peak_date=dt)
    rm3 = RiskManager()
    upd3 = update_position_peaks({"AAPL": pos3}, {"AAPL": 90.0}, dt)
    assert upd3["AAPL"].peak_price == 90.0
    sig3 = check_position_stops("AAPL", upd3["AAPL"], 90.0, dt, -0.05, -0.10)
    res3 = rm3.check_stops({"AAPL": pos3}, {"AAPL": 90.0}, dt)
    assert sig3 is not None and sig3.trigger_type == "absolute"
    assert len(res3.triggered_stops) == 1
    assert res3.triggered_stops[0].trigger_type == "absolute"
    assert res3.triggered_stops[0].peak_price == 90.0
    assert res3.updated_positions["AAPL"].peak_price == 90.0

    # 4. Mutated non-float/bool/None/complex thresholds on RiskManager are guarded safely
    rm_mut = RiskManager(-0.05, -0.10)
    rm_mut.absolute_threshold = True
    rm_mut.trailing_threshold = None
    pos_ok = rm_mut.create_position("MSFT", dt, 100.0)
    res_mut = rm_mut.check_stops({"MSFT": pos_ok}, {"MSFT": 50.0}, dt)
    assert res_mut.triggered_stops == []

