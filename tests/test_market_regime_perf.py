"""Regression and equivalence tests for market_regime persistence, boundaries, and vectorization."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.config_loader import load_config
from src.strategies.adaptive_rotation.market_regime import (
    FastRiskOffResult,
    SlowRegimeState,
    check_fast_risk_off_exit,
    check_regime_persistence,
    compute_slow_regime_signals,
    detect_market_regime,
    detect_price_shock,
    detect_slow_regime,
    detect_volatility_shock,
    update_fast_risk_off_state,
)
from src.strategies.adaptive_rotation.utils.robust_stats import robust_zscore


def _load_default_config():
    cfg_path = Path(__file__).parents[1] / "src" / "strategies" / "AdaptiveRotationConf_v1.2.2.yaml"
    return load_config(str(cfg_path))


def test_check_regime_persistence_boundaries():
    """Verify persistence_weeks=1, >1, <=0, and None previous_states semantics."""
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, [], persistence_weeks=0) is False
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, [], persistence_weeks=-2) is False
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, [], persistence_weeks=1) is True
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, None, persistence_weeks=1) is True
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, None, persistence_weeks=2) is False

    # persistence_weeks=2 requires 1 matching previous week
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, [], 2) is False
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, [SlowRegimeState.NEUTRAL], 2) is False
    assert check_regime_persistence(SlowRegimeState.RISK_OFF, [SlowRegimeState.RISK_OFF], 2) is True

    # persistence_weeks=3 checks most recent 2 previous states, ignoring older non-matching ones
    assert check_regime_persistence(
        SlowRegimeState.RISK_OFF,
        [SlowRegimeState.RISK_OFF, SlowRegimeState.NEUTRAL, SlowRegimeState.RISK_OFF],
        3,
    ) is False
    assert check_regime_persistence(
        SlowRegimeState.RISK_OFF,
        [SlowRegimeState.RISK_OFF, SlowRegimeState.RISK_OFF, SlowRegimeState.NEUTRAL],
        3,
    ) is True


def test_price_shock_and_exit_zero_negative_and_nan_prices():
    """Non-positive or NaN prices never divide by zero, invert sign, or falsely trigger shocks/exits."""
    dates = pd.bdate_range("2024-01-02", periods=10)

    for bad_past in (0.0, -10.0, float("nan"), float("inf")):
        s = pd.Series([100.0, bad_past, 100.0, 100.0, 105.0], index=dates[:5])
        is_shock, ret = detect_price_shock(s, dates[4], lookback_days=3, threshold=-0.03)
        assert is_shock is False
        assert ret == 0.0

    # Non-positive lookback_days must never read future bars
    s_valid = pd.Series([100.0, 90.0, 80.0, 70.0, 60.0], index=dates[:5])
    assert detect_price_shock(s_valid, dates[4], lookback_days=0, threshold=-0.03) == (False, 0.0)
    assert detect_price_shock(s_valid, dates[4], lookback_days=-2, threshold=-0.03) == (False, 0.0)

    # Exit check must not divide by zero or falsely exit on zero/negative/NaN past_price
    s_zero = pd.Series([100.0, 0.0, 100.0, 100.0, 105.0], index=dates[:5])
    assert check_fast_risk_off_exit(s_zero, dates[4], dates[0], duration_days=10) == (False, "active")
    s_neg = pd.Series([100.0, -5.0, 100.0, 100.0, 105.0], index=dates[:5])
    assert check_fast_risk_off_exit(s_neg, dates[4], dates[0], duration_days=10) == (False, "active")
    s_nan = pd.Series([100.0, float("nan"), 100.0, 100.0, 105.0], index=dates[:5])
    assert check_fast_risk_off_exit(s_nan, dates[4], dates[0], duration_days=10) == (False, "active")


def test_slow_regime_and_vol_shock_edge_boundaries():
    """Verify drawdown_weeks=0, zero peak, lookback_years=0, and exact len==window delta VIX boundary."""
    cfg = _load_default_config()
    dates_w = pd.date_range("2020-01-03", periods=200, freq="W-FRI")
    spx_w = pd.Series(np.linspace(2000.0, 3000.0, 200), index=dates_w)
    vix_w = pd.Series(np.full(200, 18.0), index=dates_w)

    # drawdown_weeks=0 must not trigger Python [-0:] full-series slice
    sig = compute_slow_regime_signals(spx_w, vix_w, dates_w[-1], drawdown_weeks=0)
    assert sig.drawdown_stress is False
    assert sig.spx_drawdown_13w == 0.0

    # Zero peak across the entire drawdown window does not divide by zero or trigger drawdown stress
    spx_zero = spx_w.copy()
    spx_zero.iloc[-13:] = 0.0
    sig_zero = compute_slow_regime_signals(spx_zero, vix_w, dates_w[-1], drawdown_weeks=13)
    assert sig_zero.spx_drawdown_13w == 0.0
    assert sig_zero.drawdown_stress is False

    # detect_volatility_shock: lookback_years=0 and exact len==252 (len==window -> delta_vix_z == 0.0)
    dates_d = pd.bdate_range("2022-01-03", periods=300)
    vix_d = pd.Series(np.linspace(15.0, 35.0, 300), index=dates_d)
    vix_d.iloc[-1] = 80.0
    assert detect_volatility_shock(vix_d, dates_d[-1], lookback_years=0) == (False, 0.0, 0.0)

    # Exactly 252 observations: vix_z is valid, vix.diff() has only 251 finite values -> delta_vix_z = 0.0
    vix_252 = vix_d.iloc[:252]
    is_shock_252, vz_252, ddz_252 = detect_volatility_shock(vix_252, vix_252.index[-1], lookback_years=3)
    ref_vz_252 = float(robust_zscore(vix_252, window=252, center_metric="median").iloc[-1])
    assert np.isfinite(vz_252)
    assert vz_252 == pytest.approx(ref_vz_252, rel=1e-12, abs=1e-12)
    assert ddz_252 == 0.0
    assert is_shock_252 is False

    # 253 observations with lookback_years=1 (w=min(252, 253)=252, so vix_count == w + 1):
    # vix.diff().tail(252) has all 252 finite values -> delta_vix_z is computed (capped at 10.0 when MAD==0)
    vix_253 = vix_d.iloc[:253].copy()
    vix_253.iloc[-1] = 80.0
    is_shock_253, vz_253, ddz_253 = detect_volatility_shock(vix_253, vix_253.index[-1], lookback_years=1)
    w_arr = vix_253.to_numpy()[-252:]
    med_v = float(np.median(w_arr))
    mad_v = float(np.median(np.abs(w_arr - med_v)))
    ref_vz_253 = (w_arr[-1] - med_v) / mad_v
    assert vz_253 == pytest.approx(ref_vz_253, rel=1e-12, abs=1e-12)
    assert ddz_253 == pytest.approx(10.0, rel=1e-12, abs=1e-12)
    assert is_shock_253 is True

    # Noisy 253 observations: exact match against window MAD Z-score for both VIX and delta-VIX
    rng = np.random.default_rng(7)
    vix_noisy = pd.Series(np.clip(18.0 + rng.normal(0.0, 2.0, 253), 10.0, 50.0), index=dates_d[:253])
    vix_noisy.iloc[-2] = 22.0
    vix_noisy.iloc[-1] = 75.0
    is_s, vz_n, ddz_n = detect_volatility_shock(vix_noisy, vix_noisy.index[-1], lookback_years=1)
    wn = vix_noisy.to_numpy()[-252:]
    dwn = np.diff(vix_noisy.to_numpy())[-252:]
    ref_vz_n = (wn[-1] - np.median(wn)) / np.median(np.abs(wn - np.median(wn)))
    ref_ddz_n = (dwn[-1] - np.median(dwn)) / np.median(np.abs(dwn - np.median(dwn)))
    assert vz_n == pytest.approx(ref_vz_n, rel=1e-12, abs=1e-12)
    assert ddz_n == pytest.approx(ref_ddz_n, rel=1e-12, abs=1e-12)
    assert is_s is True


def test_no_future_leakage_and_exact_equivalence_and_state_transitions():
    """Mutating future bars beyond as_of_date cannot alter signals; outputs match robust_zscore reference."""
    cfg = _load_default_config()
    rng = np.random.default_rng(2027)
    n_d = 900
    n_w = 260
    dates_d = pd.bdate_range("2021-01-04", periods=n_d)
    dates_w = pd.date_range("2019-01-04", periods=n_w, freq="W-FRI")

    spx_w = pd.Series(3000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n_w))), index=dates_w)
    vix_w = pd.Series(np.clip(18.0 + rng.normal(0.0, 4.0, n_w), 9.5, 80.0), index=dates_w)
    spx_d = pd.Series(3000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, n_d))), index=dates_d)
    qqq_d = pd.Series(200.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n_d))), index=dates_d)
    vix_d = pd.Series(np.clip(18.0 + rng.normal(0.0, 4.0, n_d), 9.5, 80.0), index=dates_d)

    cutoff_idx = 800
    cutoff_date = dates_d[cutoff_idx]
    base = detect_market_regime(spx_w, vix_w, spx_d, qqq_d, vix_d, cutoff_date, cfg)

    # Massively perturb all future bars strictly after cutoff_date
    spx_w_fut = spx_w.copy()
    vix_w_fut = vix_w.copy()
    spx_w_fut[spx_w_fut.index > cutoff_date] = 1.0
    vix_w_fut[vix_w_fut.index > cutoff_date] = 99.0
    spx_d_fut = spx_d.copy()
    qqq_d_fut = qqq_d.copy()
    vix_d_fut = vix_d.copy()
    spx_d_fut[spx_d_fut.index > cutoff_date] = 1.0
    qqq_d_fut[qqq_d_fut.index > cutoff_date] = 1.0
    vix_d_fut[vix_d_fut.index > cutoff_date] = 99.0

    perturbed = detect_market_regime(
        spx_w_fut, vix_w_fut, spx_d_fut, qqq_d_fut, vix_d_fut, cutoff_date, cfg
    )
    assert perturbed.effective_state == base.effective_state
    assert perturbed.effective_group_cap == base.effective_group_cap
    assert perturbed.effective_cash_floor == base.effective_cash_floor
    assert perturbed.slow_regime.signals.vix_z_score == pytest.approx(base.slow_regime.signals.vix_z_score, abs=1e-12)
    assert perturbed.fast_risk_off.is_active == base.fast_risk_off.is_active

    # Exact match against full robust_zscore reference
    vix_w_cut = vix_w[vix_w.index <= cutoff_date]
    w_vix = min(cfg.market_regime.slow_regime.volatility.vix_lookback_years * 52, len(vix_w_cut))
    ref_slow_vz = float(robust_zscore(vix_w_cut, window=w_vix, center_metric="median").iloc[-1])
    assert base.slow_regime.signals.vix_z_score == pytest.approx(ref_slow_vz, rel=1e-12, abs=1e-12)

    vix_d_cut = vix_d[vix_d.index <= cutoff_date]
    is_shock, vz, ddz = detect_volatility_shock(vix_d_cut, cutoff_date)
    w_d = min(3 * 252, len(vix_d_cut))
    ref_vz = float(robust_zscore(vix_d_cut, window=w_d, center_metric="median").iloc[-1])
    ref_ddz = float(robust_zscore(vix_d_cut.diff(), window=w_d, center_metric="median").iloc[-1])
    assert vz == pytest.approx(ref_vz, rel=1e-12, abs=1e-12)
    assert ddz == pytest.approx(ref_ddz, rel=1e-12, abs=1e-12)

    # Fast risk-off lifecycle: trigger -> stay active -> recovery / duration expiry
    spx_crash = spx_d.copy()
    spx_crash.iloc[800:806] = spx_crash.iloc[799] * np.array([0.99, 0.98, 0.97, 0.96, 0.95, 0.94])
    qqq_crash = qqq_d.copy()
    qqq_crash.iloc[800:806] = qqq_crash.iloc[799] * np.array([0.99, 0.98, 0.97, 0.96, 0.95, 0.94])

    st0 = update_fast_risk_off_state(spx_crash, qqq_crash, vix_d, dates_d[802], cfg, None)
    assert st0.is_active is True
    assert st0.trigger_date == dates_d[802]
    assert st0.price_shock is True

    # 1 day later: still active, days_remaining decremented by 1
    st1 = update_fast_risk_off_state(spx_crash, qqq_crash, vix_d, dates_d[803], cfg, st0)
    assert st1.is_active is True
    assert st1.days_remaining == cfg.fast_risk_off.behavior.duration_days - 1

    # Recovery exit once >= 3 post-trigger days exist and recovery > +1%
    spx_rec = spx_crash.copy()
    spx_rec.iloc[805] = spx_rec.iloc[803] * 1.05
    st2 = update_fast_risk_off_state(spx_rec, qqq_crash, vix_d, dates_d[805], cfg, st1)
    assert st2.is_active is False
    assert st2.metadata.get("exit_reason") == "recovery"

    # Duration expiry exits fast risk-off even without price recovery
    st_dur = update_fast_risk_off_state(
        spx_crash, qqq_crash, vix_d, dates_d[802 + cfg.fast_risk_off.behavior.duration_days], cfg, st0
    )
    assert st_dur.is_active is False
    assert st_dur.metadata.get("exit_reason") == "duration_expired"

    # Slow regime persistence transitions
    sr1 = detect_slow_regime(spx_w, vix_w, cutoff_date, cfg, previous_states=[])
    sr2 = detect_slow_regime(spx_w, vix_w, cutoff_date, cfg, previous_states=[sr1.state])
    assert sr1.is_persistent is (cfg.market_regime.slow_regime.persistence_weeks <= 1)
    assert sr2.is_persistent is True
    assert sr2.metadata["consecutive_weeks"] == 2
