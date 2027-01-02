from datetime import date
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

from src.strategies.execution_engine import ExecutionManager


class _MockUniverseManager:
    def __init__(self, trading_calendar: pd.DatetimeIndex, universe_by_date=None, default_tickers=None):
        self.trading_calendar = trading_calendar
        self._by_date = universe_by_date or {}
        self._default = set(default_tickers or [])

    def get_universe(self, dt) -> set:
        ts = pd.Timestamp(dt).normalize()
        if ts in self._by_date:
            return set(self._by_date[ts])
        return set(self._default)

    def is_in_universe(self, tic, dt) -> bool:
        return tic in self.get_universe(dt)


class _RecordingLogger:
    def __init__(self):
        self.signals = []
        self.infos = []
        self.errors = []

    def log_signal(self, **kwargs):
        self.signals.append(kwargs)

    def log_info(self, msg):
        self.infos.append(msg)

    def log_error(self, msg):
        self.errors.append(msg)


def test_should_rebalance_weekly_cross_year_iso_weeks():
    cal = mcal.get_calendar("NYSE").valid_days("2019-01-01", "2026-12-31", tz="UTC").tz_localize(None).normalize()
    umgr = _MockUniverseManager(cal)
    em = ExecutionManager(umgr, rebalance_freq="W")

    # 2020-W53 spans 2020-12-28 (Mon) through 2021-01-01 (Fri): ONLY Mon 2020-12-28 rebalances
    assert em._should_rebalance(pd.Timestamp("2020-12-28")) is True
    assert em._should_rebalance(pd.Timestamp("2020-12-29")) is False
    assert em._should_rebalance(pd.Timestamp("2020-12-31")) is False
    assert em._should_rebalance(pd.Timestamp("2021-01-01")) is False

    # 2025-W01 spans 2024-12-30 (Mon) through 2025-01-03 (Fri): Mon 2024-12-30 MUST NOT be skipped
    assert em._should_rebalance(pd.Timestamp("2024-12-30")) is True
    assert em._should_rebalance(pd.Timestamp("2024-12-31")) is False
    assert em._should_rebalance(pd.Timestamp("2025-01-02")) is False

    # 2020-W01 spans 2019-12-30 (Mon) through 2020-01-03 (Fri): Mon 2019-12-30 rebalances
    assert em._should_rebalance(pd.Timestamp("2019-12-30")) is True
    assert em._should_rebalance(pd.Timestamp("2020-01-02")) is False

    # 2026-W01 spans 2025-12-29 (Mon) through 2026-01-02 (Fri): Mon 2025-12-29 rebalances
    assert em._should_rebalance(pd.Timestamp("2025-12-29")) is True
    assert em._should_rebalance(pd.Timestamp("2026-01-02")) is False

    # Holiday Monday (MLK Day 2024-01-15): first trading day of week is Tuesday 2024-01-16
    assert em._should_rebalance(pd.Timestamp("2024-01-16")) is True
    assert em._should_rebalance(pd.Timestamp("2024-01-17")) is False

    # Every unique ISO week in 2020-2025 (starting from full 2020-W01 on 2019-12-30) triggers exactly once
    cal_full_span = cal[(cal >= "2019-12-30") & (cal <= "2026-01-04")]
    iso = cal_full_span.isocalendar()
    expected_weeks = len(set(zip(iso["year"].tolist(), iso["week"].tolist())))
    triggered = [d for d in cal_full_span if em._should_rebalance(d)]
    assert len(triggered) == expected_weeks


def test_should_rebalance_monthly_and_calendar_variants():
    cal = mcal.get_calendar("NYSE").valid_days("2024-01-01", "2024-12-31", tz="UTC").tz_localize(None).normalize()
    umgr = _MockUniverseManager(cal)
    em = ExecutionManager(umgr, rebalance_freq="M")

    # Jan 2024: Jan 2 (1st), Jan 3 (2nd -> signal day), Jan 31 (last -> rebalance day)
    assert em._should_rebalance(pd.Timestamp("2024-01-02")) is False
    assert em._should_rebalance(pd.Timestamp("2024-01-03")) is True
    assert em._should_rebalance(pd.Timestamp("2024-01-04")) is False
    assert em._should_rebalance(pd.Timestamp("2024-01-31")) is True

    # Single-trading-day month edge case
    single_umgr = _MockUniverseManager(pd.DatetimeIndex(["2024-04-15"]))
    em_single = ExecutionManager(single_umgr, rebalance_freq="M")
    assert em_single._should_rebalance(pd.Timestamp("2024-04-15")) is True
    assert em_single._should_rebalance(pd.Timestamp("2024-04-16")) is False

    # Unsorted list calendar with duplicates & tz-aware timestamps
    raw_cal = [
        pd.Timestamp("2024-01-31 16:00", tz="UTC"),
        pd.Timestamp("2024-01-02 09:30", tz="UTC"),
        pd.Timestamp("2024-01-03 09:30", tz="UTC"),
        pd.Timestamp("2024-01-02 16:00", tz="UTC"),
    ]
    em_list = ExecutionManager(_MockUniverseManager(raw_cal), rebalance_freq="M")
    assert em_list._should_rebalance(pd.Timestamp("2024-01-02")) is False
    assert em_list._should_rebalance(pd.Timestamp("2024-01-03")) is True
    assert em_list._should_rebalance(pd.Timestamp("2024-01-31")) is True


def test_compute_target_weights_never_breaches_ratio_max_weight_or_allow_short():
    cal = mcal.get_calendar("NYSE").valid_days("2024-01-01", "2024-03-31", tz="UTC").tz_localize(None).normalize()
    tics = [f"S{i}" for i in range(10)]
    dates = pd.DatetimeIndex(["2024-01-03", "2024-01-16", "2024-01-31", "2024-02-02", "2024-02-29"])
    sig_df = pd.DataFrame(1.0, index=dates, columns=tics)
    # Inject NaN and short signals
    sig_df.loc["2024-01-03", "S0"] = np.nan
    sig_df.loc["2024-01-03", "S1"] = -1.0
    sig_df.loc["2024-02-02", "S2"] = -1.0

    # 1. Tight ratio < n * min_weight MUST NOT lift equal_w above ratio / n
    umgr = _MockUniverseManager(cal, default_tickers=tics)
    em = ExecutionManager(
        umgr,
        max_positions=10,
        max_weight=0.20,
        min_weight=0.05,
        ratio=0.30,
        allow_short=True,
        seed=7,
    )
    w = em._compute_target_weights(sig_df)
    # Row 0 (2024-01-03): 9 valid non-zero signals, ratio=0.30 -> equal_w = 0.30 / 9 (NOT lifted to 0.05!)
    assert np.isclose(w.loc["2024-01-03", "S0"], 0.0)
    assert np.isclose(w.loc["2024-01-03", "S1"], -0.30 / 9.0)
    assert np.isclose(w.loc["2024-01-03"].abs().sum(), 0.30)
    assert (w.abs().max(axis=1) <= 0.20 + 1e-12).all()
    assert (w.abs().sum(axis=1) <= 0.30 + 1e-12).all()

    # 2. allow_short=False must ignore negative signals completely
    em_long_only = ExecutionManager(
        umgr,
        max_positions=10,
        max_weight=0.20,
        min_weight=0.05,
        ratio=0.30,
        allow_short=False,
        seed=7,
    )
    w_lo = em_long_only._compute_target_weights(sig_df)
    assert (w_lo.to_numpy() >= 0.0).all()
    assert w_lo.loc["2024-01-03", "S1"] == 0.0
    assert w_lo.loc["2024-02-02", "S2"] == 0.0

    # 3. Zero-weight holdings must NOT be resurrected on month-end rebalance
    sig_close = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    sig_close.loc["2024-01-03", "A"] = 1.0
    sig_close.loc["2024-02-02", "A"] = 0.0
    sig_close.loc["2024-02-02", "B"] = -1.0
    em_close = ExecutionManager(umgr, max_positions=5, max_weight=0.50, min_weight=0.01, ratio=1.0)
    w_close = em_close._compute_target_weights(sig_close)
    # Jan 31 rebalance: A active -> 0.50
    assert w_close.loc["2024-01-31", "A"] == pytest.approx(0.50)
    # Feb 29 rebalance: only B is held (A is 0.0 -> must stay 0.0, never become +0.50)
    assert w_close.loc["2024-02-29", "A"] == 0.0
    assert w_close.loc["2024-02-29", "B"] == pytest.approx(-0.50)


def test_local_rng_does_not_mutate_global_random_state():
    cal = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-31"])
    tics = [f"T{i}" for i in range(10)]
    sig_df = pd.DataFrame(1.0, index=pd.DatetimeIndex(["2024-01-03"]), columns=tics)
    umgr = _MockUniverseManager(cal, default_tickers=tics)

    random.seed(98765)
    expected_next = [random.random() for _ in range(3)]

    random.seed(98765)
    em = ExecutionManager(umgr, max_positions=3, rebalance_freq="M", seed=42)
    _ = em._compute_target_weights(sig_df)
    actual_next = [random.random() for _ in range(3)]
    assert actual_next == expected_next


def test_duplicate_dates_unsorted_index_and_step_parity_cooldown_and_logger():
    cal = mcal.get_calendar("NYSE").valid_days("2024-01-01", "2024-02-29", tz="UTC").tz_localize(None).normalize()
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    tics = ["AAPL", "MSFT"]
    # AAPL exits universe on 2024-01-04 -> close_only keeps position while signal=-1, closes when signal=0 on 01-05
    uni_by_date = {
        pd.Timestamp("2024-01-02"): {"AAPL", "MSFT"},
        pd.Timestamp("2024-01-03"): {"AAPL", "MSFT"},
        pd.Timestamp("2024-01-04"): {"MSFT"},
        pd.Timestamp("2024-01-05"): {"AAPL", "MSFT"},
    }
    umgr = _MockUniverseManager(cal, universe_by_date=uni_by_date)
    logger = _RecordingLogger()
    em = ExecutionManager(
        umgr,
        max_positions=5,
        max_weight=0.40,
        min_weight=0.05,
        gross_leverage=1.0,
        cooling_days=2,
        rebalance_freq="D",
        logger=logger,
        ratio=1.0,
    )
    # Bypass _compute_target_weights to test step()/generate_weight_matrix() core mechanics directly
    em._compute_target_weights = lambda df, **kw: (_ for _ in ()).throw(RuntimeError("skip"))

    sig_df = pd.DataFrame(
        {"AAPL": [-1.0, -1.0, -1.0, 1.0], "MSFT": [1.0, 0.0, 1.0, 1.0]},
        index=dates,
    )
    # Duplicate date row: keep first occurrence cleanly without DataFrame.items() crash
    sig_dup = pd.concat([sig_df, sig_df.iloc[1:2].assign(AAPL=1.0)], ignore_index=False)
    sig_dup.index = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-03"])

    # Run step-by-step reference on clean deduplicated sig_df
    em_ref = ExecutionManager(
        umgr,
        max_positions=5,
        max_weight=0.40,
        min_weight=0.05,
        gross_leverage=1.0,
        cooling_days=2,
        rebalance_freq="D",
        logger=_RecordingLogger(),
        ratio=1.0,
    )
    ref_rows = []
    for d in dates:
        em_ref.step(d, sig_df.loc[d])
        ref_rows.append({t: em_ref.current_weights.get(t, 0.0) for t in tics})
    ref_df = pd.DataFrame(ref_rows, index=dates)

    w_mat = em.generate_weight_matrix(sig_dup)
    assert w_mat.equals(ref_df)
    # 2024-01-04: AAPL close-only keeps short -0.40; 2024-01-05: AAPL flips to +0.40; MSFT re-opens +0.40
    assert w_mat.loc["2024-01-04", "AAPL"] == pytest.approx(-0.40)
    assert w_mat.loc["2024-01-05", "AAPL"] == pytest.approx(0.40)
    assert w_mat.loc["2024-01-05", "MSFT"] == pytest.approx(0.40)
    assert any(s["action"] == "OPEN_LONG" for s in logger.signals)
    assert any(s["action"] == "OPEN_SHORT" for s in logger.signals)
    assert any(s["action"] == "CLOSE" for s in logger.signals)
    assert any(s["action"] == "FLIP" for s in logger.signals)


def test_parameter_validation_rejects_invalid_inputs():
    cal = pd.DatetimeIndex(["2024-01-02"])
    umgr = _MockUniverseManager(cal)
    with pytest.raises(ValueError):
        ExecutionManager(umgr, max_positions=-1)
    with pytest.raises(ValueError):
        ExecutionManager(umgr, max_positions=True)
    with pytest.raises(ValueError):
        ExecutionManager(umgr, max_weight=-0.1)
    with pytest.raises(ValueError):
        ExecutionManager(umgr, max_weight=float("inf"))
    with pytest.raises(ValueError):
        ExecutionManager(umgr, ratio=-0.5)
    with pytest.raises(ValueError):
        ExecutionManager(umgr, gross_leverage=float("nan"))
    with pytest.raises(ValueError):
        ExecutionManager(umgr, rebalance_freq="Q")
    with pytest.raises(ValueError):
        ExecutionManager(umgr, seed=True)
