"""Correctness, edge-case, and regression tests for walk_forward optimization & fixes."""

from __future__ import annotations

from datetime import date, datetime
from enum import IntEnum
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from strategies.adaptive_rotation.config_loader import AdaptiveRotationConfig, load_config
from strategies.adaptive_rotation.data_preprocessor import DataPreprocessor
from strategies.adaptive_rotation.utils.calendar_utils import get_week_end_dates
from strategies.adaptive_rotation.walk_forward import (
    WalkForwardAnalyzer,
    WalkForwardPeriod,
    WalkForwardResult,
    aggregate_oos_metrics,
    get_train_test_split,
    validate_no_lookahead,
)

_CONFIG_PATH = str(_REPO_ROOT / "src" / "strategies" / "AdaptiveRotationConf_v1.2.2.yaml")


class _Level(IntEnum):
    MIN_HISTORY = 4
    WINDOW = 8


def _make_config() -> AdaptiveRotationConfig:
    return load_config(_CONFIG_PATH)


def _make_weekly_panel(
    n_weeks: int = 120,
    symbols: tuple[str, ...] = ("AAPL", "MSFT", "GOOGL"),
    start: str = "2018-01-05",
    tz: str | None = None,
    unit: str = "us",
) -> tuple[DataPreprocessor, AdaptiveRotationConfig]:
    """Build a lightweight in-memory DataPreprocessor with weekly OHLCV panels."""
    cfg = _make_config()
    cfg.history.minimum_history_weeks = 26

    dates = pd.date_range(start=start, periods=n_weeks, freq="W-FRI", tz=tz).as_unit(unit)
    rng = np.random.default_rng(42)

    weekly_data: dict[str, pd.DataFrame] = {}
    daily_data: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        prices = 100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.02, size=n_weeks)))
        df = pd.DataFrame(
            {
                "open": prices * 0.995,
                "high": prices * 1.01,
                "low": prices * 0.99,
                "close": prices,
                "volume": rng.integers(1_000_000, 5_000_000, size=n_weeks).astype(float),
            },
            index=dates,
        )
        weekly_data[sym] = df
        daily_data[sym] = df.copy()

    pp = DataPreprocessor(cfg)
    pp.daily_data = daily_data
    pp.weekly_data = weekly_data
    pp.common_dates = dates
    return pp, cfg


# ============================================================================
# 1. Exact parity + upfront validation + zero-value bug fixes
# ============================================================================

def test_generate_periods_expanding_and_rolling_parity():
    pp, cfg = _make_weekly_panel(n_weeks=120)
    wf = WalkForwardAnalyzer(cfg, pp)

    res_exp = wf.generate_periods(
        "2018-01-01", "2020-06-01", min_train_periods=26, window_type="expanding", verbose=False
    )
    assert res_exp.total_periods > 80
    assert res_exp.valid_periods + res_exp.invalid_periods == res_exp.total_periods

    # Check invalid before min_train_periods, valid at exact min_train_periods
    first_valid = next(p for p in res_exp.periods if p.is_valid)
    assert first_valid.metadata["available_periods"] == 26
    assert first_valid.train_start == pp.common_dates[0]
    assert first_valid.train_end == first_valid.decision_date
    assert first_valid.test_end is not None
    # When end_date <= data_end, the final period has test_end=None
    res_capped = wf.generate_periods(
        "2018-01-01", "2020-04-10", min_train_periods=26, window_type="expanding", verbose=False
    )
    assert res_capped.periods[-1].test_end is None

    # Rolling mode: train_start uses exact single-probe O(log T) window start
    res_roll = wf.generate_periods(
        "2018-01-01",
        "2020-06-01",
        min_train_periods=12,
        window_type="rolling",
        rolling_window_size=12,
        verbose=False,
    )
    for p in res_roll.periods:
        avail = int((pp.common_dates <= p.decision_date).sum())
        assert p.metadata["available_periods"] == avail
        assert p.is_valid == (avail >= 12)
        expected_start = pp.common_dates[avail - 12] if avail >= 12 else pp.common_dates[0]
        assert p.train_start == expected_start


def test_generate_periods_monthly_matches_naive_rule():
    pp, cfg = _make_weekly_panel(n_weeks=150)
    wf = WalkForwardAnalyzer(cfg, pp)

    res_m = wf.generate_periods(
        "2018-01-01", "2020-12-31", min_train_periods=10, rebalance_frequency="monthly", verbose=False
    )
    # Reference rule from master: d.is_month_end or (d + 7d).month != d.month over get_week_end_dates
    all_weeks = get_week_end_dates("2018-01-01", "2020-12-31")
    expected_dates = pd.DatetimeIndex(
        [d for d in all_weeks if d.is_month_end or (d + pd.Timedelta(days=7)).month != d.month]
    )
    data_start = pp.common_dates[0]
    data_end = pp.common_dates[-1]
    expected_in_range = [d for d in expected_dates if data_start < d <= data_end]
    assert res_m.get_decision_dates(valid_only=False) == expected_in_range


def test_generate_periods_min_train_periods_zero_and_intenum():
    """Passing min_train_periods=0 must be honored (not overwritten by config default)."""
    pp, cfg = _make_weekly_panel(n_weeks=60)
    wf = WalkForwardAnalyzer(cfg, pp)

    res_zero = wf.generate_periods(
        "2018-01-01", "2019-06-01", min_train_periods=0, verbose=False
    )
    # Even the very first period after data_start must be valid when min_train_periods=0
    assert res_zero.invalid_periods == 0
    assert res_zero.valid_periods == res_zero.total_periods > 0

    # IntEnum subclass of int must also be accepted cleanly
    res_enum = wf.generate_periods(
        "2018-01-01",
        "2019-06-01",
        min_train_periods=_Level.MIN_HISTORY,
        window_type="rolling",
        rolling_window_size=_Level.WINDOW,
        verbose=False,
    )
    assert res_enum.total_periods > 0
    assert res_enum.periods[0].metadata["min_required_periods"] == int(_Level.MIN_HISTORY)
    assert res_enum.periods[0].metadata["rolling_window_size"] == int(_Level.WINDOW)


def test_generate_periods_upfront_validation_before_data_load():
    """Invalid parameters must fail BEFORE calling preprocessor.load_and_prepare()."""
    called = {"load": False}

    class _TrackingPP(DataPreprocessor):
        def load_and_prepare(self):
            called["load"] = True
            raise AssertionError("load_and_prepare should not be called on invalid parameters")

    cfg = _make_config()
    wf = WalkForwardAnalyzer(cfg, _TrackingPP(cfg))

    bad_cases = [
        dict(window_type="invalid"),
        dict(rebalance_frequency="daily"),
        dict(window_type="rolling", rolling_window_size=None),
        dict(window_type="rolling", rolling_window_size=0),
        dict(window_type="rolling", rolling_window_size=-5),
        dict(window_type="rolling", rolling_window_size=True),
        dict(window_type="rolling", rolling_window_size=np.bool_(True)),
        dict(window_type="rolling", rolling_window_size=12.5),
        dict(window_type="rolling", rolling_window_size=float("nan")),
        dict(window_type="rolling", rolling_window_size=12 + 0j),
        dict(min_train_periods=-1),
        dict(min_train_periods=True),
        dict(min_train_periods=False),
        dict(min_train_periods=10.0),
        dict(min_train_periods=10 + 0j),
        dict(start_date=pd.NaT),
        dict(end_date=pd.NaT),
        dict(start_date=None),
    ]
    for kwargs in bad_cases:
        params = dict(start_date="2018-01-01", end_date="2019-01-01", verbose=False)
        params.update(kwargs)
        with pytest.raises(ValueError):
            wf.generate_periods(**params)

    assert called["load"] is False


def test_generate_periods_empty_common_dates_does_not_crash():
    cfg = _make_config()
    pp = DataPreprocessor(cfg)
    pp.daily_data = {}
    pp.weekly_data = {}
    pp.common_dates = pd.DatetimeIndex([])

    wf = WalkForwardAnalyzer(cfg, pp)
    res = wf.generate_periods("2020-01-01", "2020-06-01", verbose=False)
    assert res.total_periods == 0
    assert res.valid_periods == 0
    assert res.invalid_periods == 0
    assert "0" in res.summary()


# ============================================================================
# 2. Pre-indexed O(log T + W) point-in-time slicing, unsorted, duplicates, tz
# ============================================================================

def test_load_period_data_exact_parity_and_immutability():
    pp, cfg = _make_weekly_panel(n_weeks=120, symbols=("AAPL", "MSFT", "GOOGL", "SPY"))
    wf = WalkForwardAnalyzer(cfg, pp)
    res = wf.generate_periods(
        "2018-01-01",
        "2020-06-01",
        min_train_periods=20,
        window_type="rolling",
        rolling_window_size=20,
        verbose=False,
    )

    orig_aapl = pp.weekly_data["AAPL"].copy(deep=True)
    for p in res.periods:
        if not p.is_valid:
            with pytest.raises(ValueError):
                wf.load_period_data(p)
            continue
        fast = wf.load_period_data(p, lookback_periods=20)
        ref = pp.get_data_as_of(p.decision_date, lookback_periods=20)
        assert set(fast.keys()) == set(ref.keys())
        for sym in ref:
            pd.testing.assert_frame_equal(fast[sym], ref[sym])

    # Source DataFrame must remain strictly unmutated
    pd.testing.assert_frame_equal(pp.weekly_data["AAPL"], orig_aapl)

    # lookback_periods <= 0 returns empty frames cleanly; invalid types raise ValueError
    valid_p = next(p for p in res.periods if p.is_valid)
    empty_slice = wf.load_period_data(valid_p, lookback_periods=0)
    assert all(df.empty for df in empty_slice.values())

    for bad_lb in (True, False, 5.5, float("nan"), 3 + 1j, "5"):
        with pytest.raises(ValueError):
            wf.load_period_data(valid_p, lookback_periods=bad_lb)


def test_load_period_data_run_backtest_and_custom_preprocessor_delegation():
    pp, cfg = _make_weekly_panel(n_weeks=80, symbols=("AAPL", "MSFT"))
    wf = WalkForwardAnalyzer(cfg, pp)

    seen_lengths: list[int] = []

    def _strategy(period: WalkForwardPeriod, data: dict[str, pd.DataFrame]):
        validate_no_lookahead(period.decision_date, data)
        seen_lengths.append(len(data["AAPL"]))
        return len(data["AAPL"])

    res, out = wf.run_backtest(
        "2018-01-01",
        "2019-06-01",
        _strategy,
        min_train_periods=10,
        window_type="rolling",
        rolling_window_size=15,
        verbose=False,
    )
    assert res.valid_periods > 30
    valid_periods = [p for p in res.periods if p.is_valid]
    assert seen_lengths == [min(p.metadata["available_periods"], 15) for p in valid_periods]
    assert seen_lengths[-1] == 15
    assert sum(1 for x in out if x is not None) == res.valid_periods

    # Custom preprocessor overriding get_data_as_of must still be invoked
    calls = {"n": 0}

    class _CustomPP(DataPreprocessor):
        def get_data_as_of(self, as_of_date, lookback_periods=None):
            calls["n"] += 1
            return super().get_data_as_of(as_of_date, lookback_periods=lookback_periods)

    pp2, cfg2 = _make_weekly_panel(n_weeks=50, symbols=("AAPL",))
    custom_pp = _CustomPP(cfg2)
    custom_pp.daily_data = pp2.daily_data
    custom_pp.weekly_data = pp2.weekly_data
    custom_pp.common_dates = pp2.common_dates
    wf2 = WalkForwardAnalyzer(cfg2, custom_pp)
    res2, out2 = wf2.run_backtest(
        "2018-01-01", "2018-10-01", lambda p, d: len(d["AAPL"]), min_train_periods=10, verbose=False
    )
    assert calls["n"] == res2.valid_periods == sum(x is not None for x in out2) > 0


def test_unsorted_duplicate_cross_tz_and_non_ns_timestamps():
    """Handle unsorted indices, duplicate timestamps, pandas 3.x datetime64[s/us], and cross-tz UTC instants."""
    # Unsorted with duplicates in common_dates and symbol DataFrame
    dates_us = pd.date_range("2020-01-03", periods=30, freq="W-FRI", tz="US/Eastern").as_unit("us")
    # Shuffle and add duplicates
    dup_dates = dates_us.insert(10, dates_us[10]).insert(5, dates_us[4])
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(dup_dates))

    df_sorted_dup = pd.DataFrame({"close": np.arange(len(dup_dates), dtype=float)}, index=dup_dates)
    df_shuffled = df_sorted_dup.iloc[perm].copy()

    # 1. Exact parity between unsorted and sorted-with-duplicates slicing vs pandas reference
    from strategies.adaptive_rotation.walk_forward import _SymbolIndexEntry

    e_shuf = _SymbolIndexEntry(df_shuffled)
    e_sort = _SymbolIndexEntry(df_sorted_dup)
    probe = dates_us[15].tz_convert("UTC")  # Different timezone, exact same UTC instant!

    s1 = e_shuf.slice_as_of(probe, lookback_periods=7)
    s2 = e_sort.slice_as_of(probe, lookback_periods=7)
    assert len(s1) == 7 and len(s2) == 7
    pd.testing.assert_frame_equal(s1, df_shuffled[df_shuffled.index <= probe].tail(7))
    pd.testing.assert_frame_equal(s2, df_sorted_dup[df_sorted_dup.index <= probe].tail(7))

    # Without duplicates, both shuffled and sorted frames match their exact pandas tail(7) slices <= probe
    df_u = pd.DataFrame({"close": np.arange(len(dates_us), dtype=float)}, index=dates_us)
    df_u_shuf = df_u.iloc[rng.permutation(len(dates_us))].copy()
    su1 = _SymbolIndexEntry(df_u_shuf).slice_as_of(probe, lookback_periods=7)
    su2 = _SymbolIndexEntry(df_u).slice_as_of(probe, lookback_periods=7)
    pd.testing.assert_frame_equal(su1, df_u_shuf[df_u_shuf.index <= probe].tail(7))
    pd.testing.assert_frame_equal(su2, df_u[df_u.index <= probe].tail(7))
    assert (su1.index <= probe).all() and (su2.index <= probe).all()

    # 2. Train/test split exact partition even with duplicates & cross-tz probe
    tr_s, te_s = e_sort.split_at(probe)
    assert len(tr_s) + len(te_s) == len(df_sorted_dup)
    assert (tr_s.index <= probe).all()
    assert (te_s.index > probe).all()

    # 3. Cross-timezone lookahead detection: 16:00 US/Eastern == 21:00 UTC > 20:00 UTC!
    df_ny = pd.DataFrame(
        {"close": [100.0, 101.0]},
        index=pd.DatetimeIndex(
            [pd.Timestamp("2020-01-03 15:00:00", tz="US/Eastern"), pd.Timestamp("2020-01-03 16:00:00", tz="US/Eastern")]
        ).as_unit("s"),
    )
    with pytest.raises(ValueError, match="Lookahead bias"):
        validate_no_lookahead(pd.Timestamp("2020-01-03 20:00:00", tz="UTC"), {"AAPL": df_ny})
    assert validate_no_lookahead(pd.Timestamp("2020-01-03 21:00:00", tz="UTC"), {"AAPL": df_ny}) is True


def test_generate_periods_tz_aware_common_dates_and_non_ns():
    """generate_periods works cleanly on tz-aware datetime64[s/us] common_dates."""
    pp, cfg = _make_weekly_panel(n_weeks=60, tz="US/Eastern", unit="s")
    wf = WalkForwardAnalyzer(cfg, pp)

    res = wf.generate_periods(
        "2018-01-01",
        "2019-04-01",
        min_train_periods=10,
        window_type="rolling",
        rolling_window_size=10,
        verbose=False,
    )
    assert res.valid_periods > 15
    # get_period_by_date with string, date, datetime, and tz-aware query against tz-aware period
    target_p = res.periods[15]
    assert res.get_period_by_date(target_p.decision_date) is target_p
    assert res.get_period_by_date(target_p.decision_date.strftime("%Y-%m-%d")) is target_p
    assert res.get_period_by_date(target_p.decision_date.date()) is target_p
    assert res.get_period_by_date(pp.common_dates[15]) is target_p
    assert res.get_period_by_date(pd.NaT) is None
    assert res.get_period_by_date("1999-01-01") is None

    # Tz-aware period lookup via exact UTC equivalent across differing timezones
    ny_dt = pd.Timestamp("2020-01-10 00:00:00", tz="UTC")
    sh_dt = ny_dt.tz_convert("Asia/Shanghai")
    tz_p = WalkForwardPeriod(ny_dt, pd.Timestamp("2019-01-04", tz="UTC"), ny_dt)
    tz_res = WalkForwardResult([tz_p], ny_dt, ny_dt, 1, 1, 0, "tz")
    assert tz_res.get_period_by_date(sh_dt) is tz_p
    assert tz_res.get_period_by_date("2020-01-10") is tz_p


def test_get_period_by_date_unsorted_fallback_and_train_test_split():
    p1 = WalkForwardPeriod(pd.Timestamp("2020-01-10"), pd.Timestamp("2019-01-04"), pd.Timestamp("2020-01-10"))
    p2 = WalkForwardPeriod(pd.Timestamp("2020-01-17"), pd.Timestamp("2019-01-04"), pd.Timestamp("2020-01-17"))
    p3 = WalkForwardPeriod(pd.Timestamp("2020-01-24"), pd.Timestamp("2019-01-04"), pd.Timestamp("2020-01-24"))

    # Unsorted order must still find all periods accurately
    res_unsorted = WalkForwardResult([p3, p1, p2], p1.decision_date, p3.decision_date, 3, 3, 0, "abc")
    assert res_unsorted.get_period_by_date("2020-01-10") is p1
    assert res_unsorted.get_period_by_date(datetime(2020, 1, 17)) is p2
    assert res_unsorted.get_period_by_date(date(2020, 1, 24)) is p3
    assert res_unsorted.get_period_by_date("2020-02-01") is None

    # get_train_test_split + empty DataFrame + invalid split_date
    idx = pd.date_range("2020-01-03", periods=10, freq="W-FRI").as_unit("us")
    df = pd.DataFrame({"val": np.arange(10, dtype=float)}, index=idx)
    empty_df = pd.DataFrame({"val": pd.Series(dtype=float)}, index=pd.DatetimeIndex([]))
    tr, te = get_train_test_split({"A": df, "EMPTY": empty_df}, "2020-02-14")
    assert len(tr["A"]) == 7 and len(te["A"]) == 3
    assert tr["A"].index.max() == pd.Timestamp("2020-02-14")
    assert te["A"].index.min() == pd.Timestamp("2020-02-21")
    assert tr["EMPTY"].empty and te["EMPTY"].empty
    assert validate_no_lookahead("2020-02-14", {"EMPTY": empty_df}) is True

    for bad_split in (pd.NaT, None, [1, 2]):
        with pytest.raises(ValueError):
            get_train_test_split({"A": df}, bad_split)
    with pytest.raises(ValueError):
        validate_no_lookahead(pd.NaT, {"A": df})


# ============================================================================
# 3. Out-of-sample metric aggregation edge cases & type safety
# ============================================================================

def test_aggregate_oos_metrics_accuracy_nullable_float32_and_extremes():
    # Analytical constant positive returns: +1% for 52 periods -> (1.01^52 - 1)*100
    s_const = pd.Series([0.01] * 52, dtype="Float64")
    m_const = aggregate_oos_metrics(s_const, periods_per_year=52, risk_free_rate=0.0)
    expected_total = (1.01**52 - 1.0) * 100.0
    assert math.isclose(m_const["total_return"], expected_total, rel_tol=1e-10)
    assert math.isclose(m_const["annual_return"], expected_total, rel_tol=1e-10)
    assert m_const["max_drawdown"] == 0.0
    assert m_const["win_rate"] == 100.0
    assert m_const["n_periods"] == 52

    # Nullable Float64 with pd.NA and float32 inputs
    s_na = pd.Series([0.02, pd.NA, -0.01, 0.03, 0.01], dtype="Float64")
    m_na = aggregate_oos_metrics(s_na)
    assert m_na["n_periods"] == 4
    assert math.isclose(m_na["win_rate"], 75.0, rel_tol=1e-12)

    arr32 = np.array([0.01, -0.02, 0.03, -0.01, 0.02], dtype=np.float32)
    arr64 = arr32.astype(np.float64)
    m32 = aggregate_oos_metrics(arr32)
    m64 = aggregate_oos_metrics(arr64)
    for k in ("total_return", "annual_return", "annual_volatility", "sharpe_ratio", "sortino_ratio", "max_drawdown"):
        assert math.isclose(m32[k], m64[k], rel_tol=1e-6, abs_tol=1e-9)

    # Extreme bankruptcy (-100%) and overflow (+1e6 repeated) must not warn or return complex/NaN
    m_bankrupt = aggregate_oos_metrics([0.5, -1.0, 0.2])
    assert math.isclose(m_bankrupt["total_return"], -100.0, abs_tol=1e-12)
    assert math.isclose(m_bankrupt["annual_return"], -100.0, abs_tol=1e-12)
    assert math.isclose(m_bankrupt["max_drawdown"], -100.0, abs_tol=1e-12)
    assert math.isclose(m_bankrupt["calmar_ratio"], -1.0, abs_tol=1e-12)

    m_huge = aggregate_oos_metrics([1e6] * 200)
    assert all(math.isfinite(v) for v in m_huge.values())

    # Empty / all-NaN returns clean zero dict
    assert aggregate_oos_metrics([])["n_periods"] == 0
    assert aggregate_oos_metrics(pd.Series([np.nan, np.nan]))["n_periods"] == 0

    # Strict rejection of bool, complex, str, non-1D, non-positive periods_per_year
    for bad_rets in (
        pd.Series([True, False]),
        pd.Series([1 + 2j, 3 + 4j]),
        pd.Series([True, 0.01], dtype=object),
        np.array([True, False]),
        np.array([1 + 1j, 2 + 0j], dtype=np.complex128),
        [0.01, False],
        [0.01, "0.02"],
        np.zeros((2, 2)),
    ):
        with pytest.raises(ValueError):
            aggregate_oos_metrics(bad_rets)

    for bad_ppy in (0, -52.0, True, float("nan"), float("inf"), 52 + 0j):
        with pytest.raises(ValueError):
            aggregate_oos_metrics([0.01, 0.02], periods_per_year=bad_ppy)

    for bad_rfr in (True, float("nan"), float("inf"), 0.02 + 0j):
        with pytest.raises(ValueError):
            aggregate_oos_metrics([0.01, 0.02], risk_free_rate=bad_rfr)
