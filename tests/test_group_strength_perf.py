"""Regression and equivalence tests for group_strength window alignment and vectorization."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.group_strength import (
    GroupStrengthMetrics,
    analyze_group_strength,
    compute_excess_returns,
    compute_group_returns,
    compute_group_strength,
    rank_groups_by_strength,
    select_active_groups,
)
from src.strategies.adaptive_rotation.utils.robust_stats import compute_information_ratio


def _reference_group_strength(prices, group_name, group_symbols, benchmark_symbol, lookback_periods, robust=True):
    """Exact reference implementation: compute full pct_change first, then take trailing window."""
    if benchmark_symbol not in prices or (lookback_periods is not None and lookback_periods <= 0):
        return GroupStrengthMetrics(group_name, 0.0, 0.0, False, lookback_periods=0)

    rets_dict = {}
    for sym in dict.fromkeys(group_symbols):
        if sym in prices:
            r = prices[sym].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            rets_dict[sym] = r
    if not rets_dict:
        return GroupStrengthMetrics(group_name, 0.0, 0.0, False, lookback_periods=0)

    group_returns = pd.DataFrame(rets_dict).mean(axis=1)
    if lookback_periods is not None:
        group_returns = group_returns.tail(lookback_periods)

    if len(group_returns) < lookback_periods or group_returns.isna().all():
        return GroupStrengthMetrics(
            group_name=group_name,
            excess_return=0.0,
            information_ratio=0.0,
            is_valid=False,
            lookback_periods=len(group_returns),
        )

    bench_returns = prices[benchmark_symbol].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    if lookback_periods is not None:
        bench_returns = bench_returns.tail(lookback_periods)

    common = group_returns.index.intersection(bench_returns.index)
    if len(common) == 0:
        return GroupStrengthMetrics(group_name, 0.0, 0.0, False, lookback_periods=0)

    excess = (group_returns.loc[common] - bench_returns.loc[common]).dropna()
    if len(excess) < lookback_periods * 0.8:
        return GroupStrengthMetrics(group_name, 0.0, 0.0, False, lookback_periods=len(excess))

    g_aligned = group_returns.loc[excess.index]
    b_aligned = bench_returns.loc[excess.index]
    ir = compute_information_ratio(g_aligned, b_aligned, lookback=len(excess), robust=robust)
    g_cum = float((1.0 + g_aligned).prod() - 1.0)
    b_cum = float((1.0 + b_aligned).prod() - 1.0)
    return GroupStrengthMetrics(
        group_name=group_name,
        excess_return=g_cum - b_cum,
        information_ratio=float(ir) if np.isfinite(ir) else 0.0,
        is_valid=True,
        group_return=g_cum,
        benchmark_return=b_cum,
        lookback_periods=len(excess),
    )


def test_lookback_window_includes_full_return_span_and_aligns_benchmark():
    """Verify lookback_periods=L yields L full returns (not L-1) aligned with benchmark."""
    dates = pd.date_range("2024-01-05", periods=20, freq="W-FRI")
    # Give the 12th-from-last return (dates[-12], spanning dates[-13] -> dates[-12]) a huge move.
    aapl_vals = np.linspace(100.0, 120.0, 20)
    aapl_vals[-12] = aapl_vals[-13] * 1.25  # +25% specifically on bar t-11 -> t-12
    qqq_vals = np.linspace(100.0, 110.0, 20)
    qqq_vals[-12] = qqq_vals[-13] * 1.02  # +2% on the exact same bar

    prices = {
        "AAPL": pd.Series(aapl_vals, index=dates),
        "QQQ": pd.Series(qqq_vals, index=dates),
    }

    lookback = 12
    g_ret_full = compute_group_returns(prices, ["AAPL"], lookback_periods=None).tail(lookback)
    g_ret_win = compute_group_returns(prices, ["AAPL"], lookback_periods=lookback)
    pd.testing.assert_series_equal(g_ret_win, g_ret_full)
    assert len(g_ret_win) == lookback
    assert g_ret_win.notna().all()

    metrics = compute_group_strength(prices, "tech", ["AAPL"], "QQQ", lookback_periods=lookback)
    ref = _reference_group_strength(prices, "tech", ["AAPL"], "QQQ", lookback_periods=lookback)
    assert metrics.is_valid is True
    assert metrics.lookback_periods == lookback
    assert metrics.information_ratio == pytest.approx(ref.information_ratio, rel=1e-12, abs=1e-12)
    assert metrics.excess_return == pytest.approx(ref.excess_return, rel=1e-12, abs=1e-12)
    assert metrics.group_return == pytest.approx(aapl_vals[-1] / aapl_vals[-13] - 1.0, rel=1e-12)
    assert metrics.benchmark_return == pytest.approx(qqq_vals[-1] / qqq_vals[-13] - 1.0, rel=1e-12)


def test_benchmark_and_group_differing_history_lengths_align_cleanly():
    """Longer symbol history than benchmark (and vice versa) aligns without off-by-one shift."""
    dates_long = pd.bdate_range("2020-01-02", periods=60)
    dates_short = dates_long[-25:]
    rng = np.random.default_rng(7)

    prices = {
        "BENCH": pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 25))), index=dates_short),
        "LONG_A": pd.Series(50.0 * np.exp(np.cumsum(rng.normal(0.002, 0.015, 60))), index=dates_long),
        "SHORT_B": pd.Series(50.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, 20))), index=dates_short[-20:]),
    }

    metrics = compute_group_strength(prices, "mixed", ["LONG_A", "SHORT_B"], "BENCH", lookback_periods=12)
    ref = _reference_group_strength(prices, "mixed", ["LONG_A", "SHORT_B"], "BENCH", lookback_periods=12)
    assert metrics.is_valid == ref.is_valid
    assert metrics.lookback_periods == ref.lookback_periods
    assert metrics.information_ratio == pytest.approx(ref.information_ratio, rel=1e-12, abs=1e-12)
    assert metrics.excess_return == pytest.approx(ref.excess_return, rel=1e-12, abs=1e-12)


def test_compute_group_returns_misaligned_and_missing_dates_matches_full_tail():
    """compute_group_returns(..., lookback_periods=L) matches compute_group_returns(..., None).tail(L)."""
    dates = pd.bdate_range("2024-01-02", periods=40)
    rng = np.random.default_rng(123)
    s1 = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 40))), index=dates)
    s2_vals = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 40)))
    s2_vals[[5, 38]] = np.nan
    s2 = pd.Series(s2_vals, index=dates)
    s3 = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 35))), index=dates[2:37])
    prices = {"A": s1, "B": s2, "C": s3}

    full = compute_group_returns(prices, ["A", "B", "C"], lookback_periods=None)
    win = compute_group_returns(prices, ["A", "B", "C"], lookback_periods=10)
    pd.testing.assert_series_equal(win, full.tail(10))


def test_zero_price_produces_nan_not_inf():
    """A 0.0 price must not leak +/-inf into returns, IR, or cumulative return."""
    dates = pd.date_range("2024-01-05", periods=15, freq="W-FRI")
    bad = np.linspace(100.0, 115.0, 15)
    bad[6] = 0.0
    good = np.linspace(100.0, 110.0, 15)
    prices = {
        "BAD": pd.Series(bad, index=dates),
        "QQQ": pd.Series(good, index=dates),
    }
    rets = compute_group_returns(prices, ["BAD"], lookback_periods=12)
    assert not np.isinf(rets.to_numpy()).any()

    metrics = compute_group_strength(prices, "g", ["BAD"], "QQQ", lookback_periods=12)
    assert np.isfinite(metrics.information_ratio)
    assert np.isfinite(metrics.excess_return)


def test_select_active_groups_and_ranking_edge_cases():
    """Guard against NaN bypassing trend_filter, max_active_groups<=0, NaN in ranking, and stale ranks."""
    metrics = {
        "nan_ex": GroupStrengthMetrics("nan_ex", excess_return=float("nan"), information_ratio=2.0, is_valid=True),
        "neg_ex": GroupStrengthMetrics("neg_ex", excess_return=-0.02, information_ratio=1.5, is_valid=True),
        "pos_ex": GroupStrengthMetrics("pos_ex", excess_return=0.05, information_ratio=float("nan"), is_valid=True),
        "inf_ir": GroupStrengthMetrics("inf_ir", excess_return=0.03, information_ratio=float("inf"), is_valid=True),
        "invalid": GroupStrengthMetrics("invalid", excess_return=0.50, information_ratio=9.9, is_valid=False, rank=1),
    }

    ranked_ir = rank_groups_by_strength(metrics, "information_ratio")
    assert ranked_ir == ["nan_ex", "neg_ex"]
    assert metrics["invalid"].rank is None
    assert metrics["pos_ex"].rank is None
    assert metrics["inf_ir"].rank is None

    # trend_filter=True must reject NaN excess_return and non-positive excess_return
    active = select_active_groups(ranked_ir, max_active_groups=3, group_metrics=metrics, trend_filter=True)
    assert active == []

    # max_active_groups == 0 must return empty list even when trend_filter=False
    assert select_active_groups(ranked_ir, max_active_groups=0, group_metrics=metrics, trend_filter=False) == []

    # Invalid ranking_metric raises even if all groups are invalid
    with pytest.raises(ValueError):
        rank_groups_by_strength({"invalid": metrics["invalid"]}, ranking_metric="not_a_metric")


def test_compute_excess_returns_duplicate_index_and_empty():
    """Duplicate timestamps in index do not crash compute_excess_returns."""
    idx_g = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-12"])
    idx_b = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-19"])
    g = pd.Series([0.01, 0.02, 0.04], index=idx_g)
    b = pd.Series([0.005, 0.01, 0.02], index=idx_b)

    ex = compute_excess_returns(g, b)
    assert list(ex.index) == list(pd.to_datetime(["2024-01-05", "2024-01-12"]))
    assert ex.iloc[0] == pytest.approx(0.005)
    assert ex.iloc[1] == pytest.approx(0.03)

    assert len(compute_excess_returns(pd.Series(dtype=float), b)) == 0


def test_analyze_group_strength_exact_equivalence_randomized_with_nans_and_distinct_indices():
    """Full end-to-end equivalence vs reference across shared/distinct indices, NaNs, and robust/non-robust."""
    rng = np.random.default_rng(2027)
    n_bars = 80
    dates = pd.bdate_range("2023-01-02", periods=n_bars)
    distinct_idx = [pd.DatetimeIndex(dates._values, name=f"i{k}") for k in range(30)]

    prices = {}
    prices["QQQ"] = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n_bars))), index=distinct_idx[0])

    groups = {}
    sym_counter = 1
    for g in range(5):
        syms = []
        for _ in range(5):
            sym = f"S{sym_counter}"
            sym_counter += 1
            syms.append(sym)
            vals = 50.0 * np.exp(np.cumsum(rng.normal(0.0003 * (g - 2), 0.015, n_bars)))
            if g == 1 and sym_counter % 2 == 0:
                # Inject partial NaNs in lookback window
                vals[-4] = np.nan
            if g == 2 and sym_counter == 14:
                # Inject a missing date in index for one symbol
                s_idx = distinct_idx[sym_counter].delete(-3)
                vals = np.delete(vals, -3)
                prices[sym] = pd.Series(vals, index=s_idx)
            else:
                prices[sym] = pd.Series(vals, index=distinct_idx[sym_counter])
        groups[f"g{g}"] = SimpleNamespace(symbols=syms)

    # Add a group with constant excess return (MAD=0, std=0 -> IR=0.0)
    const_vals = prices["QQQ"].to_numpy().copy()
    prices["CONST"] = pd.Series(const_vals, index=distinct_idx[0])
    groups["g_const"] = SimpleNamespace(symbols=["CONST"])

    for robust in (True, False):
        for ranking_metric in ("risk_adjusted_return", "return"):
            config = SimpleNamespace(
                benchmark=SimpleNamespace(excess_return_benchmark="QQQ"),
                group_strength=SimpleNamespace(
                    lookback_weeks=12,
                    metric=ranking_metric,
                    trend_filter=True,
                ),
                portfolio=SimpleNamespace(max_active_groups=3),
                ranking=SimpleNamespace(robust=robust),
                asset_groups=groups,
            )
            res = analyze_group_strength(prices, config, dates[-1])

            # Compare every group against reference
            refs = {}
            for g_name, g_cfg in config.asset_groups.items():
                refs[g_name] = _reference_group_strength(
                    prices, g_name, g_cfg.symbols, "QQQ", 12, robust=robust
                )
                got = res.groups[g_name]
                exp = refs[g_name]
                assert got.is_valid == exp.is_valid
                assert got.lookback_periods == exp.lookback_periods
                if got.is_valid:
                    assert got.information_ratio == pytest.approx(exp.information_ratio, rel=1e-11, abs=1e-11)
                    assert got.excess_return == pytest.approx(exp.excess_return, rel=1e-12, abs=1e-12)
                    assert got.group_return == pytest.approx(exp.group_return, rel=1e-12, abs=1e-12)
                    assert got.benchmark_return == pytest.approx(exp.benchmark_return, rel=1e-12, abs=1e-12)

            if ranking_metric == "risk_adjusted_return":
                exp_ranked = [
                    k for k, _ in sorted(
                        ((k, v.information_ratio) for k, v in refs.items() if v.is_valid),
                        key=lambda kv: kv[1],
                        reverse=True,
                    )
                ]
            else:
                exp_ranked = [
                    k for k, _ in sorted(
                        ((k, v.excess_return) for k, v in refs.items() if v.is_valid),
                        key=lambda kv: kv[1],
                        reverse=True,
                    )
                ]
            assert res.ranked_groups == exp_ranked


def test_dataframe_column_series_and_edge_lookbacks():
    """Series sliced from a DataFrame and invalid/None lookbacks are handled safely."""
    dates = pd.bdate_range("2024-01-02", periods=20)
    df = pd.DataFrame(
        {
            "QQQ": np.linspace(100.0, 120.0, 20),
            "AAPL": np.linspace(100.0, 140.0, 20),
            "MSFT": np.linspace(100.0, 130.0, 20),
        },
        index=dates,
    )
    prices = {col: df[col] for col in df.columns}

    assert compute_group_strength(prices, "g", ["AAPL", "MSFT"], "QQQ", lookback_periods=0).is_valid is False
    assert compute_group_strength(prices, "g", ["AAPL", "MSFT"], "QQQ", lookback_periods=-3).is_valid is False
    assert compute_group_strength(prices, "g", ["AAPL", "MSFT"], "MISSING", lookback_periods=12).is_valid is False

    # Exact boundary: 12 price bars can form only 11 returns (< 12) -> invalid; 13 bars -> valid
    p12 = {k: v.iloc[:12] for k, v in prices.items()}
    assert compute_group_strength(p12, "g", ["AAPL", "MSFT"], "QQQ", lookback_periods=12).is_valid is False
    p13 = {k: v.iloc[:13] for k, v in prices.items()}
    m13 = compute_group_strength(p13, "g", ["AAPL", "MSFT"], "QQQ", lookback_periods=12)
    assert m13.is_valid is True
    assert m13.lookback_periods == 12
