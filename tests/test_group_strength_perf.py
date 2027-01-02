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
            s = prices[sym]
            if not s.index.is_unique:
                s = s[~s.index.duplicated(keep="last")]
            r = s.pct_change(fill_method=None).iloc[1:].replace([np.inf, -np.inf], np.nan)
            rets_dict[sym] = r
    if not rets_dict:
        return GroupStrengthMetrics(group_name, 0.0, 0.0, False, lookback_periods=0)

    group_returns = pd.DataFrame(rets_dict).mean(axis=1)
    if lookback_periods is not None:
        group_returns = group_returns.tail(lookback_periods)

    if (lookback_periods is not None and len(group_returns) < lookback_periods) or group_returns.isna().all():
        return GroupStrengthMetrics(
            group_name=group_name,
            excess_return=0.0,
            information_ratio=0.0,
            is_valid=False,
            lookback_periods=len(group_returns),
        )

    b_ser = prices[benchmark_symbol]
    if not b_ser.index.is_unique:
        b_ser = b_ser[~b_ser.index.duplicated(keep="last")]
    bench_returns = b_ser.pct_change(fill_method=None).iloc[1:].replace([np.inf, -np.inf], np.nan)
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


def test_compute_group_returns_none_invariant_mixed_short_and_single_bar():
    """compute_group_returns(..., L) == compute_group_returns(..., None).tail(L) for all index layouts."""
    dates = pd.bdate_range("2024-01-02", periods=15)
    rng = np.random.default_rng(55)

    # Mixed indices with total unique dates <= lookback_periods (8 + 5 = 13, disjoint -> 11 returns <= 12)
    a_vals = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 8)))
    b_vals = 200.0 * np.exp(np.cumsum(rng.normal(-0.001, 0.01, 5)))
    mixed_short = {
        "A": pd.Series(a_vals, index=dates[:8]),
        "B": pd.Series(b_vals, index=dates[10:15]),
    }
    full_mixed = compute_group_returns(mixed_short, ["A", "B"], lookback_periods=None)
    win_mixed = compute_group_returns(mixed_short, ["A", "B"], lookback_periods=12)
    assert len(full_mixed) == 11
    assert full_mixed.notna().all()
    pd.testing.assert_series_equal(win_mixed, full_mixed.tail(12))

    # Shared index with len <= lookback_periods
    shared_short = {
        "A": pd.Series(a_vals, index=dates[:8]),
        "B": pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 8))), index=dates[:8]),
    }
    full_shared = compute_group_returns(shared_short, ["A", "B"], lookback_periods=None)
    win_shared = compute_group_returns(shared_short, ["A", "B"], lookback_periods=12)
    assert len(full_shared) == 7
    pd.testing.assert_series_equal(win_shared, full_shared.tail(12))

    # Single-bar input must return empty float Series (never a 1-element [NaN] Series)
    one_bar = {"A": pd.Series([100.0], index=dates[:1])}
    full_1 = compute_group_returns(one_bar, ["A"], lookback_periods=None)
    win_1 = compute_group_returns(one_bar, ["A"], lookback_periods=12)
    assert len(full_1) == 0
    assert len(win_1) == 0
    pd.testing.assert_series_equal(win_1, full_1.tail(12))


def test_duplicate_timestamps_do_not_crash_and_deduplicate_consistently():
    """Duplicate timestamps work cleanly across compute_group_returns, compute_group_strength, and analyze_group_strength."""
    dates = pd.bdate_range("2024-01-02", periods=20)
    rng = np.random.default_rng(88)

    qqq_vals = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 20)))
    a_vals = 100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.015, 20)))
    b_vals = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, 20)))

    # Insert duplicate timestamps inside the trailing window (including repeated identical price quotes)
    dup_sym_idx = pd.DatetimeIndex(
        list(dates[:12])
        + [dates[12], dates[12], dates[13], dates[14], dates[15], dates[16], dates[17], dates[18], dates[19]]
    )
    a_dup_vals = np.insert(a_vals, 13, a_vals[12])  # repeated quote at dates[12] -> len 21
    assert len(a_dup_vals) == len(dup_sym_idx)

    b_dup_idx = pd.DatetimeIndex(
        list(dates[:12])
        + [dates[12], dates[13], dates[13], dates[14], dates[15], dates[16], dates[16], dates[17], dates[18], dates[19]]
    )
    b_dup_vals = np.insert(b_vals, 14, b_vals[13])  # repeated quote at dates[13]
    b_dup_vals = np.insert(b_dup_vals, 18, b_vals[16])  # repeated quote at dates[16] -> len 22
    assert len(b_dup_vals) == len(b_dup_idx)

    # 1) Shared non-unique index across benchmark and constituents (2 duplicate dates in trailing window)
    shared_dup_idx = pd.DatetimeIndex(
        list(dates[:15]) + [dates[15], dates[16], dates[17], dates[17], dates[18], dates[18], dates[19]]
    )
    qqq_s = np.insert(np.insert(qqq_vals, 18, qqq_vals[17]), 20, qqq_vals[18])  # len 22
    a_s = np.insert(np.insert(a_vals, 18, a_vals[17]), 20, a_vals[18])
    b_s = np.insert(np.insert(b_vals, 18, b_vals[17]), 20, b_vals[18])
    prices_shared_dup = {
        "QQQ": pd.Series(qqq_s, index=shared_dup_idx),
        "A": pd.Series(a_s, index=shared_dup_idx),
        "B": pd.Series(b_s, index=shared_dup_idx),
    }
    ret_full = compute_group_returns(prices_shared_dup, ["A", "B"], lookback_periods=None)
    ret_win = compute_group_returns(prices_shared_dup, ["A", "B"], lookback_periods=12)
    assert ret_full.index.is_unique
    assert len(ret_full) == 19
    pd.testing.assert_series_equal(ret_win, ret_full.tail(12))

    m_shared = compute_group_strength(prices_shared_dup, "g", ["A", "B"], "QQQ", lookback_periods=12)
    ref_shared = _reference_group_strength(prices_shared_dup, "g", ["A", "B"], "QQQ", lookback_periods=12)
    assert m_shared.is_valid is True
    assert m_shared.lookback_periods == 12
    assert m_shared.information_ratio == pytest.approx(ref_shared.information_ratio, rel=1e-12, abs=1e-12)
    assert m_shared.excess_return == pytest.approx(ref_shared.excess_return, rel=1e-12, abs=1e-12)

    # 2) >= 2 symbols hitting fallback path with duplicate timestamps + unique benchmark (and vice versa)
    prices_mixed_dup = {
        "QQQ": pd.Series(qqq_vals, index=dates),
        "A": pd.Series(a_dup_vals, index=dup_sym_idx),
        "B": pd.Series(b_dup_vals, index=b_dup_idx),
    }
    ret_m_full = compute_group_returns(prices_mixed_dup, ["A", "B"], lookback_periods=None)
    ret_m_win = compute_group_returns(prices_mixed_dup, ["A", "B"], lookback_periods=12)
    assert ret_m_full.index.is_unique
    pd.testing.assert_series_equal(ret_m_win, ret_m_full.tail(12))

    m_mixed = compute_group_strength(prices_mixed_dup, "g", ["A", "B"], "QQQ", lookback_periods=12)
    ref_mixed = _reference_group_strength(prices_mixed_dup, "g", ["A", "B"], "QQQ", lookback_periods=12)
    assert m_mixed.is_valid is True
    assert m_mixed.lookback_periods == 12
    assert m_mixed.information_ratio == pytest.approx(ref_mixed.information_ratio, rel=1e-12, abs=1e-12)
    assert m_mixed.excess_return == pytest.approx(ref_mixed.excess_return, rel=1e-12, abs=1e-12)

    # Duplicate timestamps in benchmark with unique constituents
    bench_dup = pd.Series(qqq_s, index=shared_dup_idx)
    prices_bench_dup = {
        "QQQ": bench_dup,
        "A": pd.Series(a_vals, index=dates),
        "B": pd.Series(b_vals, index=dates),
    }
    m_bdup = compute_group_strength(prices_bench_dup, "g", ["A", "B"], "QQQ", lookback_periods=12)
    ref_bdup = _reference_group_strength(prices_bench_dup, "g", ["A", "B"], "QQQ", lookback_periods=12)
    assert m_bdup.is_valid is True
    assert m_bdup.information_ratio == pytest.approx(ref_bdup.information_ratio, rel=1e-12, abs=1e-12)
    assert m_bdup.excess_return == pytest.approx(ref_bdup.excess_return, rel=1e-12, abs=1e-12)

    # End-to-end analyze_group_strength with duplicate timestamps
    config = SimpleNamespace(
        benchmark=SimpleNamespace(excess_return_benchmark="QQQ"),
        group_strength=SimpleNamespace(lookback_weeks=12, metric="risk_adjusted_return", trend_filter=True),
        portfolio=SimpleNamespace(max_active_groups=2),
        ranking=SimpleNamespace(robust=True),
        asset_groups={
            "g1": SimpleNamespace(symbols=["A", "B"]),
            "g2": SimpleNamespace(symbols=["A"]),
        },
    )
    res = analyze_group_strength(prices_mixed_dup, config, dates[-1])
    assert res.groups["g1"].is_valid is True
    assert res.groups["g2"].is_valid is True
    assert res.groups["g1"].information_ratio == pytest.approx(ref_mixed.information_ratio, rel=1e-12, abs=1e-12)


def test_minimum_length_validity_boundary_group_shorter_than_lookback():
    """20-bar benchmark + 11-bar group (10 returns >= 9.6 but < 12) must be invalid, matching reference."""
    dates = pd.bdate_range("2024-01-02", periods=20)
    rng = np.random.default_rng(101)
    qqq = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 20))), index=dates)

    # 11 price bars -> 10 returns (< lookback_periods=12, even though 10 >= 12 * 0.8 = 9.6)
    short_grp = {
        "A": pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.012, 11))), index=dates[-11:]),
        "B": pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.012, 11))), index=dates[-11:]),
        "QQQ": qqq,
    }
    m_short = compute_group_strength(short_grp, "g", ["A", "B"], "QQQ", lookback_periods=12)
    ref_short = _reference_group_strength(short_grp, "g", ["A", "B"], "QQQ", lookback_periods=12)
    assert ref_short.is_valid is False
    assert m_short.is_valid is False
    assert m_short.lookback_periods == 10

    # Same boundary through analyze_group_strength
    config = SimpleNamespace(
        benchmark=SimpleNamespace(excess_return_benchmark="QQQ"),
        group_strength=SimpleNamespace(lookback_weeks=12, metric="risk_adjusted_return", trend_filter=True),
        portfolio=SimpleNamespace(max_active_groups=2),
        ranking=SimpleNamespace(robust=True),
        asset_groups={"short_g": SimpleNamespace(symbols=["A", "B"])},
    )
    res = analyze_group_strength(short_grp, config, dates[-1])
    assert res.groups["short_g"].is_valid is False
    assert res.groups["short_g"].lookback_periods == 10
    assert res.active_groups == []

    # 13 price bars -> 12 returns (== lookback_periods) is valid
    exact_grp = {
        "A": pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.012, 13))), index=dates[-13:]),
        "B": pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.012, 13))), index=dates[-13:]),
        "QQQ": qqq,
    }
    m_exact = compute_group_strength(exact_grp, "g", ["A", "B"], "QQQ", lookback_periods=12)
    ref_exact = _reference_group_strength(exact_grp, "g", ["A", "B"], "QQQ", lookback_periods=12)
    assert m_exact.is_valid is True
    assert ref_exact.is_valid is True
    assert m_exact.lookback_periods == 12
    assert m_exact.information_ratio == pytest.approx(ref_exact.information_ratio, rel=1e-12, abs=1e-12)

    # lookback_periods=None with all-NaN group or 1-bar benchmark must be invalid
    nan_grp = {"A": pd.Series([np.nan] * 20, index=dates), "QQQ": qqq}
    assert compute_group_strength(nan_grp, "g", ["A"], "QQQ", lookback_periods=None).is_valid is False
    one_bar_bench = {"A": qqq, "QQQ": qqq.iloc[:1]}
    assert compute_group_strength(one_bar_bench, "g", ["A"], "QQQ", lookback_periods=None).is_valid is False


def test_get_top_n_groups_non_positive_and_nullable_dtypes():
    """get_top_n_groups guards n<=0, and nullable Float64/Int64 Series with pd.NA work cleanly."""
    from src.strategies.adaptive_rotation.group_strength import GroupStrengthResult

    res_obj = GroupStrengthResult(
        groups={},
        ranked_groups=["g1", "g2", "g3"],
        active_groups=["g1"],
        as_of_date=pd.Timestamp("2024-02-01"),
        benchmark_symbol="QQQ",
    )
    assert res_obj.get_top_n_groups(0) == []
    assert res_obj.get_top_n_groups(-1) == []
    assert res_obj.get_top_n_groups(-5) == []
    assert res_obj.get_top_n_groups(2) == ["g1", "g2"]

    dates = pd.bdate_range("2024-01-02", periods=20)
    qqq = pd.Series(np.linspace(100.0, 120.0, 20), index=dates, dtype="Float64")
    qqq.iloc[-5] = pd.NA
    a_na = pd.Series(np.arange(100, 120), index=dates, dtype="Int64")
    a_na.iloc[-3] = pd.NA
    b_na = pd.Series(np.linspace(50.0, 65.0, 19), index=dates[:-1], dtype="Float64")
    b_na.iloc[-4] = pd.NA

    qqq_f = pd.Series(qqq.to_numpy(dtype=np.float64, na_value=np.nan, copy=False), index=dates)
    a_f = pd.Series(a_na.to_numpy(dtype=np.float64, na_value=np.nan, copy=False), index=dates)
    b_f = pd.Series(b_na.to_numpy(dtype=np.float64, na_value=np.nan, copy=False), index=dates[:-1])

    # Aligned fast path with nullable Float64 / Int64 containing pd.NA
    ret_na = compute_group_returns({"QQQ": qqq, "A": a_na}, ["QQQ", "A"], lookback_periods=12)
    ret_f = compute_group_returns({"QQQ": qqq_f, "A": a_f}, ["QQQ", "A"], lookback_periods=12)
    pd.testing.assert_series_equal(ret_na, ret_f)

    m_na = compute_group_strength({"QQQ": qqq, "A": a_na}, "g", ["A"], "QQQ", lookback_periods=12)
    m_f = compute_group_strength({"QQQ": qqq_f, "A": a_f}, "g", ["A"], "QQQ", lookback_periods=12)
    assert m_na.is_valid == m_f.is_valid
    assert m_na.lookback_periods == m_f.lookback_periods
    assert m_na.information_ratio == pytest.approx(m_f.information_ratio, rel=1e-12, abs=1e-12)
    assert m_na.excess_return == pytest.approx(m_f.excess_return, rel=1e-12, abs=1e-12)

    # Mixed-index fallback path with nullable Float64 / Int64 containing pd.NA
    ret_mis_na = compute_group_returns({"QQQ": qqq, "A": a_na, "B": b_na}, ["A", "B"], lookback_periods=12)
    ret_mis_f = compute_group_returns({"QQQ": qqq_f, "A": a_f, "B": b_f}, ["A", "B"], lookback_periods=12)
    pd.testing.assert_series_equal(ret_mis_na, ret_mis_f)

    m_mis_na = compute_group_strength({"QQQ": qqq, "A": a_na, "B": b_na}, "g", ["A", "B"], "QQQ", lookback_periods=12)
    m_mis_f = compute_group_strength({"QQQ": qqq_f, "A": a_f, "B": b_f}, "g", ["A", "B"], "QQQ", lookback_periods=12)
    assert m_mis_na.is_valid == m_mis_f.is_valid
    assert m_mis_na.lookback_periods == m_mis_f.lookback_periods
    assert m_mis_na.information_ratio == pytest.approx(m_mis_f.information_ratio, rel=1e-12, abs=1e-12)
    assert m_mis_na.excess_return == pytest.approx(m_mis_f.excess_return, rel=1e-12, abs=1e-12)

