"""Regression and equivalence tests for intra_group_ranking vectorized scoring."""
import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.intra_group_ranking import (
    IntraGroupRanker,
    compute_asset_score,
    compute_residual_momentum,
    compute_residual_returns,
    rank_assets_in_group,
)
from src.strategies.adaptive_rotation.utils.robust_stats import robust_zscore


def _reference_asset_score(asset_returns, group_returns, symbol, lookback_periods, robust=True):
    a_win = asset_returns.tail(lookback_periods)
    g_win = group_returns.tail(lookback_periods)
    common = a_win.index.intersection(g_win.index)
    a_al = a_win.loc[common]
    g_al = g_win.loc[common]
    res = (a_al - g_al).replace([np.inf, -np.inf], np.nan).dropna()
    if len(res) < lookback_periods * 0.8 or len(res) == 0:
        return None
    z_win = min(12, len(res))
    if robust:
        z = float(robust_zscore(res, window=z_win, center_metric="median").iloc[-1])
    else:
        mean = res.mean()
        std = res.std()
        tol = 1e-12 * max(1.0, abs(float(mean)))
        z = 0.0 if (std <= tol or not np.isfinite(std)) else float((res.iloc[-1] - mean) / std)
    z = float(np.clip(z, -20.0, 20.0))
    mom = float((1.0 + res).prod() - 1.0)
    return z, mom, len(res)


def test_nan_returns_do_not_pass_validity_or_silently_collapse_zscore():
    """All-NaN and mostly-NaN assets are invalid; a single NaN no longer zeros Z-score."""
    dates = pd.bdate_range("2024-01-02", periods=20)
    grp = pd.Series(np.linspace(0.001, 0.012, 20), index=dates)

    all_nan = pd.Series(np.nan, index=dates)
    sc_nan = compute_asset_score(all_nan, grp, "ALL_NAN", lookback_periods=12, robust=True)
    assert sc_nan.is_valid is False
    assert sc_nan.lookback_periods == 0

    # Mostly NaN (only 8/12 valid < 80%)
    mostly_nan = grp.copy()
    mostly_nan.iloc[-9:] = np.nan
    mostly_nan.iloc[-1] = 0.05
    sc_mostly = compute_asset_score(mostly_nan, grp, "MOSTLY_NAN", lookback_periods=12, robust=True)
    assert sc_mostly.is_valid is False

    # Single NaN inside 12-bar window leaves 11/12 valid (>= 80%): Z-score should be computed, not collapsed to 0
    one_nan = grp + np.array([0.0] * 8 + [0.001, -0.002, 0.003, 0.002, -0.001, 0.004, 0.001, -0.003, 0.002, np.nan, 0.003, 0.025])
    sc_one = compute_asset_score(one_nan, grp, "ONE_NAN", lookback_periods=12, robust=True)
    assert sc_one.is_valid is True
    assert sc_one.lookback_periods == 11
    assert sc_one.zscore > 2.0  # Strong positive jump at latest bar must NOT collapse to 0.0

    # Non-finite (+/-inf) in residual_momentum is filtered safely
    inf_ret = pd.Series([0.01, np.inf, 0.02, 0.03], index=dates[:4])
    grp_4 = pd.Series([0.005, 0.005, 0.01, 0.01], index=dates[:4])
    mom = compute_residual_momentum(inf_ret, grp_4)
    assert np.isfinite(mom)
    assert mom == pytest.approx((1.01 - 0.005) * (1.02 - 0.01) * (1.03 - 0.01) - 1.0, rel=1e-12)


def test_constant_residual_and_standard_zscore_boundaries():
    """Constant zero residual -> 0.0; constant non-zero residual -> +/-10.0; non-finite std safe."""
    dates = pd.bdate_range("2024-01-02", periods=20)
    grp = pd.Series(np.full(20, 0.005), index=dates)

    zero_res = pd.Series(np.full(20, 0.005), index=dates)
    pos_const = pd.Series(np.full(20, 0.015), index=dates)  # +0.01 every period (diff == 0 -> 0.0)
    # Majority constant (+0.01) with outlier jump on latest bar (MAD == 0, diff != 0 -> +/-10.0)
    pos_jump_vals = np.full(20, 0.015)
    pos_jump_vals[-1] = 0.055
    neg_jump_vals = np.full(20, 0.015)
    neg_jump_vals[-1] = -0.025
    pos_jump = pd.Series(pos_jump_vals, index=dates)
    neg_jump = pd.Series(neg_jump_vals, index=dates)

    for robust in (True, False):
        s0 = compute_asset_score(zero_res, grp, "ZERO", 12, robust=robust)
        sp = compute_asset_score(pos_const, grp, "POS", 12, robust=robust)
        sj_pos = compute_asset_score(pos_jump, grp, "JPOS", 12, robust=robust)
        sj_neg = compute_asset_score(neg_jump, grp, "JNEG", 12, robust=robust)
        assert s0.is_valid and s0.zscore == 0.0
        assert sp.is_valid and sp.zscore == 0.0
        if robust:
            assert sj_pos.zscore == pytest.approx(10.0)
            assert sj_neg.zscore == pytest.approx(-10.0)
        else:
            assert sj_pos.zscore > 0.0
            assert sj_neg.zscore < 0.0


def test_duplicate_members_duplicate_index_and_non_positive_bounds():
    """Duplicate group_members, duplicate index labels, lookback<=0, and top_n<=0."""
    dates = pd.bdate_range("2024-01-02", periods=20)
    rng = np.random.default_rng(99)
    grp = pd.Series(rng.normal(0.0, 0.01, 20), index=dates)
    a = pd.Series(rng.normal(0.005, 0.015, 20), index=dates)
    b = pd.Series(rng.normal(-0.003, 0.015, 20), index=dates)

    # Duplicate group member must not appear twice in scores or ranked list
    scores, ranked = rank_assets_in_group({"A": a, "B": b}, grp, ["A", "A", "B", "MISSING"], 12, top_n=2)
    assert ranked == ["A", "B"]
    assert scores["A"].rank == 1
    assert scores["B"].rank == 2
    assert scores["MISSING"].is_valid is False
    assert scores["MISSING"].rank == 999

    # Non-positive lookback & top_n
    assert compute_asset_score(a, grp, "A", lookback_periods=0).is_valid is False
    assert compute_asset_score(a, grp, "A", lookback_periods=-4).is_valid is False
    assert compute_residual_momentum(a, grp, lookback_periods=0) == 0.0
    assert compute_residual_momentum(a, grp, lookback_periods=-3) == 0.0

    ranker = IntraGroupRanker(lookback_weeks=12)
    res = ranker.rank_group({"A": a, "B": b}, grp, "g", ["A", "B"], dates[-1], top_n=-1)
    assert res.top_n_assets == []
    assert res.get_top_n(0) == []
    assert res.get_top_n(-2) == []

    # Duplicate timestamps in compute_residual_returns do not crash
    dup_idx = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-12"])
    s_dup = pd.Series([0.01, 0.02, 0.04], index=dup_idx)
    s_g = pd.Series([0.005, 0.01, 0.015], index=pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-19"]))
    cr = compute_residual_returns(s_dup, s_g)
    assert list(cr.index) == list(pd.to_datetime(["2024-01-05", "2024-01-12"]))
    assert cr.iloc[1] == pytest.approx(0.03)


def test_exact_equivalence_rank_multiple_groups_shared_distinct_and_mixed():
    """End-to-end exact equivalence vs reference for L=12 and L=52, robust=True/False, shared/distinct/mixed."""
    rng = np.random.default_rng(2027)
    n_bars = 100
    dates = pd.bdate_range("2023-01-02", periods=n_bars)

    asset_returns = {}
    group_returns = {}
    group_members = {}

    for g in range(6):
        g_name = f"group_{g}"
        syms = [f"G{g}_S{j}" for j in range(10)]
        group_members[g_name] = syms
        mat = rng.normal(0.0005 * (g - 2), 0.02, size=(10, n_bars))
        distinct_g_idx = pd.DatetimeIndex(dates._values, name=f"g_{g}")
        group_returns[g_name] = pd.Series(mat.mean(axis=0), index=distinct_g_idx)

        for j, sym in enumerate(syms):
            vals = mat[j].copy()
            if g == 4 and j == 0:
                # Distinct index missing 1 date in the lookback window
                idx = distinct_g_idx.delete(-4)
                vals = np.delete(vals, -4)
                asset_returns[sym] = pd.Series(vals, index=idx)
            elif g == 4 and j == 1:
                # Partial NaN in window
                vals[-3] = np.nan
                asset_returns[sym] = pd.Series(vals, index=distinct_g_idx)
            elif g == 4 and j == 2:
                # All NaN (invalid)
                asset_returns[sym] = pd.Series(np.full(n_bars, np.nan), index=distinct_g_idx)
            elif g == 5:
                # Constant residual (MAD == 0)
                asset_returns[sym] = pd.Series(group_returns[g_name].to_numpy() + 0.005 * (j - 5), index=distinct_g_idx)
            else:
                # Distinct DatetimeIndex object with identical timestamps
                asset_returns[sym] = pd.Series(vals, index=pd.DatetimeIndex(dates._values, name=f"s_{sym}"))

    group_members["group_0"].append("MISSING_SYM")
    active_groups = list(group_members.keys())

    for lookback in (12, 52):
        for robust in (True, False):
            ranker = IntraGroupRanker(lookback_weeks=lookback, robust=robust)
            got_all = ranker.rank_multiple_groups(
                asset_returns, group_returns, group_members, active_groups, dates[-1], top_n=3
            )

            for gn in active_groups:
                got = got_all[gn]
                # Reference per symbol
                ref_valid = []
                for sym in dict.fromkeys(group_members[gn]):
                    if sym not in asset_returns:
                        assert got.asset_scores[sym].is_valid is False
                        continue
                    ref = _reference_asset_score(
                        asset_returns[sym], group_returns[gn], sym, lookback, robust=robust
                    )
                    sc = got.asset_scores[sym]
                    if ref is None:
                        assert sc.is_valid is False
                    else:
                        rz, rmom, rlook = ref
                        assert sc.is_valid is True
                        assert sc.lookback_periods == rlook
                        assert sc.zscore == pytest.approx(rz, rel=1e-11, abs=1e-11)
                        assert sc.residual_momentum == pytest.approx(rmom, rel=1e-12, abs=1e-12)
                        ref_valid.append((sym, sc.zscore))

                ref_valid.sort(key=lambda x: x[1], reverse=True)
                exp_ranked = [s for s, _ in ref_valid]
                assert got.ranked_assets == exp_ranked
                assert got.top_n_assets == exp_ranked[:3]
                for r, sym in enumerate(exp_ranked, start=1):
                    assert got.asset_scores[sym].rank == r
