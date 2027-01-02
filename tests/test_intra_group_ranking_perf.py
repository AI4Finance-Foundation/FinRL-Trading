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


def test_duplicate_timestamps_equivalence_shared_and_misaligned():
    """_rank_group_core and compute_asset_score match identically on duplicate timestamps."""
    rng = np.random.default_rng(314)
    base_dates = pd.bdate_range("2024-01-02", periods=15)

    # Case 1: 15 raw rows with 3 duplicates inside the trailing 12 raw rows (12 unique dates total)
    shared_dup_idx = pd.DatetimeIndex(
        list(base_dates[:10]) + [base_dates[10], base_dates[10], base_dates[11], base_dates[12], base_dates[13]]
    )
    assert len(shared_dup_idx) == 15
    assert not shared_dup_idx.is_unique

    # Case 2: 20 raw rows with duplicates inside trailing 12 raw rows (> 12 unique dates total)
    long_dates = pd.bdate_range("2024-01-02", periods=18)
    long_dup_idx = pd.DatetimeIndex(
        list(long_dates[:12])
        + [
            long_dates[12],
            long_dates[12],
            long_dates[13],
            long_dates[14],
            long_dates[15],
            long_dates[16],
            long_dates[16],
            long_dates[17],
        ]
    )

    for dates_idx in (shared_dup_idx, long_dup_idx):
        n = len(dates_idx)
        g_vals = rng.normal(0.002, 0.01, n)
        a_vals = rng.normal(0.006, 0.015, n)
        b_vals = rng.normal(-0.002, 0.012, n)

        # Put distinct earlier duplicate values so keep="last" is verified
        dup_positions = np.where(dates_idx.duplicated(keep="last"))[0]
        a_vals[dup_positions] = 0.99
        g_vals[dup_positions] = -0.99

        grp = pd.Series(g_vals, index=dates_idx)
        asset_dict = {
            "A": pd.Series(a_vals, index=dates_idx),
            "B": pd.Series(b_vals, index=dates_idx),
        }
        # Distinct DatetimeIndex objects with identical timestamps
        asset_dict_distinct = {
            "A": pd.Series(a_vals, index=pd.DatetimeIndex(dates_idx._values, name="a")),
            "B": pd.Series(b_vals, index=pd.DatetimeIndex(dates_idx._values, name="b")),
        }

        for robust in (True, False):
            ranker = IntraGroupRanker(lookback_weeks=12, robust=robust)
            for d in (asset_dict, asset_dict_distinct):
                res_single = ranker.rank_group(d, grp, "g", ["A", "B"], dates_idx[-1], top_n=2)
                res_multi = ranker.rank_multiple_groups(
                    d, {"g": grp}, {"g": ["A", "B"]}, ["g"], dates_idx[-1], top_n=2
                )["g"]
                scores_vec, _ = rank_assets_in_group(d, grp, ["A", "B"], 12, top_n=2, robust=robust)

                for sym in ("A", "B"):
                    sc_ref = compute_asset_score(d[sym], grp, sym, lookback_periods=12, robust=robust)
                    assert sc_ref.is_valid is True
                    assert sc_ref.lookback_periods == 12
                    for sc_other in (res_single.asset_scores[sym], res_multi.asset_scores[sym], scores_vec[sym]):
                        assert sc_other.is_valid == sc_ref.is_valid
                        assert sc_other.lookback_periods == sc_ref.lookback_periods
                        assert sc_other.zscore == pytest.approx(sc_ref.zscore, rel=1e-12, abs=1e-12)
                        assert sc_other.residual_momentum == pytest.approx(sc_ref.residual_momentum, rel=1e-12, abs=1e-12)
                        assert sc_other.asset_return == pytest.approx(sc_ref.asset_return, rel=1e-12, abs=1e-12)
                        assert sc_other.group_return == pytest.approx(sc_ref.group_return, rel=1e-12, abs=1e-12)

    # Case 3: Misaligned duplicate timestamps (asset dup + group unique, asset unique + group dup, both dup)
    u_dates = pd.bdate_range("2024-01-02", periods=20)
    a_dup_idx = pd.DatetimeIndex(list(u_dates[:14]) + [u_dates[14], u_dates[14], u_dates[15], u_dates[16], u_dates[17]])
    g_dup_idx = pd.DatetimeIndex(list(u_dates[:13]) + [u_dates[13], u_dates[14], u_dates[15], u_dates[16], u_dates[17]])
    s_a_dup = pd.Series(rng.normal(0.005, 0.015, len(a_dup_idx)), index=a_dup_idx)
    s_a_uniq = pd.Series(rng.normal(0.005, 0.015, len(u_dates)), index=u_dates)
    g_uniq = pd.Series(rng.normal(0.001, 0.01, len(u_dates)), index=u_dates)
    g_dup = pd.Series(rng.normal(0.001, 0.01, len(g_dup_idx)), index=g_dup_idx)

    for a_ser, g_ser in ((s_a_dup, g_uniq), (s_a_uniq, g_dup), (s_a_dup, g_dup)):
        for robust in (True, False):
            ranker = IntraGroupRanker(lookback_weeks=12, robust=robust)
            sc_ref = compute_asset_score(a_ser, g_ser, "A", lookback_periods=12, robust=robust)
            res_single = ranker.rank_group({"A": a_ser}, g_ser, "g", ["A"], u_dates[-1], top_n=1)
            res_multi = ranker.rank_multiple_groups(
                {"A": a_ser}, {"g": g_ser}, {"g": ["A"]}, ["g"], u_dates[-1], top_n=1
            )["g"]
            scores_vec, _ = rank_assets_in_group({"A": a_ser}, g_ser, ["A"], 12, top_n=1, robust=robust)

            exp_common = len(
                a_ser[~a_ser.index.duplicated(keep="last")]
                .tail(12)
                .index.intersection(g_ser[~g_ser.index.duplicated(keep="last")].tail(12).index)
            )
            assert sc_ref.is_valid is True
            assert sc_ref.lookback_periods == exp_common
            for sc_other in (res_single.asset_scores["A"], res_multi.asset_scores["A"], scores_vec["A"]):
                assert sc_other.is_valid == sc_ref.is_valid
                assert sc_other.lookback_periods == sc_ref.lookback_periods
                assert sc_other.zscore == pytest.approx(sc_ref.zscore, rel=1e-12, abs=1e-12)
                assert sc_other.residual_momentum == pytest.approx(sc_ref.residual_momentum, rel=1e-12, abs=1e-12)


def test_consistency_non_positive_lookback_short_nan_slice_and_nullable_dtypes():
    """Verify lookback<=0 in rank_multiple_groups, short NaN slice counts, and nullable Float64/Int64 with pd.NA."""
    dates = pd.bdate_range("2024-01-02", periods=20)
    rng = np.random.default_rng(77)
    grp = pd.Series(rng.normal(0.001, 0.01, 20), index=dates)
    a = pd.Series(rng.normal(0.004, 0.012, 20), index=dates)
    b = pd.Series(rng.normal(-0.003, 0.012, 20), index=dates)

    # rank_multiple_groups with lookback_weeks <= 0 matches rank_group (populates invalid scores)
    for bad_lb in (0, -4):
        ranker = IntraGroupRanker(lookback_weeks=bad_lb)
        single = ranker.rank_group({"A": a, "B": b}, grp, "g", ["A", "A", "B", "MISSING"], dates[-1], top_n=2)
        multi = ranker.rank_multiple_groups(
            {"A": a, "B": b}, {"g": grp}, {"g": ["A", "A", "B", "MISSING"]}, ["g"], dates[-1], top_n=2
        )["g"]
        assert set(single.asset_scores.keys()) == {"A", "B", "MISSING"}
        assert set(multi.asset_scores.keys()) == {"A", "B", "MISSING"}
        for sym in ("A", "B", "MISSING"):
            assert single.asset_scores[sym] == multi.asset_scores[sym]
            assert multi.asset_scores[sym].is_valid is False
            assert multi.asset_scores[sym].rank == 999

    # Short aligned slice (< 0.8 * lookback) containing NaNs reports n_valid, matching compute_asset_score
    short_dates = dates[:8]
    short_grp = pd.Series(np.linspace(0.001, 0.008, 8), index=short_dates)
    short_a = pd.Series([0.01, np.nan, 0.02, np.nan, 0.015, np.nan, 0.02, 0.01], index=short_dates)
    sc_short = compute_asset_score(short_a, short_grp, "SHORT", lookback_periods=12, robust=True)
    vec_scores, _ = rank_assets_in_group({"SHORT": short_a}, short_grp, ["SHORT"], 12, robust=True)
    assert sc_short.is_valid is False
    assert sc_short.lookback_periods == 5
    assert vec_scores["SHORT"].lookback_periods == 5

    # Pandas nullable Float64 and Int64 Series containing pd.NA work cleanly on both aligned & misaligned paths
    for dtype in ("Float64", "Int64"):
        g_na = pd.Series(np.arange(100, 120), index=dates, dtype=dtype)
        g_na.iloc[-4] = pd.NA
        a_na = pd.Series(np.arange(110, 130), index=dates, dtype=dtype)
        a_na.iloc[-6] = pd.NA
        # Equivalent float64 series
        g_f64 = g_na.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        a_f64 = a_na.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        g_ref = pd.Series(g_f64, index=dates)
        a_ref = pd.Series(a_f64, index=dates)

        # Aligned fast path
        sc_got = compute_asset_score(a_na, g_na, "NA_AL", lookback_periods=12, robust=True)
        sc_exp = compute_asset_score(a_ref, g_ref, "NA_AL", lookback_periods=12, robust=True)
        assert sc_got.is_valid == sc_exp.is_valid
        assert sc_got.lookback_periods == sc_exp.lookback_periods
        assert sc_got.zscore == pytest.approx(sc_exp.zscore, rel=1e-12, abs=1e-12)
        assert sc_got.residual_momentum == pytest.approx(sc_exp.residual_momentum, rel=1e-12, abs=1e-12)

        vec_scores, _ = rank_assets_in_group({"NA_AL": a_na}, g_na, ["NA_AL"], 12, robust=True)
        assert vec_scores["NA_AL"].is_valid == sc_exp.is_valid
        assert vec_scores["NA_AL"].lookback_periods == sc_exp.lookback_periods
        assert vec_scores["NA_AL"].zscore == pytest.approx(sc_exp.zscore, rel=1e-12, abs=1e-12)

        # Misaligned fallback path with pd.NA
        sc_mis_got = compute_asset_score(a_na.iloc[:-1], g_na, "NA_MIS", lookback_periods=12, robust=True)
        sc_mis_exp = compute_asset_score(a_ref.iloc[:-1], g_ref, "NA_MIS", lookback_periods=12, robust=True)
        vec_mis, _ = rank_assets_in_group({"NA_MIS": a_na.iloc[:-1]}, g_na, ["NA_MIS"], 12, robust=True)
        assert sc_mis_got.is_valid == sc_mis_exp.is_valid
        assert vec_mis["NA_MIS"].lookback_periods == sc_mis_exp.lookback_periods
        assert vec_mis["NA_MIS"].zscore == pytest.approx(sc_mis_exp.zscore, rel=1e-12, abs=1e-12)

        # compute_residual_momentum with pd.NA
        mom_na = compute_residual_momentum(a_na, g_na, lookback_periods=12)
        mom_ref = compute_residual_momentum(a_ref, g_ref, lookback_periods=12)
        assert mom_na == pytest.approx(mom_ref, rel=1e-12, abs=1e-12)

    # Object-dtype Series containing pd.NA (where _mgr.blocks[0].values is an object ndarray)
    obj_a = pd.Series([0.01, pd.NA, 0.02, 0.015, 0.03], index=dates[:5], dtype=object)
    obj_g = pd.Series([0.005, 0.006, 0.01, 0.01, 0.012], index=dates[:5], dtype=object)
    sc_obj = compute_asset_score(obj_a, obj_g, "OBJ", lookback_periods=5, robust=True)
    vec_obj, _ = rank_assets_in_group({"OBJ": obj_a}, obj_g, ["OBJ"], 5, robust=True)
    assert sc_obj.is_valid is True
    assert sc_obj.lookback_periods == 4
    assert vec_obj["OBJ"].zscore == pytest.approx(sc_obj.zscore, rel=1e-12, abs=1e-12)
