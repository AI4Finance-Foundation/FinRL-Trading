"""Regression, lookahead prevention, numerical hygiene, and parity tests for ml_bucket_selection."""

from enum import Enum, IntEnum
import math

import numpy as np
import pandas as pd
import pytest

from src.strategies import ml_bucket_selection as mbs
from src.strategies.ml_bucket_selection import (
    combine_dual_scores,
    compute_inverse_mse_weights,
    compute_panel_momentum,
    compute_top_k_summary,
    datadate_to_tradedate,
    filter_point_in_time_universe,
    fit_feature_preprocessor,
    map_sectors_to_buckets,
    prepare_ml_features,
    run_bucket,
    transform_features,
)


class _Level(IntEnum):
    ZERO = 0
    THREE = 3
    FIVE = 5


class _Frac(float, Enum):
    ZERO = 0.0
    HALF = 0.5
    NINETY_NINE = 0.99


def test_sector_mapping_handles_na_whitespace_and_non_strings():
    s = pd.Series(
        ["Information Technology", "  Financials  ", None, np.nan, pd.NA, 123, "Unknown Sector"],
        index=list("abcdefg"),
    )
    mapped = map_sectors_to_buckets(s)
    assert mapped.loc["a"] == "growth_tech"
    assert mapped.loc["b"] == "cyclical"
    assert pd.isna(mapped.loc["c"])
    assert pd.isna(mapped.loc["d"])
    assert pd.isna(mapped.loc["e"])
    assert pd.isna(mapped.loc["f"])
    assert pd.isna(mapped.loc["g"])


def test_panel_momentum_matches_reference_and_guards_zero_price_duplicates_and_na_tics():
    # Unsorted panel with duplicate (tic, datadate), zero price, NaN, and null ticker
    df = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL", "AAPL", "AAPL", "AAPL", "AAPL", "AAPL", "ZERO", "ZERO", None, None],
            "datadate": [
                "2024-06-30",
                "2024-03-31",
                "2024-03-31",  # duplicate
                "2024-09-30",
                "2024-12-31",
                "2025-03-31",
                "2025-06-30",
                "2024-03-31",
                "2024-06-30",
                "2024-03-31",
                "2024-06-30",
            ],
            "trade_price": pd.Series(
                [110.0, 100.0, 100.0, 121.0, 100.0, 120.0, 150.0, 100.0, 0.0, 50.0, 100.0],
                dtype="Float64",
            ),
            "EPS": [2.0, 1.0, 1.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 1.0, 9.0],
            "roe": [0.2, 0.1, 0.1, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2, 0.1, 0.9],
            "gross_margin": [0.5] * 11,
            "operating_margin": [0.2] * 11,
        }
    )
    snap = df.copy()
    out = compute_panel_momentum(df)
    pd.testing.assert_frame_equal(df, snap)  # immutability

    # Check AAPL at 2025-06-30 (index 6): 6 unique quarters [100, 110, 121, 100, 120, 150]
    # -> ret_1q = 150/120 - 1 = 0.25, ret_4q = 150/110 - 1 = 4/11
    assert math.isclose(float(out.loc[6, "ret_1q"]), 0.25, rel_tol=1e-12)
    assert math.isclose(float(out.loc[6, "ret_4q"]), 150.0 / 110.0 - 1.0, rel_tol=1e-12)
    assert math.isclose(float(out.loc[6, "eps_chg"]), 1.0, rel_tol=1e-12)

    # ZERO at 2024-06-30 had price=0 after prev=100 -> valid -100% return
    assert math.isclose(float(out.loc[8, "ret_1q"]), -1.0, rel_tol=1e-12)
    zero_df = pd.DataFrame(
        {
            "tic": ["ZERO", "ZERO", "ZERO"],
            "datadate": ["2024-03-31", "2024-06-30", "2024-09-30"],
            "trade_price": [100.0, 0.0, 50.0],
            "EPS": [1.0, 2.0, 3.0],
        }
    )
    z_out = compute_panel_momentum(zero_df)
    assert math.isclose(float(z_out.loc[1, "ret_1q"]), -1.0, rel_tol=1e-12)
    assert pd.isna(z_out.loc[2, "ret_1q"])  # 50 / 0 guarded -> NaN, never +inf

    # Two None tickers must NOT bridge across each other (code == -1)
    assert pd.isna(out.loc[10, "ret_1q"])
    assert pd.isna(out.loc[10, "eps_chg"])

    # Reject complex / bool columns
    with pytest.raises(ValueError):
        compute_panel_momentum(pd.DataFrame({"tic": ["A"], "datadate": ["2024-03-31"], "trade_price": [1 + 2j]}))
    with pytest.raises(ValueError):
        compute_panel_momentum(pd.DataFrame({"tic": ["A"], "datadate": ["2024-03-31"], "trade_price": [True]}))


def test_feature_preprocessor_fixes_inf_order_and_eliminates_lookahead_leakage():
    # Train rows have finite values around [10..20], plus an inf row; future infer row has extreme outlier 1e6
    train_df = pd.DataFrame(
        {
            "pe": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, np.inf, np.nan],
            "ret_1q": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, -np.inf, np.nan],
            "ret_4q": [0.04, 0.08, 0.12, 0.16, 0.20, 0.24, np.nan, np.inf],
        }
    )
    infer_df = pd.DataFrame(
        {
            "pe": [15.0, 1e6, -np.inf],
            "ret_1q": [0.03, 1e5, np.nan],
            "ret_4q": [0.12, -1e5, np.nan],
        }
    )

    # Fit strictly on train_df -> infer_df extreme values MUST NOT alter train medians or bounds
    state = fit_feature_preprocessor(train_df, ["pe", "ret_1q", "ret_4q", "ret_accel"])
    assert math.isclose(state.medians["pe"], 15.0, rel_tol=1e-12)
    expected_p99 = float(np.quantile([10.0, 12.0, 14.0, 15.0, 16.0, 18.0, 20.0, 15.0], 0.99))
    assert math.isclose(state.upper_bounds["pe"], expected_p99, rel_tol=1e-12)
    # ±inf in train_df must be imputed with finite median (15.0), NEVER 0.0!
    transformed_train = transform_features(train_df, state)
    assert math.isclose(float(transformed_train.loc[6, "pe"]), 15.0, rel_tol=1e-12)
    assert math.isclose(float(transformed_train.loc[7, "pe"]), 15.0, rel_tol=1e-12)
    assert math.isclose(float(transformed_train.loc[6, "ret_1q"]), state.medians["ret_1q"], rel_tol=1e-12)
    assert np.all(np.isfinite(transformed_train.to_numpy()))

    # Transform infer_df: extreme 1e6 and -inf are clipped/imputed using train-only bounds
    transformed_infer = transform_features(infer_df, state)
    assert math.isclose(float(transformed_infer.loc[1, "pe"]), expected_p99, rel_tol=1e-12)
    assert math.isclose(float(transformed_infer.loc[2, "pe"]), 15.0, rel_tol=1e-12)
    assert np.all(np.isfinite(transformed_infer.to_numpy()))

    # Full panel with explicit train-only fit_mask
    full = pd.concat([train_df, infer_df], ignore_index=True)
    mask = np.array([True] * len(train_df) + [False] * len(infer_df))
    out_full, state2 = prepare_ml_features(full, ["pe", "ret_1q", "ret_4q", "ret_accel"], fit_mask=mask)
    assert state2 == state
    assert np.all(np.isfinite(out_full.to_numpy()))

    # Scalar hygiene & IntEnum/float-Enum support
    s_enum = fit_feature_preprocessor(train_df, ["pe"], lower_q=_Frac.ZERO, upper_q=_Frac.NINETY_NINE)
    assert s_enum.lower_bounds["pe"] <= s_enum.upper_bounds["pe"]
    for bad in (True, np.bool_(False), 1 + 2j, np.complex128(0.01), float("nan"), -0.1, 1.5):
        with pytest.raises(ValueError):
            fit_feature_preprocessor(train_df, ["pe"], lower_q=bad)


def test_point_in_time_universe_filter_unsorted_hist_tz_and_no_lookahead():
    # Deliberately UNSORTED hist_df with duplicate date (keep last) and tz-aware timestamps
    hist_df = pd.DataFrame(
        {
            "date": [
                "2024-09-01 00:00:00+00:00",
                "2024-06-01 00:00:00+00:00",
                "2024-06-01 00:00:00+00:00",  # duplicate keeps last -> AAPL, MSFT
                "2023-12-01 00:00:00+00:00",
            ],
            "tickers": [
                "AAPL, NVDA",
                "AAPL, OLD",
                "AAPL, MSFT",
                "AAPL",
            ],
        }
    )
    panel = pd.DataFrame(
        {
            "tic": ["AAPL", "OLD", "NVDA", "AAPL", "MSFT", "NVDA", "AAPL", "FUTURE"],
            "datadate": [
                "2023-09-30",  # tradedate 2023-12-01 -> {AAPL} -> AAPL kept
                "2023-09-30",  # tradedate 2023-12-01 -> OLD NOT in {AAPL} -> dropped (prevents lookahead!)
                "2024-03-31",  # tradedate 2024-06-01 -> NVDA NOT in {AAPL, MSFT} -> dropped
                "2024-03-31",  # tradedate 2024-06-01 -> AAPL kept
                "2024-03-31",  # tradedate 2024-06-01 -> MSFT kept
                "2024-06-30",  # tradedate 2024-09-01 -> NVDA kept
                "latest",      # synthetic -> kept
                "2024-06-30",  # FUTURE not in {AAPL, NVDA} -> dropped
            ],
        }
    )
    filtered = filter_point_in_time_universe(panel, hist_df, verbose=False)
    assert filtered["tic"].tolist() == ["AAPL", "AAPL", "MSFT", "NVDA", "AAPL"]
    assert filtered["datadate"].tolist() == ["2023-09-30", "2024-03-31", "2024-03-31", "2024-06-30", "latest"]


def test_combine_dual_scores_arbitrary_alpha_missing_fallback_dedup_and_na_ranks():
    # Bucket preds has a duplicate (tic, datadate) and a ticker missing from unified_preds
    bucket_preds = pd.DataFrame(
        {
            "bucket": ["growth_tech"] * 4,
            "datadate": ["2025-12-31"] * 4,
            "tic": ["A", "A", "B", "C"],
            "predicted_return": [0.10, 0.30, 0.20, 0.05],  # duplicate A keeps 0.30
            "y_return": [0.25, 0.25, 0.10, -0.05],
        }
    )
    unified_preds = pd.DataFrame(
        {
            "tic": ["A", "B"],  # C is missing from unified_preds!
            "datadate": ["2025-12-31", "2025-12-31"],
            "predicted_return": [0.40, 0.10],
        }
    )

    # Arbitrary alpha=0.4 (not in default [0, 0.3, 0.5, 0.7, 1.0]) must NOT raise KeyError
    dual = combine_dual_scores(bucket_preds, unified_preds, alpha=0.4)
    assert len(dual) == 3  # deduplicated A, B, C (no Cartesian explosion!)
    assert "dual_score" in dual.columns
    assert "rank_dual" in dual.columns
    assert np.all(np.isfinite(dual["dual_score"].to_numpy()))  # C fell back cleanly to bucket_pctile
    assert dual["rank_dual"].notna().all()

    # Manual check for alpha=0.4 on A and B, and fallback on C
    c_row = dual.loc[dual["tic"] == "C"].iloc[0]
    assert math.isclose(float(c_row["dual_score"]), float(c_row["bucket_pctile"]), rel_tol=1e-12)
    a_row = dual.loc[dual["tic"] == "A"].iloc[0]
    assert math.isclose(
        float(a_row["dual_score"]),
        0.4 * float(a_row["unified_pctile"]) + 0.6 * float(a_row["bucket_pctile"]),
        rel_tol=1e-12,
    )

    # All-NaN group produces nullable Int64 (<NA>) without IntCastingNaNError
    all_nan_bp = pd.DataFrame(
        {"bucket": ["cyclical"], "datadate": ["2025-12-31"], "tic": ["X"], "predicted_return": [np.nan]}
    )
    dual_nan = combine_dual_scores(all_nan_bp, pd.DataFrame(), alpha=0.5)
    assert str(dual_nan["rank_dual"].dtype) == "Int64"
    assert dual_nan["rank_dual"].isna().all()

    # Reject invalid alpha values (bool, complex, NaN, <0, >1)
    for bad_alpha in (-0.1, 1.1, True, np.bool_(False), 0.5 + 0j, np.complex128(0.5), float("nan"), float("inf")):
        with pytest.raises(ValueError):
            combine_dual_scores(bucket_preds, unified_preds, alpha=bad_alpha)


def test_compute_inverse_mse_weights_and_top_k_summary_parity():
    # Zero MSE -> equal-weight the zero-MSE models (never all-zero weights!)
    w_zero = compute_inverse_mse_weights({"A": 0.0, "B": 0.0, "C": 1.0})
    assert math.isclose(w_zero["A"], 0.5, rel_tol=1e-12)
    assert math.isclose(w_zero["B"], 0.5, rel_tol=1e-12)
    assert w_zero["C"] == 0.0

    # All inf MSE (empty validation split) -> equal weights
    w_inf = compute_inverse_mse_weights({"A": float("inf"), "B": float("inf")})
    assert math.isclose(w_inf["A"], 0.5, rel_tol=1e-12)
    assert math.isclose(w_inf["B"], 0.5, rel_tol=1e-12)

    # Exact positive MSE
    w_pos = compute_inverse_mse_weights({"A": 1.0, "B": 3.0})
    assert math.isclose(w_pos["A"], 0.75, rel_tol=1e-12)
    assert math.isclose(w_pos["B"], 0.25, rel_tol=1e-12)

    # compute_top_k_summary exact parity vs pandas groupby + nsmallest across 12 quarters x 4 buckets
    rng = np.random.default_rng(77)
    quarters = [f"{y}-{q}" for y in range(2022, 2025) for q in ("03-31", "06-30", "09-30", "12-31")]
    buckets = ["growth_tech", "cyclical", "real_assets", "defensive"]
    rows = []
    for q in quarters:
        for b in buckets:
            for i in range(15):
                rows.append(
                    {
                        "bucket": b,
                        "datadate": q,
                        "tic": f"{b[:2]}{i:02d}",
                        "r1": float(rng.normal()),
                        "r2": float(rng.normal()),
                        "y_return": float(rng.normal(0.02, 0.10)),
                    }
                )
    panel = pd.DataFrame(rows)
    # Inject a NaN rank to verify safe placement at end
    panel.loc[0, "r1"] = np.nan

    summaries = compute_top_k_summary(panel, ("bucket", "datadate"), ("r1", "r2"), top_k=5)
    for rcol in ("r1", "r2"):
        ref_vals = {}
        for (b, q), grp in panel.groupby(["bucket", "datadate"]):
            top5 = grp.nsmallest(5, rcol)["y_return"]
            if top5.notna().any():
                ref_vals[(b, q)] = float(top5.mean()) * 100.0
        for _, row in summaries[rcol].iterrows():
            key = (row["bucket"], row["datadate"])
            if key in ref_vals:
                assert math.isclose(float(row[rcol]), ref_vals[key], rel_tol=1e-12, abs_tol=1e-12)


def test_run_bucket_end_to_end_dedup_zero_val_empty_val_and_inf_target():
    rng = np.random.default_rng(101)
    quarters = [
        "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
        "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
        "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31",
        "2026-03-31",
    ]
    rows = []
    for q_idx, q in enumerate(quarters):
        for s_idx in range(15):
            x1 = float(rng.normal())
            x2 = float(rng.normal())
            y = 0.05 * x1 - 0.03 * x2 + float(rng.normal(0, 0.02))
            rows.append(
                {
                    "tic": f"TECH{s_idx:02d}",
                    "datadate": q,
                    "f1": x1,
                    "f2": x2,
                    "y_return": y,
                }
            )
    # Add duplicate row and an inf y_return row that must be ignored in train
    rows.append(rows[0].copy())
    rows.append({**rows[1], "y_return": float("inf")})
    bdf = pd.DataFrame(rows)

    preds, results, imps = run_bucket(
        "growth_tech",
        bdf,
        ["f1", "f2"],
        val_cutoff="2025-12-31",
        val_quarters=3,
        verbose=False,
        n_jobs=1,
    )
    assert len(preds) == 15  # deduplicated inference quarter (no duplicate double-counting)
    assert preds["predicted_return"].notna().all()
    assert preds["pred_ensemble_avg"].notna().all()
    assert len(results) > 0
    assert len(imps) > 0

    # Edge case: val_quarters=0 (no validation split) must NOT crash with NoneType.predict or zero ensemble
    preds0, _, _ = run_bucket(
        "growth_tech",
        bdf,
        ["f1", "f2"],
        val_cutoff="2025-12-31",
        val_quarters=_Level.ZERO,
        verbose=False,
        n_jobs=1,
    )
    assert len(preds0) == 15
    assert np.all(np.isfinite(preds0["predicted_return"].to_numpy()))
    assert np.all(np.isfinite(preds0["pred_ensemble_avg"].to_numpy()))
    assert not np.allclose(preds0["pred_ensemble_avg"].to_numpy(), 0.0)

    # Edge case: insufficient train data (< 2 rows) returns 3 empty values cleanly
    tiny_preds, tiny_res, tiny_imp = run_bucket(
        "growth_tech",
        bdf.iloc[:1],
        ["f1", "f2"],
        val_cutoff="2025-12-31",
        val_quarters=1,
        verbose=False,
    )
    assert tiny_preds.empty and tiny_res == [] and tiny_imp == []
