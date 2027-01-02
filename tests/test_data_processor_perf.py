import numpy as np
import pandas as pd
import pytest

from src.data.data_processor import DataProcessor


def test_rsi_multi_symbol_flat_uptrend_downtrend_and_exact_equivalence():
    dp = DataProcessor()

    # Multi-symbol DataFrame: G0 normal oscillating, G1 flat (50.0), G2 monotonic up (100.0),
    # G3 monotonic down (0.0), G4 short (< 14 bars -> NaN)
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    osc = 100.0 + np.sin(np.arange(30) * 0.7) * 5.0 + np.arange(30) * 0.3
    flat = np.full(30, 100.0)
    up = np.linspace(100.0, 150.0, 30)
    down = np.linspace(150.0, 100.0, 30)
    short = np.linspace(100.0, 105.0, 8)

    df = pd.concat(
        [
            pd.DataFrame({"gvkey": "G0", "datadate": dates, "adj_close": osc}),
            pd.DataFrame({"gvkey": "G1", "datadate": dates, "adj_close": flat}),
            pd.DataFrame({"gvkey": "G2", "datadate": dates, "adj_close": up}),
            pd.DataFrame({"gvkey": "G3", "datadate": dates, "adj_close": down}),
            pd.DataFrame({"gvkey": "G4", "datadate": dates[:8], "adj_close": short}),
        ],
        ignore_index=True,
    )
    # Use duplicate index labels to verify no reset_index/reindex crash
    df.index = np.zeros(len(df), dtype=int)

    out = dp._calculate_rsi(df.copy(), period=14)
    assert not np.isinf(out["rsi_14"].to_numpy()).any()

    # G0 matches reference formula to machine precision
    s0 = pd.Series(osc)
    d0 = s0.diff()
    g0 = d0.where(d0 > 0, 0.0).rolling(14).mean()
    l0 = (-d0.where(d0 < 0, 0.0)).rolling(14).mean()
    ref_rsi0 = (100.0 - 100.0 / (1.0 + g0 / l0)).to_numpy()
    got_rsi0 = out.iloc[:30]["rsi_14"].to_numpy()
    assert np.isnan(got_rsi0[:14]).all()
    assert np.allclose(got_rsi0[14:], ref_rsi0[14:], rtol=1e-12, atol=1e-12)

    # G1 flat window -> 50.0 (NOT NaN!)
    got_flat = out.iloc[30:60]["rsi_14"].to_numpy()
    assert np.isnan(got_flat[:14]).all()
    assert np.allclose(got_flat[14:], 50.0)

    # G2 monotonic up -> 100.0
    got_up = out.iloc[60:90]["rsi_14"].to_numpy()
    assert np.isnan(got_up[:14]).all()
    assert np.allclose(got_up[14:], 100.0)

    # G3 monotonic down -> 0.0
    got_down = out.iloc[90:120]["rsi_14"].to_numpy()
    assert np.isnan(got_down[:14]).all()
    assert np.allclose(got_down[14:], 0.0)

    # G4 short (< period) -> all NaN (zero bleed from G3!)
    got_short = out.iloc[120:]["rsi_14"].to_numpy()
    assert np.isnan(got_short).all()

    # Interleaved (non-contiguous by gvkey, chronological within each gvkey) matches exact grouped RSI
    interleaved = df.iloc[:120].sort_values(["datadate", "gvkey"], kind="mergesort").reset_index(drop=True)
    out_int = dp._calculate_rsi(interleaved.copy(), period=14)
    for g, expected_slice in [("G0", got_rsi0), ("G1", got_flat), ("G2", got_up), ("G3", got_down)]:
        sub = out_int[out_int["gvkey"] == g].sort_values("datadate")["rsi_14"].to_numpy()
        assert np.allclose(sub[14:], expected_slice[14:], rtol=1e-12, atol=1e-12)


def test_macd_multi_symbol_exact_equivalence_uneven_nan_and_extreme_scales():
    dp = DataProcessor()
    rng = np.random.default_rng(17)

    # Multi-symbol with uneven lengths (3, 25, 80, 120 bars) and NaN price
    frames = []
    for idx, (g, n) in enumerate([("A", 3), ("B", 25), ("C", 80), ("D", 120)]):
        vals = rng.uniform(20.0, 200.0, size=n)
        if g == "C":
            vals[15] = np.nan
        frames.append(
            pd.DataFrame(
                {
                    "gvkey": g,
                    "datadate": pd.date_range("2023-01-02", periods=n, freq="B"),
                    "adj_close": vals,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    out = dp._calculate_macd(df.copy())

    # Exact parity with pandas per-group ewm(span=12/26/9)
    for g, grp in df.groupby("gvkey", sort=False):
        s = grp["adj_close"]
        ref_m = (s.ewm(span=12).mean() - s.ewm(span=26).mean()).to_numpy()
        ref_sig = (s.ewm(span=12).mean() - s.ewm(span=26).mean()).ewm(span=9).mean().to_numpy()
        sub = out[out["gvkey"] == g]
        assert np.allclose(sub["macd"].to_numpy(), ref_m, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert np.allclose(sub["macd_signal"].to_numpy(), ref_sig, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Extreme cross-group scale jump (1e12 -> 1e-3) must have zero cross-group EWM bleed
    ext_df = pd.concat(
        [
            pd.DataFrame({"gvkey": "HI", "datadate": pd.date_range("2024-01-02", periods=40, freq="B"), "adj_close": 1e12 + np.arange(40, dtype=float)}),
            pd.DataFrame({"gvkey": "LO", "datadate": pd.date_range("2024-01-02", periods=40, freq="B"), "adj_close": 1e-3 + np.arange(40, dtype=float) * 1e-5}),
        ],
        ignore_index=True,
    )
    ext_out = dp._calculate_macd(ext_df.copy())
    lo_ref = (ext_df.iloc[40:]["adj_close"].ewm(span=12).mean() - ext_df.iloc[40:]["adj_close"].ewm(span=26).mean()).to_numpy()
    assert np.allclose(ext_out.iloc[40:]["macd"].to_numpy(), lo_ref, rtol=1e-10, atol=1e-14)


def test_full_price_features_no_cross_group_bleed_and_duplicate_index_safety():
    dp = DataProcessor()
    rng = np.random.default_rng(99)
    dates = pd.date_range("2023-01-02", periods=260, freq="B")
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "gvkey": g,
                    "datadate": dates,
                    "prccd": 100.0 + idx * 20.0 + np.cumsum(rng.normal(0.1, 1.0, len(dates))),
                    "prcod": 100.0 + idx * 20.0,
                    "prchd": 120.0 + idx * 20.0,
                    "prcld": 90.0 + idx * 20.0,
                    "ajexdi": 1.0,
                }
            )
            for idx, g in enumerate(["G0", "G1", "G2"])
        ],
        ignore_index=True,
    )
    df.index = np.repeat(np.arange(10), len(df) // 10)  # duplicate index labels

    cleaned = dp._clean_price_data(df)
    feat = dp._engineer_price_features(cleaned)

    # Every group's initial warmup entries for daily_return, sma_200, volatility_20d/60d must be NaN (zero bleed)
    for g in ("G0", "G1", "G2"):
        sub = feat[feat["gvkey"] == g]
        assert np.isnan(sub["daily_return"].iloc[0])
        assert np.isfinite(sub["daily_return"].iloc[1])
        assert np.isnan(sub["sma_200"].iloc[:199]).all()
        assert np.isfinite(sub["sma_200"].iloc[199])
        assert np.isnan(sub["volatility_20d"].iloc[:20]).all()
        assert np.isfinite(sub["volatility_20d"].iloc[20])
        assert np.isnan(sub["volatility_60d"].iloc[:60]).all()
        assert np.isfinite(sub["volatility_60d"].iloc[60])
        assert np.isfinite(sub["rsi_14"].iloc[14])
        assert np.isfinite(sub["macd"].iloc[0])
        assert np.isfinite(sub["macd_signal"].iloc[0])


def test_fundamental_profit_margin_zero_revenue_and_missing_values_without_sector():
    dp = DataProcessor()
    qdates = pd.date_range("2022-03-31", periods=8, freq="QE")
    df = pd.DataFrame(
        {
            "gvkey": ["G0"] * 8 + ["G1"] * 8,
            "datadate": list(qdates) * 2,
            "prccd": [100.0 + i for i in range(8)] + [50.0 + i for i in range(8)],
            "ajexdi": [1.0] * 16,
            "revenue": [0.0, 100.0, 200.0, 0.0, 300.0, 400.0, 500.0, 600.0] * 2,
            "net_income": [10.0, 20.0, 30.0, -5.0, 60.0, 80.0, 100.0, 120.0] * 2,
            "metric_a": [1.0, np.nan, 3.0, 5.0, 2.0, np.nan, 6.0, 8.0] * 2,
        }
    )
    # Mixed string formats for duplicate date detection: append duplicate (G1, 2022-03-31) with slash format
    dup_row = df.iloc[[8]].copy()
    dup_row["datadate"] = qdates[0].strftime("%Y/%m/%d")
    df = pd.concat([df, dup_row], ignore_index=True)
    df_clean = dp._clean_fundamental_data(df)
    assert len(df_clean) == 16  # duplicate (G1, 2022-03-31) collapsed after pd.to_datetime

    eng = dp._engineer_fundamental_features(df_clean)
    assert not np.isinf(eng["profit_margin"].to_numpy()).any()
    assert eng.iloc[0]["profit_margin"] != eng.iloc[0]["profit_margin"] or np.isnan(eng.iloc[0]["profit_margin"])
    assert eng.iloc[1]["profit_margin"] == pytest.approx(0.20)

    # _handle_missing_values must NOT crash with KeyError when 'sector' column is absent
    filled = dp._handle_missing_values(eng)
    assert filled["metric_a"].isna().sum() == 0


def test_create_ml_dataset_zero_price_inf_sanitization_and_validation(tmp_path):
    dp = DataProcessor(data_dir=str(tmp_path))
    dates = pd.date_range("2023-01-02", periods=120, freq="B")
    fund = pd.DataFrame(
        {
            "gvkey": ["G0"] * 4 + ["G1"] * 4,
            "datadate": [dates[0], dates[20], dates[40], dates[60]] * 2,
            "adj_price": [100.0, 102.0, 104.0, 106.0, 50.0, 51.0, 52.0, 53.0],
            "profit_margin": [0.1, 0.2, np.inf, 0.15, 0.05, 0.08, 0.09, 0.12],
        }
    )
    prices = pd.DataFrame(
        {
            "gvkey": ["G0"] * 120 + ["G1"] * 120,
            "datadate": list(dates) * 2,
            "adj_close": [0.0] + [100.0 + i for i in range(119)] + [50.0 + i * 0.5 for i in range(120)],
        }
    )
    fp = tmp_path / "fund.csv"
    pp = tmp_path / "prices.csv"
    fund.to_csv(fp, index=False)
    prices.to_csv(pp, index=False)

    X, y = dp.create_ml_dataset(str(fp), str(pp), target_period=63)
    assert len(X) > 0
    assert len(X) == len(y)
    assert np.isfinite(X.to_numpy()).all()
    assert np.isfinite(y.to_numpy()).all()

    with pytest.raises(ValueError):
        dp.create_ml_dataset(str(fp), str(pp), target_period=0)
    with pytest.raises(ValueError):
        dp._calculate_rsi(pd.DataFrame({"gvkey": ["G0"], "adj_close": [100.0]}), period=0)
