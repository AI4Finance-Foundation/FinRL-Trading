"""Regression, numerical stability, edge-case, and parity tests for performance_analyzer."""

from enum import IntEnum
import math

import numpy as np
import pandas as pd
import pytest

from src.trading import performance_analyzer as pa
from src.trading.performance_analyzer import (
    _compute_daily_returns,
    align_portfolio_and_benchmarks,
    calculate_returns,
    compute_extended_metrics,
    compute_metrics_batch,
    compute_metrics_table,
    compute_performance_metrics,
    compute_rolling_metrics,
)


def _reference_metrics(series: pd.Series, risk_free_rate: float = 0.02, ann: float = 252.0):
    """Reference implementation matching master semantics on strictly positive finite series."""
    if series is None or len(series) < 2:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
        }
    s = pd.Series(series).astype(float).dropna()
    if len(s) < 2:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
        }
    total_return = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
    dr = s.pct_change(fill_method=None).dropna()
    n = len(dr)
    compounded = float((1.0 + dr).prod())
    annual_return = (compounded ** (ann / n) - 1.0) * 100.0
    annual_volatility = float(dr.std(ddof=0)) * math.sqrt(ann) * 100.0
    sharpe_ratio = ((annual_return / 100.0) - risk_free_rate) / (annual_volatility / 100.0) if annual_volatility > 1e-12 else 0.0
    rolling_max = s.cummax()
    max_drawdown = float((s / rolling_max - 1.0).min()) * 100.0
    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "annual_volatility": float(annual_volatility),
        "sharpe_ratio": float(sharpe_ratio),
        "max_drawdown": float(max_drawdown),
    }


def _reference_rolling(series: pd.Series, window: int, risk_free_rate: float = 0.02, ann: float = 252.0, mar: float = 0.0):
    vals, idx = pa._extract_float64_1d(series)
    m = len(vals) - window + 1
    rows = []
    for k in range(m):
        sub = pd.Series(vals[k : k + window], index=idx[k : k + window] if idx is not None else None)
        core = _reference_metrics(sub, risk_free_rate=risk_free_rate, ann=ann)
        dr = sub.to_numpy(dtype=np.float64)
        r = dr[1:] / dr[:-1] - 1.0
        mar_daily = math.expm1(math.log1p(mar) / ann) if mar != 0.0 else 0.0
        ds = np.minimum(r - mar_daily, 0.0)
        ddev = math.sqrt(float(np.mean(ds * ds))) * math.sqrt(ann)
        sortino = ((core["annual_return"] / 100.0) - risk_free_rate) / ddev if ddev > 1e-12 else 0.0
        core = {
            "total_return": core["total_return"],
            "annual_return": core["annual_return"],
            "annual_volatility": core["annual_volatility"],
            "sharpe_ratio": core["sharpe_ratio"],
            "sortino_ratio": sortino,
            "max_drawdown": core["max_drawdown"],
        }
        rows.append(core)
    out_idx = idx[window - 1 :] if idx is not None else pd.RangeIndex(window - 1, len(vals))
    return pd.DataFrame(rows, index=out_idx)


class _Priority(IntEnum):
    LOW = 2
    HIGH = 5


def test_import_is_warning_free_and_has_no_stdout(capsys):
    assert pa.TRADING_DAYS_PER_YEAR == 252
    captured = capsys.readouterr()
    assert captured.out == ""


def test_calculate_returns_and_daily_returns_edge_cases():
    # Empty / missing column / zero start / NaN / inf / negative start
    assert calculate_returns(pd.DataFrame(), "equity") == 0.0
    assert calculate_returns(pd.DataFrame({"other": [100.0, 110.0]}), "equity") == 0.0
    assert calculate_returns(pd.DataFrame({"equity": [0.0, 100.0]}), "equity") == 0.0
    assert calculate_returns(pd.DataFrame({"equity": [-10.0, 100.0]}), "equity") == 0.0
    assert calculate_returns(pd.DataFrame({"equity": [np.nan, np.inf, -np.inf]}), "equity") == 0.0

    # Unsorted & duplicate DatetimeIndex (keep last in input order, then chronological)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-03"]),
            "equity": [120.0, 100.0, 110.0],
        }
    )
    # After dedup(keep='last') -> (2024-01-03: 110, 2024-01-01: 100) -> sorted -> [100, 110] -> +10%
    df_idx = df.set_index("date")
    assert math.isclose(calculate_returns(df_idx, "equity"), 10.0, rel_tol=1e-12)

    # Nullable Float64 / Int64 with pd.NA and float32 precision
    s_null = pd.Series([100.0, pd.NA, 125.0], dtype="Float64")
    assert math.isclose(calculate_returns(pd.DataFrame({"equity": s_null}), "equity"), 25.0, rel_tol=1e-12)

    s_f32 = pd.Series(np.array([100.0, 105.0, 115.0], dtype=np.float32))
    assert math.isclose(calculate_returns(pd.DataFrame({"equity": s_f32}), "equity"), 15.0, rel_tol=1e-6)

    # Rejects complex and bool
    with pytest.raises(ValueError):
        calculate_returns(pd.DataFrame({"equity": [1 + 2j, 3 + 4j]}), "equity")
    with pytest.raises(ValueError):
        calculate_returns(pd.DataFrame({"equity": [True, False]}), "equity")

    # _compute_daily_returns guards zero/negative denominators and handles duplicate dates cleanly
    s_gap = pd.Series(
        [100.0, 0.0, 110.0, np.inf, 121.0],
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
    )
    dr = _compute_daily_returns(s_gap)
    assert np.all(np.isfinite(dr.to_numpy()))
    assert math.isclose(float(dr.iloc[0]), -1.0, rel_tol=1e-12)
    assert math.isclose(float(dr.iloc[1]), 0.10, rel_tol=1e-12)


def test_long_horizon_compounding_no_overflow_and_bankruptcy_no_complex():
    # 60-year daily series where (1 + r).prod() reaches ~1e286 without overflowing log1p/expm1
    n_days = 60 * 252
    daily_r = np.full(n_days, 0.045)
    vals = np.empty(n_days + 1, dtype=np.float64)
    vals[0] = 1.0
    vals[1:] = np.exp(np.cumsum(np.log1p(daily_r)))
    assert np.all(np.isfinite(vals))
    res = compute_performance_metrics(pd.Series(vals))
    expected_ann = math.expm1(math.log1p(0.045) * 252.0) * 100.0
    assert math.isfinite(res["annual_return"])
    assert math.isclose(res["annual_return"], expected_ann, rel_tol=1e-9)

    # Series where naive (1 + r).prod() ** (252 / n) overflows float64 when compounded > 1e308
    # (oscillating returns keep equity bounded near 100 while (1 + r) product stays tractable)
    n_long = 20_000
    vals_long = np.empty(n_long + 1, dtype=np.float64)
    vals_long[0] = 100.0
    r_long = np.where(np.arange(n_long) % 2 == 0, 0.01, -0.01 / 1.01)
    vals_long[1:] = 100.0 * np.exp(np.cumsum(np.log1p(r_long)))
    res_long = compute_performance_metrics(pd.Series(vals_long))
    assert math.isfinite(res_long["annual_return"])

    # Total wipeout (-100%) must return -100.0 annual_return, NEVER raise TypeError on complex
    wipeout = pd.Series([100.0, 80.0, 40.0, 0.0], index=pd.bdate_range("2024-01-01", periods=4))
    res_w = compute_performance_metrics(wipeout)
    assert res_w["total_return"] == -100.0
    assert res_w["annual_return"] == -100.0
    assert res_w["max_drawdown"] == -100.0

    # Series hitting negative equity then bouncing positive must NOT fake positive annual return
    neg_bounce = pd.Series([100.0, -20.0, 120.0], index=pd.bdate_range("2024-01-01", periods=3))
    res_nb = compute_performance_metrics(neg_bounce)
    assert res_nb["annual_return"] == -100.0

    # Zero-variance constant series -> 0 vol, 0 Sharpe, 0 drawdown
    flat = pd.Series([100.0] * 20, index=pd.bdate_range("2024-01-01", periods=20))
    res_flat = compute_performance_metrics(flat)
    assert res_flat["total_return"] == 0.0
    assert res_flat["annual_return"] == 0.0
    assert res_flat["annual_volatility"] == 0.0
    assert res_flat["sharpe_ratio"] == 0.0
    assert res_flat["max_drawdown"] == 0.0


def test_scalar_validation_rejects_bool_complex_nonfinite_and_accepts_intenum():
    s = pd.Series([100.0, 102.0, 105.0], index=pd.bdate_range("2024-01-01", periods=3))

    # Accepts IntEnum and numpy real scalars
    m_enum = compute_performance_metrics(s, risk_free_rate=_Priority.LOW)
    m_plain = compute_performance_metrics(s, risk_free_rate=2.0)
    assert m_enum == m_plain

    for bad in (True, np.bool_(True), 1 + 2j, np.complex64(0.02), np.complex128(0.02), float("nan"), float("inf"), "0.02", None):
        with pytest.raises(ValueError):
            compute_performance_metrics(s, risk_free_rate=bad)
        with pytest.raises(ValueError):
            compute_extended_metrics(s, mar=bad)
        with pytest.raises(ValueError):
            compute_rolling_metrics(s, window=bad)
        with pytest.raises(ValueError):
            compute_metrics_batch(pd.DataFrame({"A": s}), risk_free_rate=bad)

    for bad_win in (0, 1, -5, 2.5, True, np.complex128(3)):
        with pytest.raises(ValueError):
            compute_rolling_metrics(s, window=bad_win)

    for bad_ann in (0, -252, True, float("nan"), float("inf"), np.complex128(252)):
        with pytest.raises(ValueError):
            compute_performance_metrics(s, trading_days_per_year=bad_ann)


def test_extended_metrics_drawdown_durations_sortino_calmar_and_tail_risk():
    # Two clear underwater spells: [120 -> 108 -> 100 -> 120] (len 2) and [140 -> 112 -> 119 -> 140] (len 2)
    # Plus an unrecovered trailing spell [140 -> 135 -> 130] (len 2) -> spells [2, 2, 2]
    dates = pd.bdate_range("2024-01-01", periods=12)
    vals = pd.Series(
        [100.0, 120.0, 108.0, 100.0, 120.0, 140.0, 112.0, 119.0, 140.0, 150.0, 135.0, 130.0],
        index=dates,
    )
    ext = compute_extended_metrics(vals, risk_free_rate=0.02, mar=0.0)
    assert ext["max_drawdown_duration"] == 2.0
    assert math.isclose(ext["avg_drawdown_duration"], 2.0, rel_tol=1e-12)
    assert math.isclose(ext["underwater_pct"], (6.0 / 12.0) * 100.0, rel_tol=1e-12)
    assert ext["max_drawdown"] < 0.0
    assert ext["calmar_ratio"] > 0.0
    assert ext["sortino_ratio"] > 0.0
    assert ext["cvar_95"] <= ext["var_95"] + 1e-12
    assert ext["n_periods"] == 11

    # Monotonically increasing series -> never underwater, 0 downside dev -> sortino=0, calmar=0
    up = pd.Series(np.linspace(100.0, 200.0, 10), index=dates[:10])
    ext_up = compute_extended_metrics(up)
    assert ext_up["max_drawdown"] == 0.0
    assert ext_up["max_drawdown_duration"] == 0.0
    assert ext_up["avg_drawdown_duration"] == 0.0
    assert ext_up["underwater_pct"] == 0.0
    assert ext_up["calmar_ratio"] == 0.0
    assert ext_up["sortino_ratio"] == 0.0
    assert ext_up["win_rate"] == 100.0


def test_rolling_metrics_exact_parity_randomized_and_float32_and_nullable():
    rng = np.random.default_rng(12345)
    for dtype in (np.float64, np.float32):
        vals = (100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=350)))).astype(dtype)
        idx = pd.bdate_range("2023-01-02", periods=350)
        s = pd.Series(vals, index=idx)
        for win in (21, 63, 126):
            got = compute_rolling_metrics(s, window=win, risk_free_rate=0.03, mar=0.01)
            ref = _reference_rolling(s, window=win, risk_free_rate=0.03, ann=252.0, mar=0.01)
            assert list(got.columns) == list(ref.columns)
            assert got.index.equals(ref.index)
            tol = 1e-5 if dtype is np.float32 else 1e-11
            for col in got.columns:
                np.testing.assert_allclose(got[col].to_numpy(), ref[col].to_numpy(), rtol=tol, atol=tol)

    # Nullable Float64 with pd.NA and duplicate unsorted DatetimeIndex
    vals_null = [100.0, 102.0, pd.NA, 105.0, 101.0, 108.0, 112.0, 109.0, 115.0]
    idx_dup = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-02", "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"])
    s_null = pd.Series(vals_null, index=idx_dup, dtype="Float64")
    roll = compute_rolling_metrics(s_null, window=4)
    # 9 input entries -> 1 pd.NA dropped + 1 duplicate timestamp deduped -> 7 clean observations -> 4 windows
    assert len(roll) == 7 - 4 + 1
    assert roll.index.is_monotonic_increasing
    assert roll.index.is_unique
    assert np.all(np.isfinite(roll.to_numpy()))
    ref_null = _reference_rolling(s_null, window=4)
    for col in roll.columns:
        np.testing.assert_allclose(roll[col].to_numpy(), ref_null[col].to_numpy(), rtol=1e-11, atol=1e-11)

    # Empty / short series returns empty DataFrame with expected columns
    short = compute_rolling_metrics(pd.Series([100.0, 101.0]), window=5)
    assert short.empty
    assert list(short.columns) == [
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
    ]


def test_metrics_batch_exact_parity_with_single_series_including_dirty_and_nullable():
    rng = np.random.default_rng(999)
    idx = pd.bdate_range("2020-01-02", periods=300)
    panel = pd.DataFrame(
        {
            "S0": 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=300))),
            "S1": 100.0 * np.exp(np.cumsum(rng.normal(-0.0002, 0.02, size=300))),
            "S2_FLAT": np.full(300, 50.0),
            "S3_WIPEOUT": np.concatenate([[100.0, 90.0, 0.0], np.full(297, 50.0)]),
            "S4_ZEROSTART": np.concatenate([[0.0], np.linspace(10.0, 20.0, 299)]),
            "S5_NAN": np.where(np.arange(300) % 37 == 0, np.nan, 100.0 + np.arange(300) * 0.5),
            "S6_INF": np.where(np.arange(300) == 5, np.inf, 100.0 + np.arange(300) * 0.2),
        },
        index=idx,
    )
    panel_snap = panel.copy()
    batch = compute_metrics_batch(panel, risk_free_rate=0.02)
    pd.testing.assert_frame_equal(panel, panel_snap)  # input immutability

    for col in panel.columns:
        single = compute_performance_metrics(panel[col], risk_free_rate=0.02)
        for k, v in single.items():
            assert math.isclose(float(batch.loc[col, k]), float(v), rel_tol=1e-12, abs_tol=1e-12), f"{col}.{k}"

    # Nullable Float64 columns
    panel_null = pd.DataFrame({"A": pd.Series([100, 110, 105, 120], dtype="Int64"), "B": pd.Series([50, pd.NA, 55, 60], dtype="Int64")})
    b_null = compute_metrics_batch(panel_null)
    assert b_null.shape == (2, 5)
    assert np.all(np.isfinite(b_null.to_numpy()))


def test_alignment_and_metrics_table_tz_duplicates_and_datetime64_units():
    # Cross-timezone exact UTC alignment + duplicate dates + datetime64[us] vs datetime64[ns]
    pf_dates = pd.to_datetime(["2024-01-02 05:00:00+00:00", "2024-01-03 05:00:00+00:00", "2024-01-03 05:00:00+00:00", "2024-01-04 05:00:00+00:00"])
    pf = pd.DataFrame({"date": pf_dates, "equity": [100.0, 999.0, 104.0, 110.0]})  # duplicate keeps 104.0
    bm_idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-02 00:00:00", tz="America/New_York"),
            pd.Timestamp("2024-01-03 00:00:00", tz="America/New_York"),
            pd.Timestamp("2024-01-04 00:00:00", tz="America/New_York"),
        ]
    ).as_unit("us")
    bm = pd.DataFrame({"SPY": [500.0, 510.0, 520.0], "QQQ": [400.0, 408.0, 420.0]}, index=bm_idx)

    aligned, benches = align_portfolio_and_benchmarks(pf, bm)
    assert benches == ["SPY", "QQQ"]
    assert len(aligned) == 3
    assert math.isclose(float(aligned["Portfolio"].iloc[1]), 104.0, rel_tol=1e-12)

    tbl = compute_metrics_table(pf, bm, risk_free_rate=0.02)
    assert not tbl.empty
    assert list(tbl.columns) == ["Metric", "Portfolio", "SPY", "QQQ"]

    # Randomized parity against reference
    rng = np.random.default_rng(7)
    for _ in range(10):
        arr = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=200)))
        s = pd.Series(arr, index=pd.bdate_range("2023-01-02", periods=200))
        got = compute_performance_metrics(s, risk_free_rate=0.03)
        ref = _reference_metrics(s, risk_free_rate=0.03)
        for k in ref:
            assert math.isclose(got[k], ref[k], rel_tol=1e-11, abs_tol=1e-11), k


def test_review_regressions_prefix_overflow_underflow_dst_and_object_dtypes():
    # 1. compute_rolling_metrics: <= 0.0 mid-series must NOT poison subsequent clean windows
    s_mid_zero = pd.Series([100.0, 0.0, 100.0, 110.0, 105.0, 120.0])
    roll_mid = compute_rolling_metrics(s_mid_zero, window=4)
    # Final clean window [100, 110, 105, 120] must match compute_extended_metrics exactly
    clean_ext = compute_extended_metrics(pd.Series([100.0, 110.0, 105.0, 120.0]))
    assert math.isclose(float(roll_mid["total_return"].iloc[-1]), 20.0, rel_tol=1e-12)
    assert math.isclose(float(roll_mid["annual_return"].iloc[-1]), clean_ext["annual_return"], rel_tol=1e-12)
    assert float(roll_mid["sharpe_ratio"].iloc[-1]) > 0.0
    assert float(roll_mid["sortino_ratio"].iloc[-1]) > 0.0

    # 2. Positive exponent overflow (>= 700.0) maps to +inf with 0.0 Sharpe/Sortino/Calmar (never -100%)
    s_boom = pd.Series([1.0, 10.0, 400.0])
    m_boom = compute_performance_metrics(s_boom)
    assert math.isinf(m_boom["annual_return"]) and m_boom["annual_return"] > 0.0
    assert m_boom["sharpe_ratio"] == 0.0
    ext_boom = compute_extended_metrics(s_boom)
    assert math.isinf(ext_boom["annual_return"]) and ext_boom["annual_return"] > 0.0
    assert ext_boom["sharpe_ratio"] == 0.0
    assert ext_boom["sortino_ratio"] == 0.0
    assert ext_boom["calmar_ratio"] == 0.0
    roll_boom = compute_rolling_metrics(s_boom, window=3)
    assert math.isinf(float(roll_boom["annual_return"].iloc[0])) and float(roll_boom["annual_return"].iloc[0]) > 0.0
    assert float(roll_boom["sharpe_ratio"].iloc[0]) == 0.0
    assert float(roll_boom["sortino_ratio"].iloc[0]) == 0.0
    batch_boom = compute_metrics_batch(pd.DataFrame({"B": s_boom}))
    assert math.isinf(float(batch_boom.loc["B", "annual_return"])) and float(batch_boom.loc["B", "annual_return"]) > 0.0
    assert float(batch_boom.loc["B", "sharpe_ratio"]) == 0.0

    # 3. Rolling windows with <= 0 start or wipeout match compute_extended_metrics across all 6 columns
    for series_case, win in (
        (pd.Series([0.0, 100.0, 110.0]), 3),
        (pd.Series([100.0, -20.0, 120.0]), 3),
        (pd.Series([100.0, 80.0, 40.0, 0.0]), 4),
    ):
        roll_c = compute_rolling_metrics(series_case, window=win)
        ext_c = compute_extended_metrics(series_case)
        assert math.isclose(float(roll_c["total_return"].iloc[0]), ext_c["total_return"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(roll_c["annual_return"].iloc[0]), ext_c["annual_return"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(roll_c["annual_volatility"].iloc[0]), ext_c["annual_volatility"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(roll_c["sharpe_ratio"].iloc[0]), ext_c["sharpe_ratio"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(roll_c["sortino_ratio"].iloc[0]), ext_c["sortino_ratio"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(roll_c["max_drawdown"].iloc[0]), ext_c["max_drawdown"], rel_tol=1e-12, abs_tol=1e-12)

    # 4. log(end) - log(start) underflow/overflow & direct division on flat/subnormal series
    s_under = pd.Series([1e200, 1e-200])
    assert compute_performance_metrics(s_under)["annual_return"] == -100.0
    b_under = compute_metrics_batch(pd.DataFrame({"U": s_under}))
    assert float(b_under.loc["U", "annual_return"]) == -100.0

    roll_flat = compute_rolling_metrics(pd.Series([49.0, 49.0, 49.0]), window=3)
    assert float(roll_flat["total_return"].iloc[0]) == 0.0
    assert float(roll_flat["annual_return"].iloc[0]) == 0.0

    roll_sub = compute_rolling_metrics(pd.Series([1e-310, 1e-310]), window=2)
    assert float(roll_sub["total_return"].iloc[0]) == 0.0
    assert float(roll_sub["annual_return"].iloc[0]) == 0.0

    # 5. compute_extended_metrics: vals[0] <= 0 -> sortino=0; all-negative -> underwater durations=0
    ext_z0 = compute_extended_metrics(pd.Series([0.0, 100.0, 50.0, 120.0]), risk_free_rate=0.05)
    assert ext_z0["sortino_ratio"] == 0.0
    ext_neg = compute_extended_metrics(pd.Series([-10.0, -20.0, -15.0]))
    assert ext_neg["max_drawdown"] == 0.0
    assert ext_neg["max_drawdown_duration"] == 0.0
    assert ext_neg["avg_drawdown_duration"] == 0.0
    assert ext_neg["underwater_pct"] == 0.0

    # 6. align_portfolio_and_benchmarks drops +/-inf across all columns & handles DST fall-back vs tz-naive
    pf_inf = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), "equity": [100.0, np.inf, 110.0]}
    )
    bm_inf = pd.DataFrame(
        {"SPY": [500.0, 510.0, 520.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )
    aligned_inf, _ = align_portfolio_and_benchmarks(pf_inf, bm_inf)
    assert len(aligned_inf) == 2
    assert np.all(np.isfinite(aligned_inf.to_numpy()))

    dst_times = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-11-03 00:30:00", tz="America/New_York"),
            pd.Timestamp("2024-11-03 01:30:00-04:00", tz="America/New_York"),
            pd.Timestamp("2024-11-03 01:30:00-05:00", tz="America/New_York"),
        ]
    )
    pf_dst = pd.DataFrame({"date": dst_times, "equity": [100.0, 102.0, 105.0]})
    bm_dst = pd.DataFrame(
        {"SPY": [500.0, 505.0]},
        index=pd.DatetimeIndex(["2024-11-03 00:30:00", "2024-11-03 01:30:00"]),
    )
    aligned_dst, _ = align_portfolio_and_benchmarks(pf_dst, bm_dst)
    assert len(aligned_dst) == 2
    assert aligned_dst.index.is_unique and aligned_dst.index.is_monotonic_increasing
    assert math.isclose(float(aligned_dst["Portfolio"].iloc[-1]), 105.0, rel_tol=1e-12)

    # 7. Duplicate column names in compute_metrics_batch + object-dtype bool rejection & pd.NA support
    dup_panel = pd.DataFrame([[100.0, 200.0], [110.0, 220.0]], columns=["A", "A"])
    dup_res = compute_metrics_batch(dup_panel)
    assert dup_res.shape == (2, 5)
    assert math.isclose(float(dup_res["total_return"].iloc[0]), 10.0, rel_tol=1e-12)
    assert math.isclose(float(dup_res["total_return"].iloc[1]), 10.0, rel_tol=1e-12)

    with pytest.raises(ValueError):
        compute_performance_metrics(pd.Series([100.0, True, 110.0], dtype=object))
    with pytest.raises(ValueError):
        compute_metrics_batch(pd.DataFrame({"A": [100.0, True, 110.0]}, dtype=object))

    s_obj_na = pd.Series([100.0, pd.NA, 110.0], dtype=object)
    assert math.isclose(compute_performance_metrics(s_obj_na)["total_return"], 10.0, rel_tol=1e-12)
    b_obj_na = compute_metrics_batch(pd.DataFrame({"A": [100.0, pd.NA, 110.0]}, dtype=object))
    assert math.isclose(float(b_obj_na["total_return"].iloc[0]), 10.0, rel_tol=1e-12)

