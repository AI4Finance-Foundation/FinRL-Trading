"""Unit tests for adaptive rotation strong-signal exception detection."""

import numpy as np
import pandas as pd

from src.strategies.adaptive_rotation.exception_framework import (
    ExceptionDetector,
    check_strong_signal_rule,
)


def test_strong_signal_rejects_nan_asset_price_instead_of_false_positive():
    """NaN prices produce NaN returns, which must be rejected rather than passing <= checks."""
    dates = pd.date_range("2024-01-05", periods=12, freq="W-FRI")
    benchmark_prices = pd.Series(np.linspace(100.0, 105.0, len(dates)), index=dates)

    # Latest price is NaN
    asset_nan_latest = pd.Series([100.0] * 11 + [np.nan], index=dates)
    qualified, asset_ret, bench_ret, reason = check_strong_signal_rule(
        "AAPL", latest_zscore=4.0, asset_prices=asset_nan_latest, benchmark_prices=benchmark_prices
    )
    assert qualified is False
    assert asset_ret is None
    assert reason is not None

    # Past price at lookback start is NaN
    asset_nan_start = pd.Series([np.nan] + [100.0] * 10 + [120.0], index=dates)
    qualified2, asset_ret2, _, _ = check_strong_signal_rule(
        "AAPL", latest_zscore=4.0, asset_prices=asset_nan_start, benchmark_prices=benchmark_prices
    )
    assert qualified2 is False
    assert asset_ret2 is None


def test_strong_signal_rejects_nan_zscore():
    dates = pd.date_range("2024-01-05", periods=12, freq="W-FRI")
    asset_prices = pd.Series(np.linspace(100.0, 130.0, len(dates)), index=dates)
    benchmark_prices = pd.Series(np.linspace(100.0, 105.0, len(dates)), index=dates)

    qualified, _, _, _ = check_strong_signal_rule(
        "AAPL", latest_zscore=float("nan"), asset_prices=asset_prices, benchmark_prices=benchmark_prices
    )
    assert qualified is False


def test_strong_signal_aligns_asset_and_benchmark_by_date():
    """Return lookback must compare identical calendar dates, not raw positional offsets."""
    bench_dates = pd.date_range("2024-01-05", periods=15, freq="W-FRI")
    # Benchmark rises from 100 at bench_dates[3] to 110 at bench_dates[14] (+10%).
    bench_values = [100.0] * 3 + list(np.linspace(100.0, 110.0, 12))
    benchmark_prices = pd.Series(bench_values, index=bench_dates)

    # Asset is missing bench_dates[1] (14 rows total) and is flat at 118.0 across
    # bench_dates[2..14], having only risen from 100 -> 118 before bench_dates[2].
    # - Positional iloc[-12] compares asset[bench_dates[0]] -> asset[bench_dates[14]] (+18%)
    #   against benchmark[bench_dates[3]] -> benchmark[bench_dates[14]] (+10%), falsely passing 18% > 15%.
    # - Date-aligned comparison measures both over bench_dates[3..14] (0% vs +10%) and rejects.
    asset_dates = bench_dates.delete([1])
    asset_vals = [100.0] + [118.0] * 13
    asset_prices = pd.Series(asset_vals, index=asset_dates)

    qualified, asset_ret, bench_ret, _ = check_strong_signal_rule(
        "AAPL",
        latest_zscore=4.0,
        asset_prices=asset_prices,
        benchmark_prices=benchmark_prices,
        return_multiplier=1.5,
        return_lookback_weeks=12,
        require_positive_return=True,
    )
    assert qualified is False
    assert np.isclose(asset_ret, 0.0)
    assert np.isclose(bench_ret, (110.0 - bench_values[3]) / bench_values[3])


def test_strong_signal_rejects_insufficient_overlapping_dates():
    """Disjoint date ranges must not compare asset returns from one period against benchmark from another."""
    asset_prices = pd.Series(np.linspace(100.0, 150.0, 12), index=pd.date_range("2023-01-06", periods=12, freq="W-FRI"))
    benchmark_prices = pd.Series(np.linspace(100.0, 102.0, 12), index=pd.date_range("2024-01-05", periods=12, freq="W-FRI"))

    qualified, _, _, _ = check_strong_signal_rule(
        "AAPL", latest_zscore=4.0, asset_prices=asset_prices, benchmark_prices=benchmark_prices
    )
    assert qualified is False


def test_strong_signal_valid_case_still_qualifies_via_detector():
    """Ensure normal strongly-performing aligned series still qualify cleanly."""
    dates = pd.date_range("2024-01-05", periods=12, freq="W-FRI")
    benchmark_prices = pd.Series(np.linspace(100.0, 110.0, 12), index=dates)
    asset_prices = pd.Series(np.linspace(100.0, 130.0, 12), index=dates)

    detector = ExceptionDetector(
        z_threshold=2.5,
        lookback_weeks=4,
        min_trigger_count=2,
        strong_signal_enabled=True,
        strong_signal_z_threshold=3.5,
        strong_signal_return_multiplier=1.5,
        strong_signal_return_lookback=12,
        strong_signal_require_positive=True,
    )
    zscores = pd.Series([1.0, 1.2, 1.1, 4.0], index=dates[-4:])
    result = detector.detect_exceptions(
        asset_zscores={"AAPL": zscores},
        as_of_date=dates[-1],
        asset_prices={"AAPL": asset_prices},
        benchmark_prices=benchmark_prices,
    )
    assert result.has_exceptions()
    assert result.get_qualified_symbols() == ["AAPL"]
    cand = result.get_candidate("AAPL")
    assert cand.strong_signal_qualified is True
    assert np.isclose(cand.strong_signal_return, 0.30)
    assert np.isclose(cand.strong_signal_benchmark_return, 0.10)
