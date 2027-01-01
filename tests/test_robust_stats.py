"""Unit tests for adaptive rotation robust statistical utilities."""

import numpy as np
import pandas as pd

from src.strategies.adaptive_rotation.utils.robust_stats import (
    compute_mad,
    robust_zscore,
    winsorize_by_mad,
)


def test_compute_mad_scalar():
    series = pd.Series([1.0, 2.0, 3.0, 10.0])
    assert np.isclose(compute_mad(series), 1.0)


def test_compute_mad_rolling_matches_within_window_definition():
    """Rolling MAD must equal median(|x_i - median(W_t)|) for every window W_t."""
    series = pd.Series([10.0, 20.0, 30.0, 25.0, 35.0, 50.0])
    window = 3
    rolling_mad = compute_mad(series, window=window)

    # First (window - 1) entries are NaN; index 2 onward must all be populated.
    assert rolling_mad.iloc[: window - 1].isna().all()
    assert rolling_mad.iloc[window - 1 :].notna().all()

    expected = [
        np.median(np.abs(series.iloc[i - window + 1 : i + 1].to_numpy() - np.median(series.iloc[i - window + 1 : i + 1].to_numpy())))
        for i in range(window - 1, len(series))
    ]
    # At idx 2 ([10,20,30]) -> 10.0; idx 5 ([25,35,50]) -> 10.0 (old code returned 5.0).
    assert np.isclose(rolling_mad.iloc[2], 10.0)
    assert np.isclose(rolling_mad.iloc[5], 10.0)
    assert np.allclose(rolling_mad.iloc[window - 1 :].to_numpy(), expected)


def test_compute_mad_rolling_short_series_not_all_nan():
    """Series of length == window (e.g. docstring example) must produce a valid value at the end."""
    series = pd.Series([100.0, 101.0, 102.0], index=pd.date_range("2024-01-05", periods=3, freq="W-FRI"))
    rolling_mad = compute_mad(series, window=3)
    assert rolling_mad.iloc[:2].isna().all()
    assert np.isclose(rolling_mad.iloc[-1], 1.0)


def test_compute_mad_rolling_time_reversal_invariance():
    """MAD is order-independent within a window, so reversing the series reverses rolling MAD."""
    series = pd.Series([0.0, 10.0, 25.0, 15.0, 35.0, 60.0, 40.0])
    forward = compute_mad(series, window=4, center=False)
    reversed_vals = compute_mad(series.iloc[::-1].reset_index(drop=True), window=4, center=False)
    assert np.allclose(
        forward.dropna().to_numpy(),
        reversed_vals.dropna().iloc[::-1].to_numpy(),
    )


def test_compute_mad_rolling_centered():
    """Centered rolling MAD must compute within-window MAD for interior windows."""
    series = pd.Series([10.0, 20.0, 30.0, 25.0, 35.0])
    centered = compute_mad(series, window=3, center=True)
    # Center window at index 1 is [10, 20, 30] -> MAD = 10.0
    # Center window at index 2 is [20, 30, 25] -> median=25, dev=[5,5,0] -> MAD = 5.0
    # Center window at index 3 is [30, 25, 35] -> median=30, dev=[0,5,5] -> MAD = 5.0
    assert np.isclose(centered.iloc[1], 10.0)
    assert np.isclose(centered.iloc[2], 5.0)
    assert np.isclose(centered.iloc[3], 5.0)


def test_winsorize_by_mad_uses_consistent_rolling_mad():
    """Winsorizing an outlier must cap it at median + n_mad * within_window_MAD."""
    dates = pd.date_range("2024-01-05", periods=3, freq="W-FRI")
    series = pd.Series([0.0, 10.0, 100.0], index=dates)
    winsorized = winsorize_by_mad(series, window=3, n_mad=3.0)

    # Window [0, 10, 100]: median=10, MAD=10, z=9.0 -> capped at 10 + 3*10 = 40.0
    assert np.isclose(winsorized.iloc[0], 0.0)
    assert np.isclose(winsorized.iloc[1], 10.0)
    assert np.isclose(winsorized.iloc[2], 40.0)

    # Longer series where old code produced a non-NaN but 50%-too-small MAD
    series2 = pd.Series([10.0, 20.0, 30.0, 25.0, 35.0, 50.0], index=pd.date_range("2024-01-05", periods=6, freq="W-FRI"))
    zscores = robust_zscore(series2, window=3)
    assert np.isclose(zscores.iloc[-1], 1.5)  # (50 - 35) / 10
    # With n_mad=1.0, the final value 50.0 should be capped to 35 + 1.0 * 10 = 45.0
    winsorized2 = winsorize_by_mad(series2, window=3, n_mad=1.0)
    assert np.isclose(winsorized2.iloc[-1], 45.0)
