"""Unit tests for WalkForwardAnalyzer rolling window and summary edge cases."""

import numpy as np
import pandas as pd

from src.strategies.adaptive_rotation.config_loader import load_config
from src.strategies.adaptive_rotation.data_preprocessor import DataPreprocessor
from src.strategies.adaptive_rotation.walk_forward import (
    WalkForwardAnalyzer,
    WalkForwardResult,
)


def _make_analyzer_with_weekly_data(start: str = "2022-01-07", end: str = "2023-06-30") -> WalkForwardAnalyzer:
    config = load_config("src/strategies/AdaptiveRotationConf_v1.2.2.yaml")
    preprocessor = DataPreprocessor(config)
    dates = pd.date_range(start, end, freq="W-FRI")
    preprocessor.weekly_data = {
        "AAPL": pd.DataFrame(
            {
                "open": np.linspace(100.0, 200.0, len(dates)),
                "high": np.linspace(101.0, 201.0, len(dates)),
                "low": np.linspace(99.0, 199.0, len(dates)),
                "close": np.linspace(100.0, 200.0, len(dates)),
                "volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )
    }
    preprocessor.common_dates = dates
    return WalkForwardAnalyzer(config, preprocessor=preprocessor)


def test_run_backtest_rolling_window_passes_fixed_lookback_data():
    """run_backtest(window_type='rolling') must slice rolling_window_size periods, not full history."""
    analyzer = _make_analyzer_with_weekly_data()
    observed = []

    def strategy_fn(period, data):
        df = data["AAPL"]
        observed.append((period.decision_date, df.index[0], df.index[-1], len(df)))
        return len(df)

    wf_result, outputs = analyzer.run_backtest(
        start_date="2023-01-01",
        end_date="2023-03-31",
        strategy_func=strategy_fn,
        min_train_periods=10,
        window_type="rolling",
        rolling_window_size=12,
        verbose=False,
    )

    assert wf_result.valid_periods == len(observed)
    assert wf_result.valid_periods > 0
    assert outputs == [12] * wf_result.valid_periods
    for period, (dec_date, first_dt, last_dt, length) in zip(wf_result.periods, observed):
        assert length == 12
        assert period.metadata["window_type"] == "rolling"
        assert period.metadata["rolling_window_size"] == 12
        assert first_dt == period.train_start
        assert last_dt == dec_date


def test_load_period_data_honors_rolling_metadata_and_explicit_override():
    """load_period_data uses rolling_window_size from period metadata unless explicitly overridden."""
    analyzer = _make_analyzer_with_weekly_data()
    wf_result = analyzer.generate_periods(
        start_date="2023-01-01",
        end_date="2023-02-28",
        min_train_periods=10,
        window_type="rolling",
        rolling_window_size=12,
    )
    period = wf_result.periods[0]
    assert period.is_valid

    rolling_data = analyzer.load_period_data(period)
    assert len(rolling_data["AAPL"]) == 12

    override_data = analyzer.load_period_data(period, lookback_periods=6)
    assert len(override_data["AAPL"]) == 6


def test_run_backtest_expanding_window_keeps_full_history():
    """window_type='expanding' must continue passing all available history up to decision_date."""
    analyzer = _make_analyzer_with_weekly_data()
    lengths = []

    wf_result, _ = analyzer.run_backtest(
        start_date="2023-01-01",
        end_date="2023-02-28",
        strategy_func=lambda period, data: lengths.append(len(data["AAPL"])),
        min_train_periods=10,
        window_type="expanding",
        verbose=False,
    )

    assert len(lengths) == wf_result.valid_periods
    # Expanding window strictly grows by 1 week per weekly period and exceeds any small rolling size.
    assert lengths == sorted(lengths)
    assert lengths[0] > 40


def test_generate_periods_rejects_non_positive_rolling_window_size():
    analyzer = _make_analyzer_with_weekly_data()
    for invalid_size in (0, -5):
        try:
            analyzer.generate_periods(
                start_date="2023-01-01",
                end_date="2023-02-28",
                window_type="rolling",
                rolling_window_size=invalid_size,
            )
            assert False, f"Expected ValueError for rolling_window_size={invalid_size}"
        except ValueError:
            pass


def test_walk_forward_result_summary_handles_zero_periods():
    empty_result = WalkForwardResult(
        periods=[],
        start_date=pd.Timestamp("2023-01-01"),
        end_date=pd.Timestamp("2023-01-31"),
        total_periods=0,
        valid_periods=0,
        invalid_periods=0,
        config_hash="0" * 64,
    )
    summary = empty_result.summary()
    assert "Total Periods: 0" in summary
    assert "Valid Periods: 0 (0.0%)" in summary
