"""Offline regression tests for BaseSignalEngine empty-input and logging edge cases."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from src.strategies.base_signal import BaseSignalEngine


class _DummySignalEngine(BaseSignalEngine):
    def __init__(self, freq="D", **kwargs):
        super().__init__(**kwargs)
        self._freq = freq

    def get_signal_frequency(self) -> str:
        return self._freq

    def generate_signal_one_ticker(self, df: pd.DataFrame) -> pd.Series:
        s = pd.Series(1.0, index=pd.DatetimeIndex(df["date"]))
        s.index.name = "date"
        return s


def _write_sample_csv(folder: Path, ticker: str = "AAPL") -> Path:
    path = folder / f"{ticker}_daily.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "close": [100.0, 101.0, 102.0],
        }
    ).to_csv(path, index=False)
    return path


def test_load_price_data_empty_chunks_returns_empty_dataframe(tmp_path):
    csv_path = _write_sample_csv(tmp_path, "AAPL")
    logger = MagicMock()
    engine = BaseSignalEngine(
        logger=logger,
        data_start_date="2025-01-01",
        data_end_date="2025-12-31",
    )

    multi = engine.load_price_data_multi_file(str(tmp_path), ["AAPL"])
    assert "AAPL" in multi
    assert multi["AAPL"].empty
    assert "date" in multi["AAPL"].columns
    assert "tic" in multi["AAPL"].columns

    single = engine.load_price_data_single_file(str(csv_path))
    assert single.empty
    assert "date" in single.columns


def test_expand_signal_to_daily_handles_empty_signal_and_disjoint_calendar():
    cal = pd.bdate_range("2024-01-02", "2024-01-10")
    univ = MagicMock(trading_calendar=cal)
    empty_signal = pd.DataFrame(columns=["AAPL"])

    for freq in ("D", "W", "M"):
        engine = _DummySignalEngine(freq=freq, logger=MagicMock(), universe_mgr=univ)
        expanded = engine._expand_signal_to_daily(empty_signal)
        assert list(expanded.columns) == ["AAPL"]
        assert expanded.index.equals(cal)
        assert (expanded["AAPL"] == 0).all()

    # Non-empty monthly signal whose range does not intersect calendar
    disjoint_cal = pd.bdate_range("2023-01-02", "2023-01-10")
    univ_disjoint = MagicMock(trading_calendar=disjoint_cal)
    non_overlapping_signal = pd.DataFrame(
        {"AAPL": [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2024-06-30")])
    )
    for freq in ("W", "M"):
        engine = _DummySignalEngine(
            freq=freq, logger=MagicMock(), universe_mgr=univ_disjoint
        )
        expanded = engine._expand_signal_to_daily(non_overlapping_signal)
        assert list(expanded.columns) == ["AAPL"]
        assert expanded.index.equals(disjoint_cal)
        assert (expanded["AAPL"] == 0).all()


def test_compute_signals_creates_missing_log_parent_directory(tmp_path, monkeypatch):
    _write_sample_csv(tmp_path, "AAPL")
    workdir = tmp_path / "fresh_cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    cal = pd.bdate_range("2024-01-02", "2024-01-10")
    univ = MagicMock(trading_calendar=cal)
    univ.get_universe.return_value = {"AAPL"}

    engine = _DummySignalEngine(freq="D", logger=MagicMock(), universe_mgr=univ)
    result = engine.compute_signals(str(tmp_path), ["AAPL"])

    assert not result.empty
    assert "AAPL" in result.columns
    assert (workdir / "log" / "signal_df.csv").exists()


def test_compute_signals_handles_empty_signals_and_empty_calendar(tmp_path):
    _write_sample_csv(tmp_path, "AAPL")
    log_file = tmp_path / "custom_logs" / "signal_df.csv"

    # All signals filtered out by signal_start_date
    cal = pd.bdate_range("2024-01-02", "2024-01-10")
    univ = MagicMock(trading_calendar=cal)
    univ.get_universe.return_value = {"AAPL"}
    engine_empty_sig = _DummySignalEngine(
        freq="M",
        logger=MagicMock(),
        universe_mgr=univ,
        signal_start_date="2025-01-01",
        signal_log_path=str(log_file),
    )
    res_empty_sig = engine_empty_sig.compute_signals(str(tmp_path), ["AAPL"])
    assert list(res_empty_sig.columns) == ["AAPL"]
    assert (res_empty_sig["AAPL"] == 0).all()
    assert log_file.exists()

    # Empty ticker list (no signals generated at all) + empty calendar
    empty_cal = pd.DatetimeIndex([])
    univ_empty = MagicMock(trading_calendar=empty_cal)
    univ_empty.get_universe.return_value = set()
    engine_empty_cal = _DummySignalEngine(
        freq="D",
        logger=MagicMock(),
        universe_mgr=univ_empty,
        signal_log_path=str(tmp_path / "nested" / "signal_df.csv"),
    )
    res_empty = engine_empty_cal.compute_signals(str(tmp_path), [])
    assert res_empty.empty
    assert (tmp_path / "nested" / "signal_df.csv").exists()
