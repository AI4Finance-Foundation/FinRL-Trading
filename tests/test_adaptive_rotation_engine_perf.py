from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.adaptive_rotation_engine import (
    AdaptiveRotationEngine,
)
from src.strategies.adaptive_rotation.config_loader import load_config
from src.strategies.adaptive_rotation.risk_manager import PositionState


def _make_multi_group_config() -> object:
    """Load v1.2.2 config and expand to 4 groups x 6 symbols for realistic testing."""
    cfg_path = Path(__file__).parents[1] / "src" / "strategies" / "AdaptiveRotationConf_v1.2.2.yaml"
    cfg = load_config(str(cfg_path))
    cfg.ranking.top_n_per_group = 2
    cfg.portfolio.max_active_groups = 2
    return cfg


def _build_synthetic_universe(
    n_symbols: int = 24,
    n_bars: int = 120,
    seed: int = 42,
) -> tuple[pd.DatetimeIndex, dict[str, pd.Series]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-03", periods=n_bars, freq="W-FRI")
    prices: dict[str, pd.Series] = {}

    # Regime & benchmark symbols (steady uptrend with mild noise)
    for sym, drift in [("^GSPC", 0.8), ("QQQ", 1.0)]:
        steps = drift + rng.normal(0.0, 1.5, size=n_bars)
        prices[sym] = pd.Series(300.0 + np.cumsum(steps), index=dates, dtype=np.float64)
    # Give QQQ and symbols clear relative drift differentiation so active groups trigger cleanly
    vix = 16.0 + np.cumsum(rng.normal(0.0, 0.4, size=n_bars))
    prices["^VIX"] = pd.Series(np.clip(vix, 10.0, 35.0), index=dates, dtype=np.float64)

    for i in range(n_symbols):
        drift = -0.3 + 0.18 * (i % 8)
        steps = drift + rng.normal(0.0, 0.8 + 0.05 * (i % 5), size=n_bars)
        series = pd.Series(100.0 + i + np.cumsum(steps), index=dates, dtype=np.float64)
        prices[f"SYM{i:03d}"] = series.clip(lower=10.0)

    return dates, prices


def _build_config_for_symbols(syms: list[str], n_groups: int = 4):
    cfg = _make_multi_group_config()
    groups = {}
    chunk = max(1, len(syms) // n_groups)
    for g in range(n_groups):
        sub = syms[g * chunk : (g + 1) * chunk if g < n_groups - 1 else len(syms)]
        if sub:
            groups[f"group_{g}"] = SimpleNamespace(max_assets=2, symbols=sub)
    cfg.asset_groups = groups
    cfg.portfolio.max_active_groups = min(2, len(groups))
    cfg.ranking.top_n_per_group = min(2, min(len(g.symbols) for g in groups.values()))
    return cfg


def test_exact_equivalence_and_zero_lookahead_future_perturbation():
    dates, prices_full = _build_synthetic_universe(n_symbols=16, n_bars=120, seed=11)
    asset_syms = [f"SYM{i:03d}" for i in range(16)]
    cfg = _build_config_for_symbols(asset_syms, n_groups=4)

    engine = AdaptiveRotationEngine(cfg)

    # Check equivalence + strict zero lookahead across multiple rebalance dates
    for idx in (60, 80, 100):
        as_of = dates[idx]
        w1, audit1 = engine.run(prices_full, as_of)

        # Violently perturb ALL prices strictly AFTER as_of_date (zero lookahead check)
        perturbed = {}
        for sym, ser in prices_full.items():
            s_copy = ser.copy()
            s_copy.iloc[idx + 1 :] = 999999.0
            perturbed[sym] = s_copy

        w2, audit2 = engine.run(perturbed, as_of)

        assert w1.weights == w2.weights
        assert w1.cash_weight == w2.cash_weight
        assert w1.regime_state == w2.regime_state
        assert w1.active_groups == w2.active_groups
        assert w1.exception_symbols == w2.exception_symbols
        assert audit1.regime == audit2.regime
        assert audit1.group_strength == audit2.group_strength
        assert audit1.asset_ranking == audit2.asset_ranking
        assert audit1.exceptions == audit2.exceptions
        assert audit1.risk == audit2.risk
        assert audit1.data_summary == audit2.data_summary

        # Truncating all future bars after as_of_date must also match bit-for-bit
        truncated = {sym: ser.iloc[: idx + 1] for sym, ser in prices_full.items()}
        w3, audit3 = engine.run(truncated, as_of)
        assert w1.weights == w3.weights
        assert audit1.asset_ranking == audit3.asset_ranking


def test_dataframe_and_dict_inputs_and_duplicate_timestamps():
    dates, prices = _build_synthetic_universe(n_symbols=8, n_bars=80, seed=5)
    asset_syms = [f"SYM{i:03d}" for i in range(8)]
    cfg = _build_config_for_symbols(asset_syms, n_groups=2)
    engine = AdaptiveRotationEngine(cfg)

    as_of = dates[65]
    w_dict, a_dict = engine.run(prices, as_of)

    # Build long-format DataFrame (clean sorted panel)
    rows = []
    for sym, ser in prices.items():
        rows.append(pd.DataFrame({"date": ser.index, "symbol": sym, "close": ser.to_numpy()}))
    panel_df = pd.concat(rows, ignore_index=True)

    w_df, a_df = engine.run(panel_df, as_of)
    assert w_dict.weights == w_df.weights
    assert w_dict.cash_weight == w_df.cash_weight
    assert a_dict.asset_ranking == a_df.asset_ranking

    # Shuffled DataFrame with duplicate (symbol, date) rows where keep="last" must win
    dup_rows = []
    auth_rows = []
    for sym, ser in prices.items():
        sub = ser.iloc[:66].copy()
        dup_ts = sub.index[-1]
        orig_val = float(sub.iloc[-1])
        dup_df = pd.DataFrame(
            {
                "date": list(sub.index) + [dup_ts],
                "symbol": sym,
                "close": list(sub.to_numpy()) + [999999.0],
            }
        )
        dup_rows.append(dup_df)
        # Authoritative final row appended AFTER shuffling so keep="last" is deterministic
        auth_rows.append(pd.DataFrame({"date": [dup_ts], "symbol": [sym], "close": [orig_val]}))

    shuffled_dup_df = pd.concat(
        dup_rows, ignore_index=True
    ).sample(frac=1.0, random_state=7).reset_index(drop=True)
    shuffled_dup_df = pd.concat(
        [shuffled_dup_df, pd.concat(auth_rows, ignore_index=True)],
        ignore_index=True,
    )
    w_dup, a_dup = engine.run(shuffled_dup_df, as_of)
    assert w_dict.weights == w_dup.weights
    assert a_dict.asset_ranking == a_dup.asset_ranking

    # Direct duplicate/unsorted Series dict input must not raise reindex error
    dup_dict = {}
    for sym, ser in prices.items():
        idx_dup = ser.index.insert(10, ser.index[10]).insert(5, ser.index[20])
        vals_dup = np.concatenate([ser.to_numpy(), [1e6, 1e6]])
        s_dup = pd.Series(vals_dup, index=idx_dup).sample(frac=1.0, random_state=3)
        dup_dict[sym] = s_dup
    w_sdup, a_sdup = engine.run(dup_dict, as_of)
    assert w_dict.weights == w_sdup.weights


def test_nullable_extension_dtypes_zero_price_empty_and_stop_positions():
    dates, prices = _build_synthetic_universe(n_symbols=6, n_bars=80, seed=19)
    asset_syms = [f"SYM{i:03d}" for i in range(6)]
    cfg = _build_config_for_symbols(asset_syms, n_groups=2)
    engine = AdaptiveRotationEngine(cfg)

    as_of = dates[65]

    # Nullable pandas Float64 containing pd.NA (including at latest bar for one held position)
    nullable_prices: dict[str, pd.Series] = {}
    for sym, ser in prices.items():
        s = ser.astype("Float64")
        s.iloc[64] = pd.NA
        if sym == "SYM000":
            s.iloc[65] = pd.NA  # latest bar is pd.NA -> must not crash float(pd.NA)
        nullable_prices[sym] = s

    pos = {"SYM000": PositionState("SYM000", dates[50], 100.0, 100.0, dates[50])}
    w_null, audit_null = engine.run(nullable_prices, as_of, current_positions=pos)
    assert w_null.validate()
    assert audit_null.risk["stops_triggered"] == 0

    # Zero price on a symbol in an active group must not poison returns with ±inf
    zero_prices = {sym: ser.copy() for sym, ser in prices.items()}
    zero_prices["SYM001"].iloc[60] = 0.0
    w_zero, audit_zero = engine.run(zero_prices, as_of)
    assert w_zero.validate()
    for grp_audit in audit_zero.asset_ranking.values():
        for sym_scores in grp_audit["scores"].values():
            assert np.isfinite(sym_scores["zscore"])
            assert np.isfinite(sym_scores["residual_momentum"])

    # Empty price_data and pre-history as_of_date must not crash with min() empty iterable
    # in _slice_prices_as_of, and engine.run cleanly surfaces market_regime's ValueError
    _, cnt_empty, rng_empty = engine._slice_prices_as_of({}, as_of, set())
    assert cnt_empty == 0
    assert rng_empty == (None, None)

    _, cnt_pre, rng_pre = engine._slice_prices_as_of(prices, pd.Timestamp("1990-01-01"), {"^GSPC", "^VIX"})
    assert cnt_pre == 0
    assert rng_pre == (None, None)

    with pytest.raises(ValueError, match="No data available"):
        engine.run({}, as_of)
    with pytest.raises(ValueError, match="No data available"):
        engine.run(prices, pd.Timestamp("1990-01-01"))


def test_run_backtest_and_export_weights_to_dataframe():
    dates, prices = _build_synthetic_universe(n_symbols=8, n_bars=90, seed=23)
    asset_syms = [f"SYM{i:03d}" for i in range(8)]
    # Give group_0 a clear recent uptrend so active asset selection exercises equity columns
    for i, sym in enumerate(asset_syms[:4]):
        prices[sym] = pd.Series(
            100.0 + np.linspace(0.0, 20.0 + i * 5.0, len(dates)) + np.sin(np.arange(len(dates)) + i) * 2.0,
            index=dates,
            dtype=np.float64,
        )
    cfg = _build_config_for_symbols(asset_syms, n_groups=2)
    engine = AdaptiveRotationEngine(cfg)

    rebal_dates = dates[60:72:2]
    results = engine.run_backtest(prices, rebal_dates)
    assert len(results) == len(rebal_dates)

    df_out = AdaptiveRotationEngine.export_weights_to_dataframe(results)
    assert list(df_out.columns[:3]) == ["date", "SYM000", "SYM001"]
    assert list(df_out.columns[-2:]) == ["cash", "regime"]
    assert len(df_out) == len(rebal_dates)
    assert (df_out[list(set(df_out.columns) - {"date", "cash", "regime"})].sum(axis=1) > 0).any()

    empty_df = AdaptiveRotationEngine.export_weights_to_dataframe([])
    assert list(empty_df.columns) == ["date", "cash", "regime"]
    assert len(empty_df) == 0


def test_review_regressions_all_five_adaptive_rotation_engine_fixes():
    dates, prices = _build_synthetic_universe(n_symbols=6, n_bars=80, seed=31)
    asset_syms = [f"SYM{i:03d}" for i in range(6)]
    cfg = _build_config_for_symbols(asset_syms, n_groups=2)
    engine = AdaptiveRotationEngine(cfg)

    # 1. Tz-aware DataFrame + tz-aware as_of_date (no TypeError), cross-tz look-ahead prevention,
    # DST fall-back preservation, and tz-aware as_of_date with missing ^GSPC
    utc_idx = dates.tz_localize("UTC")
    utc_prices = {sym: pd.Series(ser.to_numpy(), index=utc_idx) for sym, ser in prices.items()}
    utc_df = pd.concat(
        [pd.DataFrame({"date": ser.index, "symbol": sym, "close": ser.to_numpy()}) for sym, ser in utc_prices.items()],
        ignore_index=True,
    )
    w_naive, a_naive = engine.run(prices, dates[65])
    w_tz, a_tz = engine.run(utc_df, utc_idx[65])
    assert w_naive.weights == w_tz.weights
    assert a_naive.regime == a_tz.regime

    # Missing QQQ with tz-aware as_of_date must not raise TypeError on _EMPTY_SERIES comparison
    no_qqq = {sym: ser for sym, ser in utc_prices.items() if sym != "QQQ"}
    _, a_no_qqq = engine.run(no_qqq, utc_idx[65])
    assert a_no_qqq.date.tzinfo is None

    # Missing ^GSPC with tz-aware as_of_date raises ValueError("No data available"), never TypeError
    no_spx = {sym: ser for sym, ser in utc_prices.items() if sym != "^GSPC"}
    with pytest.raises(ValueError, match="No data available"):
        engine.run(no_spx, utc_idx[65])

    # Cross-timezone look-ahead: bar at 2024-02-01 16:00-05:00 (21:00 UTC) must NOT leak
    # into as_of_date = 2024-02-01 18:00+00:00 (3 hours earlier), whereas 12:00-05:00 (17:00 UTC) is included
    tz_ser = pd.Series(
        [100.0, 999.0],
        index=pd.date_range("2024-02-01 12:00:00", periods=2, freq="4h", tz="America/New_York"),
    )
    sliced_tz, cnt_tz, _ = engine._slice_prices_as_of(
        {"AAPL": tz_ser},
        pd.Timestamp("2024-02-01 18:00:00+00:00"),
        {"AAPL"},
    )
    assert cnt_tz == 1
    assert list(sliced_tz["AAPL"].values) == [100.0]

    # Bar at 2024-02-01 21:00-05:00 (2024-02-02 02:00 UTC) must NOT leak into 2024-02-01 22:00+00:00
    tz_ser2 = pd.Series(
        [100.0, 999.0],
        index=pd.DatetimeIndex(
            [pd.Timestamp("2024-02-01 17:00:00", tz="America/New_York"), pd.Timestamp("2024-02-01 21:00:00", tz="America/New_York")]
        ),
    )
    sliced_tz2, cnt_tz2, _ = engine._slice_prices_as_of(
        {"AAPL": tz_ser2},
        pd.Timestamp("2024-02-01 22:00:00+00:00"),
        {"AAPL"},
    )
    assert cnt_tz2 == 1
    assert list(sliced_tz2["AAPL"].values) == [100.0]

    # DST fall-back hour preservation: both 01:30-04:00 and 01:30-05:00 remain distinct
    dst_idx = pd.date_range("2024-11-03 00:30:00", periods=3, freq="1h", tz="America/New_York")
    dst_df = pd.DataFrame({"date": dst_idx, "symbol": ["AAPL", "AAPL", "AAPL"], "close": [99.0, 100.0, 101.0]})
    dst_dict = engine._dataframe_to_dict(dst_df)
    assert len(dst_dict["AAPL"]) == 3
    assert list(dst_dict["AAPL"].values) == [99.0, 100.0, 101.0]

    # Mixed-offset string timestamps (DST fall-back) also convert cleanly via UTC
    mixed_ser = pd.Series(
        [100.0, 101.0],
        index=pd.Index(["2024-11-03 01:30:00-04:00", "2024-11-03 01:30:00-05:00"]),
    )
    sliced_dst, cnt_dst, _ = engine._slice_prices_as_of(
        {"AAPL": mixed_ser}, pd.Timestamp("2024-11-03 23:59:59+00:00"), {"AAPL"}
    )
    assert cnt_dst == 1
    assert list(sliced_dst["AAPL"].values) == [100.0, 101.0]

    # 2. run_backtest preserves continuing position entry/peak so stop-loss triggers & updates _current_positions,
    # and handles non-DatetimeIndex (string / datetime.date) Series
    bt_cfg = _build_config_for_symbols(["SYM000", "SYM001", "SYM002", "SYM003"], n_groups=2)
    bt_cfg.portfolio.max_active_groups = 2
    bt_cfg.ranking.top_n_per_group = 2
    bt_cfg.portfolio.weighting.scheme = "equal"
    bt_cfg.portfolio.allow_exception = False
    bt_cfg.stop_loss.absolute.enabled = True
    bt_cfg.stop_loss.absolute.threshold = -0.10
    bt_engine = AdaptiveRotationEngine(bt_cfg)
    bt_dates, bt_prices = _build_synthetic_universe(n_symbols=4, n_bars=70, seed=41)
    # Calm uptrend for ^GSPC / QQQ / ^VIX below peer assets so group_0 stays active
    bt_prices["^GSPC"] = pd.Series(np.linspace(300.0, 310.0, 70), index=bt_dates, dtype=np.float64)
    bt_prices["QQQ"] = pd.Series(np.linspace(250.0, 258.0, 70), index=bt_dates, dtype=np.float64)
    bt_prices["^VIX"] = pd.Series(np.full(70, 15.0), index=bt_dates, dtype=np.float64)
    bt_prices["SYM001"] = pd.Series(np.linspace(100.0, 180.0, 70), index=bt_dates, dtype=np.float64)
    bt_prices["SYM002"] = pd.Series(np.linspace(100.0, 120.0, 70), index=bt_dates, dtype=np.float64)
    bt_prices["SYM003"] = pd.Series(np.linspace(100.0, 115.0, 70), index=bt_dates, dtype=np.float64)
    # SYM000 rises steadily through bar 60 (so group_0 is active), then drops 5% per bar on bars 61..63
    bt_prices["SYM000"] = pd.Series(
        np.concatenate([
            np.linspace(80.0, 100.0, 61),
            np.array([95.0, 90.0, 84.0, 80.0, 76.0, 72.0, 68.0, 64.0, 60.0]),
        ]),
        index=bt_dates,
        dtype=np.float64,
    )
    # String-indexed Series must not crash run_backtest searchsorted
    str_prices = {
        sym: pd.Series(ser.to_numpy(), index=[d.strftime("%Y-%m-%d") for d in ser.index])
        for sym, ser in bt_prices.items()
    }
    rebal_dates = bt_dates[60:64]
    bt_res = bt_engine.run_backtest(str_prices, rebal_dates)
    # Period 0 enters at 100.0, Period 1 (-5% to 95.0) no stop, Period 2 (-10% to 90.0) triggers absolute stop
    assert bt_res[0]["weights"].get_weight("SYM000") > 0.0
    assert bt_res[1]["audit"].risk["stops_triggered"] == 0
    assert bt_res[2]["audit"].risk["stops_triggered"] == 1
    assert bt_res[2]["audit"].risk["stopped_symbols"] == ["SYM000"]
    # Continuing positions preserve original entry_date/entry_price and _current_positions matches final portfolio
    cur_pos = bt_engine.get_current_positions()
    assert set(cur_pos.keys()) == {"SYM002", "SYM003"}
    assert cur_pos["SYM002"].entry_date == rebal_dates[0]
    assert cur_pos["SYM003"].entry_date == rebal_dates[0]
    # After period 1 (before stop), SYM000 keeps its original entry_date and entry_price=100.0 in _current_positions
    bt_engine.run_backtest(str_prices, rebal_dates[:2])
    cur_pos_p1 = bt_engine.get_current_positions()
    assert cur_pos_p1["SYM000"].entry_date == rebal_dates[0]
    assert cur_pos_p1["SYM000"].entry_price == pytest.approx(100.0)
    assert cur_pos_p1["SYM000"].in_cooldown is False

    # 3. _compute_lookback_requirements preserves ^GSPC/^VIX lookback when excess_return_benchmark matches them,
    # and adds +1 to strong_signal return_lookback_weeks
    cfg_lb = _make_multi_group_config()
    cfg_lb.benchmark.excess_return_benchmark = "^GSPC"
    cfg_lb.exception.strong_signal.enabled = True
    cfg_lb.exception.strong_signal.return_lookback_weeks = 100
    eng_lb = AdaptiveRotationEngine(cfg_lb)
    base_lb, sym_lbs = eng_lb._compute_lookback_requirements()
    assert base_lb >= 101
    assert sym_lbs["^GSPC"] >= sym_lbs["QQQ"]
    assert sym_lbs["^GSPC"] >= int(cfg_lb.market_regime.slow_regime.trend_ma_weeks)
    cfg_lb.benchmark.excess_return_benchmark = "^VIX"
    eng_lb_vix = AdaptiveRotationEngine(cfg_lb)
    _, sym_lbs_vix = eng_lb_vix._compute_lookback_requirements()
    assert sym_lbs_vix["^VIX"] >= int(cfg_lb.market_regime.slow_regime.volatility.vix_lookback_years) * 52

    # 4. _dataframe_to_dict fast path must NOT absorb symbol=None rows into a valid symbol,
    # and multi-symbol shared-calendar panels must produce exact aligned series
    null_sym_df = pd.DataFrame(
        {"date": ["2024-01-05", "2024-01-12"], "symbol": ["AAPL", None], "close": [100.0, 999.0]}
    )
    parsed_null = engine._dataframe_to_dict(null_sym_df)
    assert list(parsed_null.keys()) == ["AAPL"]
    assert list(parsed_null["AAPL"].values) == [100.0]

    # Multi-symbol shared-calendar panel fast path
    panel_rows = []
    for sym in ("AAPL", "MSFT", "NVDA"):
        panel_rows.append(
            pd.DataFrame({"date": pd.date_range("2024-01-05", periods=5, freq="W-FRI"), "symbol": sym, "close": np.arange(5, dtype=float)})
        )
    panel_dict = engine._dataframe_to_dict(pd.concat(panel_rows, ignore_index=True))
    assert set(panel_dict.keys()) == {"AAPL", "MSFT", "NVDA"}
    assert all(len(s) == 5 for s in panel_dict.values())

    # 5. pd.NaT timestamps are dropped cleanly in both _slice_prices_as_of and _dataframe_to_dict
    nat_idx = pd.DatetimeIndex([pd.NaT, pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-12")])
    nat_ser = pd.Series([999.0, 100.0, 101.0], index=nat_idx)
    sliced_nat, cnt_nat, rng_nat = engine._slice_prices_as_of(
        {"AAPL": nat_ser}, pd.Timestamp("2024-01-15"), {"AAPL"}
    )
    assert cnt_nat == 1
    assert rng_nat == ("2024-01-05", "2024-01-12")
    assert list(sliced_nat["AAPL"].values) == [100.0, 101.0]
    assert sliced_nat["AAPL"].index.notna().all()

    nat_df = pd.DataFrame(
        {"date": [pd.NaT, pd.Timestamp("2024-01-12"), pd.Timestamp("2024-01-05")], "symbol": ["AAPL", "AAPL", "AAPL"], "close": [999.0, 101.0, 100.0]}
    )
    parsed_nat = engine._dataframe_to_dict(nat_df)
    assert list(parsed_nat["AAPL"].values) == [100.0, 101.0]
    assert parsed_nat["AAPL"].index.notna().all()


def test_lookup_price_tz_nat_and_dataframe_to_dict_stacked_panels():
    """Verify _lookup_price_as_of preserves UTC normalization on NaT-containing tz/string indices and _dataframe_to_dict handles unequal/stacked panels."""
    from src.strategies.adaptive_rotation.adaptive_rotation_engine import _lookup_price_as_of

    engine = AdaptiveRotationEngine(_make_multi_group_config())
    target = pd.Timestamp("2024-01-15")

    # 1. tz-aware UTC DatetimeIndex with pd.NaT must not raise TypeError in _lookup_price_as_of
    tz_nat_idx = pd.DatetimeIndex([pd.NaT, pd.Timestamp("2024-01-05", tz="UTC"), pd.Timestamp("2024-01-12", tz="UTC")])
    tz_nat_ser = pd.Series([999.0, 100.0, 105.0], index=tz_nat_idx)
    assert _lookup_price_as_of(tz_nat_ser, target) == pytest.approx(105.0)

    # tz-aware ns resolution + NaT
    tz_ns_nat_idx = tz_nat_idx.as_unit("ns")
    assert _lookup_price_as_of(pd.Series([999.0, 100.0, 106.0], index=tz_ns_nat_idx), target) == pytest.approx(106.0)

    # String index with None + NaT
    str_nat_ser = pd.Series([999.0, 100.0, 107.0], index=[None, "2024-01-05", "2024-01-12"])
    assert _lookup_price_as_of(str_nat_ser, target) == pytest.approx(107.0)

    # 2. Stacked panel with equal block sizes hits fast path (shared DatetimeIndex, exact values)
    dates = pd.date_range("2024-01-05", periods=4, freq="W-FRI")
    stacked = pd.concat(
        [
            pd.DataFrame({"date": dates, "symbol": sym, "close": np.arange(4, dtype=float) + offset})
            for offset, sym in enumerate(("AAPL", "MSFT", "NVDA"))
        ],
        ignore_index=True,
    )
    out_stacked = engine._dataframe_to_dict(stacked)
    assert list(out_stacked.keys()) == ["AAPL", "MSFT", "NVDA"]
    assert out_stacked["AAPL"].index is out_stacked["MSFT"].index
    assert out_stacked["MSFT"].index is out_stacked["NVDA"].index
    assert list(out_stacked["NVDA"].values) == [2.0, 3.0, 4.0, 5.0]

    # 3. Unequal block sizes must fall back cleanly and never mix symbols or lose rows
    unequal = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-12"), pd.Timestamp("2024-01-19"),
                     pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-12")],
            "symbol": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT"],
            "close": [10.0, 11.0, 12.0, 20.0, 21.0],
        }
    )
    out_unequal = engine._dataframe_to_dict(unequal)
    assert list(out_unequal["AAPL"].values) == [10.0, 11.0, 12.0]
    assert list(out_unequal["MSFT"].values) == [20.0, 21.0]

    # 4. Equal total rows divisible by n_groups (6 rows, 2 symbols) with ragged sizes (4 + 2) must not corrupt
    ragged = pd.DataFrame(
        {
            "date": [
                pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-12"),
                pd.Timestamp("2024-01-19"), pd.Timestamp("2024-01-26"),
                pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-05"),
            ],
            "symbol": ["AAPL", "AAPL", "AAPL", "AAPL", "MSFT", "MSFT"],
            "close": [10.0, 11.0, 12.0, 13.0, 20.0, 25.0],
        }
    )
    out_ragged = engine._dataframe_to_dict(ragged)
    assert list(out_ragged["AAPL"].values) == [10.0, 11.0, 12.0, 13.0]
    # Duplicate date keeps last for MSFT
    assert list(out_ragged["MSFT"].values) == [25.0]


