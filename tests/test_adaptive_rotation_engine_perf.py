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
