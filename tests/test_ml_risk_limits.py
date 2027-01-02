"""Unit tests for MLStockSelectionStrategy.apply_risk_limits."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.strategies.base_strategy import StrategyConfig
from src.strategies.ml_strategy import MLStockSelectionStrategy


def _make_strategy(max_weight_per_stock: float = 0.1, max_sector_weight: float = 0.3) -> MLStockSelectionStrategy:
    cfg = SimpleNamespace(
        name="test_ml_strategy",
        max_weight_per_stock=max_weight_per_stock,
        max_sector_weight=max_sector_weight,
    )
    return MLStockSelectionStrategy(cfg)


def test_apply_risk_limits_sector_redistribution_preserves_total_weight():
    """Total weight must remain 1.0 when sector caps are feasible, independent of stock split."""
    strategy = _make_strategy(max_weight_per_stock=0.5, max_sector_weight=0.3)

    # Tech is 60% across 5 stocks; under-cap sectors have enough room for all 30% freed weight.
    rows_split = (
        [{"gvkey": f"T{i}", "sector": "Tech", "weight": 0.12} for i in range(5)]
        + [{"gvkey": f"H{i}", "sector": "Health", "weight": 0.05} for i in range(2)]
        + [{"gvkey": f"E{i}", "sector": "Energy", "weight": 0.03} for i in range(5)]
        + [{"gvkey": f"U{i}", "sector": "Utilities", "weight": 0.03} for i in range(5)]
    )
    df_split = pd.DataFrame(rows_split)
    out_split = strategy.apply_risk_limits(df_split)

    sector_sums = out_split.groupby("sector")["weight"].sum()
    assert np.isclose(out_split["weight"].sum(), 1.0, atol=1e-9)
    assert (out_split["weight"] <= 0.5 + 1e-9).all()
    assert (sector_sums <= 0.3 + 1e-9).all()
    # All under-cap sectors started equal in weight? Health=0.10, Energy=0.15, Utilities=0.15.
    # Proportional scaling of (0.10, 0.15, 0.15) to sum 0.70 -> (0.175, 0.2625, 0.2625).
    assert np.isclose(sector_sums["Tech"], 0.30, atol=1e-9)
    assert np.isclose(sector_sums["Health"], 0.175, atol=1e-9)
    assert np.isclose(sector_sums["Energy"], 0.2625, atol=1e-9)
    assert np.isclose(sector_sums["Utilities"], 0.2625, atol=1e-9)

    # Splitting Tech into 1 stock instead of 5 must produce identical sector totals.
    rows_single = (
        [{"gvkey": "T0", "sector": "Tech", "weight": 0.60}]
        + [{"gvkey": f"H{i}", "sector": "Health", "weight": 0.05} for i in range(2)]
        + [{"gvkey": f"E{i}", "sector": "Energy", "weight": 0.03} for i in range(5)]
        + [{"gvkey": f"U{i}", "sector": "Utilities", "weight": 0.03} for i in range(5)]
    )
    out_single = strategy.apply_risk_limits(pd.DataFrame(rows_single))
    assert np.isclose(out_single["weight"].sum(), 1.0, atol=1e-9)
    pd.testing.assert_series_equal(
        out_single.groupby("sector")["weight"].sum(),
        sector_sums,
        atol=1e-9,
    )


def test_apply_risk_limits_default_config_feasible_portfolio():
    """Default config (0.1 stock / 0.3 sector) must not inflate total weight above 1.0."""
    strategy = MLStockSelectionStrategy(StrategyConfig(name="default_ml"))
    rows = (
        [{"gvkey": f"S1_{i}", "sector": "S1", "weight": 0.04} for i in range(10)]
        + [{"gvkey": f"S2_{i}", "sector": "S2", "weight": 0.04} for i in range(5)]
        + [{"gvkey": f"S3_{i}", "sector": "S3", "weight": 0.04} for i in range(5)]
        + [{"gvkey": f"S4_{i}", "sector": "S4", "weight": 0.04} for i in range(5)]
    )
    out = strategy.apply_risk_limits(pd.DataFrame(rows))

    sector_sums = out.groupby("sector")["weight"].sum()
    assert np.isclose(out["weight"].sum(), 1.0, atol=1e-9)
    assert (out["weight"] <= 0.1 + 1e-9).all()
    assert (out["weight"] >= 0.0).all()
    assert (sector_sums <= 0.3 + 1e-9).all()
    assert np.isclose(sector_sums["S1"], 0.30, atol=1e-9)
    for sec in ("S2", "S3", "S4"):
        assert np.isclose(sector_sums[sec], 0.70 / 3.0, atol=1e-9)


def test_apply_risk_limits_joint_stock_and_sector_infeasible_reaches_max_feasible():
    """When combined stock and sector caps make sum(w)=1 infeasible, reach exact feasible maximum."""
    strategy = _make_strategy(max_weight_per_stock=0.20, max_sector_weight=0.30)
    rows = (
        [{"gvkey": "T0", "sector": "Tech", "weight": 0.40}]
        + [{"gvkey": f"F{i}", "sector": "Finance", "weight": 0.06} for i in range(5)]
        + [{"gvkey": "H0", "sector": "Health", "weight": 0.15}]
        + [{"gvkey": "E0", "sector": "Energy", "weight": 0.15}]
    )
    out = strategy.apply_risk_limits(pd.DataFrame(rows))

    sector_sums = out.groupby("sector")["weight"].sum()
    # Tech max=0.20 (1 stock * 0.20), Finance max=0.30 (5 * 0.06), Health max=0.20, Energy max=0.20 -> total 0.90
    assert np.isclose(out["weight"].sum(), 0.90, atol=1e-9)
    assert (out["weight"] <= 0.20 + 1e-9).all()
    assert (sector_sums <= 0.30 + 1e-9).all()
    assert np.isclose(sector_sums["Tech"], 0.20, atol=1e-9)
    assert np.isclose(sector_sums["Finance"], 0.30, atol=1e-9)
    assert np.isclose(sector_sums["Health"], 0.20, atol=1e-9)
    assert np.isclose(sector_sums["Energy"], 0.20, atol=1e-9)


def test_apply_risk_limits_sector_and_stock_cap_preserve_feasible_sum():
    """Sector with skewed weights uses full sector room while capping individual stocks."""
    strategy = _make_strategy(max_weight_per_stock=0.20, max_sector_weight=0.30)
    rows = (
        [{"gvkey": "T0", "sector": "Tech", "weight": 0.40}]
        + [{"gvkey": "T1", "sector": "Tech", "weight": 0.05}]
        + [{"gvkey": "T2", "sector": "Tech", "weight": 0.05}]
        + [{"gvkey": f"F{i}", "sector": "Finance", "weight": 0.10} for i in range(3)]
        + [{"gvkey": f"H{i}", "sector": "Health", "weight": 0.05} for i in range(2)]
        + [{"gvkey": f"E{i}", "sector": "Energy", "weight": 0.05} for i in range(2)]
    )
    out = strategy.apply_risk_limits(pd.DataFrame(rows))

    sector_sums = out.groupby("sector")["weight"].sum()
    # Feasible capacities: Tech=0.30, Finance=0.30, Health=0.20, Energy=0.20 -> exact 1.00
    assert np.isclose(out["weight"].sum(), 1.0, atol=1e-9)
    assert (out["weight"] <= 0.20 + 1e-9).all()
    assert (sector_sums <= 0.30 + 1e-9).all()
    assert np.isclose(sector_sums["Tech"], 0.30, atol=1e-9)
    assert np.isclose(sector_sums["Finance"], 0.30, atol=1e-9)
    assert np.isclose(sector_sums["Health"], 0.20, atol=1e-9)
    assert np.isclose(sector_sums["Energy"], 0.20, atol=1e-9)


def test_apply_risk_limits_preserves_zero_weights_and_handles_nan_sectors():
    """Zero-weight stocks stay zero and rows with missing sector still respect stock caps."""
    strategy = _make_strategy(max_weight_per_stock=0.25, max_sector_weight=0.35)
    df = pd.DataFrame(
        [
            {"gvkey": "T0", "sector": "Tech", "weight": 0.60},
            {"gvkey": "T1", "sector": "Tech", "weight": 0.00},
            {"gvkey": "H0", "sector": "Health", "weight": 0.20},
            {"gvkey": "N0", "sector": np.nan, "weight": 0.20},
        ]
    )
    out = strategy.apply_risk_limits(df)

    indexed = out.set_index("gvkey")["weight"]
    assert indexed["T1"] == 0.0
    # Tech has only 1 positive-weight stock, so max(Tech) = min(0.35, 0.25) = 0.25.
    # Max feasible total across the 3 active names is 3 * 0.25 = 0.75.
    assert np.isclose(indexed["T0"], 0.25, atol=1e-9)
    assert np.isclose(indexed["H0"], 0.25, atol=1e-9)
    assert np.isclose(indexed["N0"], 0.25, atol=1e-9)
    assert np.isclose(out["weight"].sum(), 0.75, atol=1e-9)


def test_apply_risk_limits_stock_only_without_sector_column():
    """Without a sector column, stock caps redistribute proportionally up to feasible maximum."""
    strategy = _make_strategy(max_weight_per_stock=0.30, max_sector_weight=0.30)
    # Feasible case (4 stocks * 0.30 = 1.20 >= 1.0)
    df_feasible = pd.DataFrame(
        [
            {"gvkey": "A", "weight": 0.60},
            {"gvkey": "B", "weight": 0.25},
            {"gvkey": "C", "weight": 0.10},
            {"gvkey": "D", "weight": 0.05},
        ]
    )
    out = strategy.apply_risk_limits(df_feasible)
    indexed = out.set_index("gvkey")["weight"]
    assert np.isclose(out["weight"].sum(), 1.0, atol=1e-9)
    assert np.isclose(indexed["A"], 0.30, atol=1e-9)
    assert np.isclose(indexed["B"], 0.30, atol=1e-9)
    # Remaining 0.40 is split in the original C:D ratio (0.10:0.05 = 2:1) -> 4/15 and 2/15.
    assert np.isclose(indexed["C"], 4.0 / 15.0, atol=1e-9)
    assert np.isclose(indexed["D"], 2.0 / 15.0, atol=1e-9)

    # Infeasible case (3 stocks * 0.30 = 0.90 < 1.0): every stock hits cap cleanly.
    df_infeasible = pd.DataFrame(
        [
            {"gvkey": "A", "weight": 0.60},
            {"gvkey": "B", "weight": 0.30},
            {"gvkey": "C", "weight": 0.10},
        ]
    )
    out_inf = strategy.apply_risk_limits(df_infeasible)
    assert np.isclose(out_inf["weight"].sum(), 0.90, atol=1e-9)
    assert np.allclose(out_inf["weight"].to_numpy(), [0.30, 0.30, 0.30], atol=1e-9)


def test_apply_risk_limits_all_nan_sectors_does_not_raise_key_error():
    """All-NaN sector column must not build a MultiIndex or raise KeyError."""
    strategy = _make_strategy(max_weight_per_stock=0.25, max_sector_weight=0.30)
    df = pd.DataFrame(
        [
            {"gvkey": "N0", "sector": np.nan, "weight": 0.50},
            {"gvkey": "N1", "sector": np.nan, "weight": 0.30},
            {"gvkey": "N2", "sector": None, "weight": 0.15},
            {"gvkey": "N3", "sector": pd.NA, "weight": 0.05},
        ]
    )
    out = strategy.apply_risk_limits(df)
    indexed = out.set_index("gvkey")["weight"]

    assert out["weight"].notna().all()
    assert np.isclose(out["weight"].sum(), 1.0, atol=1e-9)
    assert (out["weight"] <= 0.25 + 1e-9).all()
    # Original proportions 10:6:3:1 scaled by 2.5 -> N0=0.25 (capped), N1=0.25 (capped),
    # remaining 0.50 split 3:1 -> N2=0.375 (capped at 0.25), N3 gets remaining 0.25.
    assert np.isclose(indexed["N0"], 0.25, atol=1e-9)
    assert np.isclose(indexed["N1"], 0.25, atol=1e-9)
    assert np.isclose(indexed["N2"], 0.25, atol=1e-9)
    assert np.isclose(indexed["N3"], 0.25, atol=1e-9)

    # Also verify feasible all-NaN case where redistribution stays strictly below cap:
    # 10:6:3:1 with cap 0.30 -> scaled [0.50, 0.30, 0.15, 0.05] -> capped N0=0.30, N1=0.30,
    # remaining 0.40 split 3:1 -> N2=0.30 (capped), N3=0.10.
    strategy_30 = _make_strategy(max_weight_per_stock=0.30, max_sector_weight=0.30)
    out_30 = strategy_30.apply_risk_limits(df)
    indexed_30 = out_30.set_index("gvkey")["weight"]
    assert np.isclose(out_30["weight"].sum(), 1.0, atol=1e-9)
    assert np.isclose(indexed_30["N0"], 0.30, atol=1e-9)
    assert np.isclose(indexed_30["N1"], 0.30, atol=1e-9)
    assert np.isclose(indexed_30["N2"], 0.30, atol=1e-9)
    assert np.isclose(indexed_30["N3"], 0.10, atol=1e-9)


def test_apply_risk_limits_duplicate_index_matches_reset_index():
    """Duplicate DataFrame index labels (e.g., pd.concat without ignore_index) must not raise IndexError."""
    strategy = _make_strategy(max_weight_per_stock=0.20, max_sector_weight=0.35)
    part_a = pd.DataFrame(
        [
            {"gvkey": "T0", "sector": "Tech", "weight": 0.50},
            {"gvkey": "T1", "sector": "Tech", "weight": 0.10},
            {"gvkey": "H0", "sector": "Health", "weight": 0.10},
        ],
        index=[0, 1, 2],
    )
    part_b = pd.DataFrame(
        [
            {"gvkey": "T2", "sector": "Tech", "weight": 0.05},
            {"gvkey": "E0", "sector": "Energy", "weight": 0.15},
            {"gvkey": "E1", "sector": "Energy", "weight": 0.10},
        ],
        index=[0, 1, 2],
    )
    dup_df = pd.concat([part_a, part_b])  # duplicate index [0, 1, 2, 0, 1, 2]
    assert not dup_df.index.is_unique

    out_dup = strategy.apply_risk_limits(dup_df)
    out_unique = strategy.apply_risk_limits(dup_df.reset_index(drop=True))

    assert (dup_df.index == out_dup.index).all()
    assert np.allclose(out_dup["weight"].to_numpy(), out_unique["weight"].to_numpy(), atol=1e-12)
    # Max feasible capacities: Tech=0.35 (3*0.20 capped by 0.35), Health=0.20 (1*0.20), Energy=0.35 (2*0.20 capped by 0.35) -> 0.90
    assert np.isclose(out_dup["weight"].sum(), 0.90, atol=1e-9)
    assert (out_dup.groupby("sector")["weight"].sum() <= 0.35 + 1e-9).all()

    # Also verify without sector column
    dup_no_sec = dup_df.drop(columns=["sector"])
    out_no_sec = strategy.apply_risk_limits(dup_no_sec)
    out_no_sec_ref = strategy.apply_risk_limits(dup_no_sec.reset_index(drop=True))
    assert np.allclose(out_no_sec["weight"].to_numpy(), out_no_sec_ref["weight"].to_numpy(), atol=1e-12)
    assert np.isclose(out_no_sec["weight"].sum(), 1.0, atol=1e-9)


def test_apply_risk_limits_non_finite_weights_and_missing_sector_cap():
    """+inf/-inf weights are ignored without producing NaN, and NaN-sector singletons respect max_sector_weight."""
    strategy = _make_strategy(max_weight_per_stock=0.50, max_sector_weight=0.50)
    df_inf = pd.DataFrame(
        [
            {"gvkey": "A", "sector": "Tech", "weight": 0.60},
            {"gvkey": "B", "sector": "Tech", "weight": np.inf},
            {"gvkey": "C", "sector": "Health", "weight": 0.40},
            {"gvkey": "D", "sector": "Energy", "weight": -np.inf},
        ]
    )
    out_inf = strategy.apply_risk_limits(df_inf)
    indexed_inf = out_inf.set_index("gvkey")["weight"]

    assert out_inf["weight"].notna().all()
    assert np.isfinite(out_inf["weight"]).all()
    assert np.isclose(out_inf["weight"].sum(), 1.0, atol=1e-9)
    assert indexed_inf["B"] == 0.0
    assert indexed_inf["D"] == 0.0
    assert np.isclose(indexed_inf["A"], 0.50, atol=1e-9)
    assert np.isclose(indexed_inf["C"], 0.50, atol=1e-9)

    # When max_sector_weight < max_weight_per_stock, a NaN-sector singleton is capped at max_sector_weight
    tight_sec_strategy = _make_strategy(max_weight_per_stock=0.30, max_sector_weight=0.15)
    df_na_cap = pd.DataFrame(
        [
            {"gvkey": "N0", "sector": np.nan, "weight": 0.60},
            {"gvkey": "H0", "sector": "Health", "weight": 0.10},
            {"gvkey": "H1", "sector": "Health", "weight": 0.10},
            {"gvkey": "E0", "sector": "Energy", "weight": 0.10},
            {"gvkey": "E1", "sector": "Energy", "weight": 0.10},
        ]
    )
    out_cap = tight_sec_strategy.apply_risk_limits(df_na_cap)
    indexed_cap = out_cap.set_index("gvkey")["weight"]
    # Health cap = min(0.15, 2*0.30)=0.15, Energy cap = 0.15, N0 singleton cap = min(0.15, 0.30)=0.15 -> max feasible = 0.45
    assert np.isclose(indexed_cap["N0"], 0.15, atol=1e-9)
    assert np.isclose(out_cap.groupby("sector")["weight"].sum()["Health"], 0.15, atol=1e-9)
    assert np.isclose(out_cap.groupby("sector")["weight"].sum()["Energy"], 0.15, atol=1e-9)
    assert np.isclose(out_cap["weight"].sum(), 0.45, atol=1e-9)

