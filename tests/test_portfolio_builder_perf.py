from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.config_loader import load_config
from src.strategies.adaptive_rotation.intra_group_ranking import GroupRankingResult
from src.strategies.adaptive_rotation.portfolio_builder import (
    PortfolioBuilder,
    PortfolioWeights,
    allocate_group_budgets,
    apply_exception_multiplier,
    build_fallback_portfolio,
    build_portfolio_weights,
    calculate_asset_weights_in_group,
    calculate_risk_budget,
    normalize_weights,
)


@dataclass
class _FakeAssetScore:
    zscore: float = 1.5
    residual_momentum: float = 0.02
    rank: int = 1
    is_valid: bool = True


def _make_ranking(group_name: str, symbols: list[str], as_of: pd.Timestamp) -> GroupRankingResult:
    return GroupRankingResult(
        group_name=group_name,
        asset_scores={s: _FakeAssetScore(rank=i + 1) for i, s in enumerate(symbols)},
        ranked_assets=list(symbols),
        top_n_assets=list(symbols),
        as_of_date=as_of,
    )


def _make_regime(slow_state: str = "risk_on", fast_active: bool = False, group_cap: float = 1.0, cash_floor: float = 0.0):
    return SimpleNamespace(
        fast_risk_off=SimpleNamespace(is_active=fast_active),
        slow_regime=SimpleNamespace(state=SimpleNamespace(value=slow_state)),
        effective_group_cap=group_cap,
        effective_cash_floor=cash_floor,
    )


def test_inverse_volatility_handles_zero_negative_and_non_finite_vols():
    vols = {
        "LOW": 0.1,
        "HIGH": 0.4,
        "ZERO": 0.0,
        "NEG": -0.2,
        "NAN": float("nan"),
        "INF": float("inf"),
    }
    weights = calculate_asset_weights_in_group(
        "tech",
        1.0,
        list(vols.keys()),
        equal_weight=False,
        scheme="inverse_vol",
        volatilities=vols,
    )
    # Invalid vols must receive 0.0 (no ZeroDivisionError, no inf/nan)
    assert weights["ZERO"] == 0.0
    assert weights["NEG"] == 0.0
    assert weights["NAN"] == 0.0
    assert weights["INF"] == 0.0
    # Valid vols split 1.0 in 4:1 ratio -> 0.8 and 0.2
    assert weights["LOW"] == pytest.approx(0.8)
    assert weights["HIGH"] == pytest.approx(0.2)
    assert sum(weights.values()) == pytest.approx(1.0)

    # All invalid vols -> all 0.0 weights safely (fail-safe to cash)
    all_bad = calculate_asset_weights_in_group(
        "tech",
        1.0,
        ["ZERO", "NEG", "NAN"],
        equal_weight=False,
        scheme="inverse_vol",
        volatilities={"ZERO": 0.0, "NEG": -1.0, "NAN": float("nan")},
    )
    assert all(v == 0.0 for v in all_bad.values())

    # Group-level inverse-volatility allocation also handles invalid vols
    gb = allocate_group_budgets(
        ["g1", "g2", "g_bad"],
        0.6,
        scheme="inverse_vol",
        volatilities={"g1": 0.1, "g2": 0.2, "g_bad": 0.0},
        max_group_weight=0.30,
    )
    # g1 gets capped at 0.30, excess 0.10 redistributes to g2 -> 0.30, g_bad gets 0.0
    assert gb["g1"] == pytest.approx(0.30)
    assert gb["g2"] == pytest.approx(0.30)
    assert gb["g_bad"] == pytest.approx(0.0)
    assert sum(gb.values()) == pytest.approx(0.60)


def test_waterfilling_cap_redistribution_conserves_budget_and_respects_caps():
    # 3 groups, budget=1.0, max_group_weight=0.30 -> max feasible total = 0.90 (each 0.30)
    gb_infeasible = allocate_group_budgets(["a", "b", "c"], 1.0, max_group_weight=0.30)
    for v in gb_infeasible.values():
        assert v == pytest.approx(0.30)
    assert sum(gb_infeasible.values()) == pytest.approx(0.90)

    # 4 assets with inverse-vol where 1 asset dominates (vol=0.05 vs 0.50) and max_weight=0.30
    vols = {"A": 0.05, "B": 0.25, "C": 0.25, "D": 0.50}
    w = calculate_asset_weights_in_group(
        "g",
        1.0,
        ["A", "B", "C", "D"],
        scheme="inverse_vol",
        volatilities=vols,
        max_weight=0.30,
    )
    assert all(v <= 0.30 + 1e-12 for v in w.values())
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["A"] == pytest.approx(0.30)
    # Remaining 0.70 split in 1/0.25 : 1/0.25 : 1/0.50 = 4:4:2 -> 7/15, 7/15, 7/30
    assert w["B"] == pytest.approx(0.70 * 4 / 10)
    assert w["C"] == pytest.approx(0.70 * 4 / 10)
    assert w["D"] == pytest.approx(0.70 * 2 / 10)

    # Joint per-asset + per-group cap with exception multiplier in build_portfolio_weights
    dt = pd.Timestamp("2024-02-01")
    rankings = {
        "g1": _make_ranking("g1", ["A1", "A2", "A3"], dt),
        "g2": _make_ranking("g2", ["B1", "B2", "B3"], dt),
    }
    pw = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings,
        exception_symbols=["A1", "A1", "B1"],  # duplicate A1 must not compound
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        max_assets_per_group=3,
        exception_weight_multiplier=2.0,
        max_weight=0.25,
        max_group_weight=0.40,
    )
    assert pw.validate()
    assert all(0.0 <= v <= 0.25 + 1e-12 for v in pw.weights.values())
    assert sum(pw.asset_allocations["g1"].values()) <= 0.40 + 1e-12
    assert sum(pw.asset_allocations["g2"].values()) <= 0.40 + 1e-12
    assert pw.get_invested_weight() == pytest.approx(0.80)


def test_exception_multiplier_conserves_risk_budget_and_deduplicates():
    dt = pd.Timestamp("2024-02-01")
    rankings = {
        "g1": _make_ranking("g1", ["A1", "A2"], dt),
        "g2": _make_ranking("g2", ["B1", "B2"], dt),
    }
    # Risk-off budget = 0.50 (mandatory 50% cash floor)
    pw = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings,
        exception_symbols=["A1", "A1"],  # duplicate A1
        risk_budget=0.50,
        regime_state="risk_off",
        as_of_date=dt,
        max_assets_per_group=2,
        exception_weight_multiplier=1.5,
    )
    assert pw.validate()
    # Total invested MUST conserve risk_budget == 0.50 (cash == 0.50)
    assert pw.get_invested_weight() == pytest.approx(0.50)
    assert pw.cash_weight == pytest.approx(0.50)
    # A1 has 1.5x weight of A2 (not 1.5^2 = 2.25x!)
    assert pw.weights["A1"] / pw.weights["A2"] == pytest.approx(1.5)

    # Standalone apply_exception_multiplier with preserve_total=True vs False
    base = {"A": 0.25, "B": 0.25}
    unconserved = apply_exception_multiplier(base, ["A", "A"], 1.5, preserve_total=False)
    assert unconserved["A"] == pytest.approx(0.375)
    assert unconserved["B"] == pytest.approx(0.25)
    conserved = apply_exception_multiplier(base, ["A", "A"], 1.5, preserve_total=True)
    assert sum(conserved.values()) == pytest.approx(0.50)
    assert conserved["A"] / conserved["B"] == pytest.approx(1.5)


def test_duplicate_symbols_empty_groups_zero_budget_and_sanitization():
    dt = pd.Timestamp("2024-02-01")

    # Duplicate group names and duplicate asset symbols must not silently drop budget
    gb = allocate_group_budgets(["tech", "tech", "bio"], 0.9)
    assert list(gb.keys()) == ["tech", "bio"]
    assert sum(gb.values()) == pytest.approx(0.9)

    aw = calculate_asset_weights_in_group("tech", 0.6, ["AAPL", "AAPL", "MSFT"])
    assert list(aw.keys()) == ["AAPL", "MSFT"]
    assert sum(aw.values()) == pytest.approx(0.6)

    # Shared symbol across two active groups accumulates instead of overwriting
    rankings = {
        "g1": _make_ranking("g1", ["NVDA", "AMD"], dt),
        "g2": _make_ranking("g2", ["NVDA", "INTC"], dt),
        "g_empty": _make_ranking("g_empty", [], dt),
    }
    pw_uncapped = build_portfolio_weights(
        active_groups=["g1", "g2", "g_empty"],
        group_rankings=rankings,
        exception_symbols=[],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        max_assets_per_group=2,
    )
    assert pw_uncapped.validate()
    assert "g_empty" not in pw_uncapped.group_budgets
    assert pw_uncapped.weights["NVDA"] == pytest.approx(0.50)
    assert pw_uncapped.weights["AMD"] == pytest.approx(0.25)
    assert pw_uncapped.weights["INTC"] == pytest.approx(0.25)
    assert pw_uncapped.get_invested_weight() == pytest.approx(1.0)

    # Shared symbol with per-asset + per-group caps + exception multiplier
    pw = build_portfolio_weights(
        active_groups=["g1", "g2", "g_empty"],
        group_rankings=rankings,
        exception_symbols=["NVDA"],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        max_assets_per_group=2,
        exception_weight_multiplier=1.5,
        max_weight=0.40,
        max_group_weight=0.35,
    )
    assert pw.validate()
    assert "g_empty" not in pw.group_budgets
    assert pw.weights["NVDA"] <= 0.40 + 1e-12
    assert sum(pw.asset_allocations["g1"].values()) <= 0.35 + 1e-12
    assert sum(pw.asset_allocations["g2"].values()) <= 0.35 + 1e-12
    # Two groups capped at 0.35 -> max feasible invested total is 0.70
    assert pw.get_invested_weight() == pytest.approx(0.70)

    # Zero risk budget -> 0 weights, cash = 1.0
    pw_zero = build_portfolio_weights(
        active_groups=["g1"],
        group_rankings=rankings,
        exception_symbols=[],
        risk_budget=0.0,
        regime_state="risk_off",
        as_of_date=dt,
    )
    assert pw_zero.validate()
    assert pw_zero.get_invested_weight() == 0.0
    assert pw_zero.cash_weight == 1.0

    # normalize_weights sanitizes NaN / inf / negative and never aliases input
    raw = {"A": float("nan"), "B": float("inf"), "C": -0.5, "D": 1.2}
    normed = normalize_weights(raw, max_total=1.0)
    assert normed is not raw
    assert normed["A"] == 0.0 and normed["B"] == 0.0 and normed["C"] == 0.0
    assert normed["D"] == pytest.approx(1.0)

    zero_norm = normalize_weights({"A": 0.5}, max_total=0.0)
    assert zero_norm == {"A": 0.0}

    # PortfolioWeights.validate rejects negative, NaN, inf weights and bad cash
    assert PortfolioWeights(dt, {"A": -0.2, "B": 0.8}, [], [], 0.4, "risk_on", 1.0, {}, {}).validate() is False
    assert PortfolioWeights(dt, {"A": float("inf"), "B": 0.5}, [], [], 0.5, "risk_on", 1.0, {}, {}).validate() is False
    assert PortfolioWeights(dt, {"A": 0.5}, [], [], -0.5, "risk_on", 0.5, {}, {}).validate() is False


def test_fallback_deduplication_and_invalid_parameters():
    dt = pd.Timestamp("2024-02-01")
    fb = build_fallback_portfolio(["SPY", "SPY", "QQQ"], 0.8, "risk_on", dt, max_weight=0.35)
    assert fb.validate()
    assert list(fb.weights.keys()) == ["SPY", "QQQ"]
    assert fb.weights["SPY"] == pytest.approx(0.35)
    assert fb.weights["QQQ"] == pytest.approx(0.35)
    assert fb.cash_weight == pytest.approx(0.30)
    assert fb.asset_allocations["FALLBACK"] is not fb.weights

    # Validation errors
    with pytest.raises(ValueError):
        calculate_risk_budget(_make_regime(), risk_on_budget=1.5)
    with pytest.raises(ValueError):
        allocate_group_budgets(["g1"], -0.1)
    with pytest.raises(ValueError):
        allocate_group_budgets(["g1"], 0.5, max_group_weight=0.0)
    with pytest.raises(ValueError):
        calculate_asset_weights_in_group("g1", 0.5, ["A"], max_weight=float("nan"))
    with pytest.raises(ValueError):
        apply_exception_multiplier({"A": 0.5}, ["A"], -1.0)
    with pytest.raises(ValueError):
        build_portfolio_weights(
            ["g1"],
            {"g1": _make_ranking("g1", ["A"], dt)},
            [],
            0.5,
            "risk_on",
            dt,
            max_assets_per_group=0,
        )
    # Complex scalars must raise ValueError (never TypeError in float())
    for bad_c in (np.complex64(0.5 + 0j), np.complex128(0.5 + 0j)):
        with pytest.raises(ValueError):
            allocate_group_budgets(["g1"], bad_c)
        with pytest.raises(ValueError):
            calculate_asset_weights_in_group("g1", 0.5, ["A"], max_weight=bad_c)
        with pytest.raises(ValueError):
            apply_exception_multiplier({"A": 0.5}, ["A"], bad_c)
        with pytest.raises(ValueError):
            build_portfolio_weights(
                ["g1"],
                {"g1": _make_ranking("g1", ["A"], dt)},
                [],
                0.5,
                "risk_on",
                dt,
                exception_weight_multiplier=bad_c,
            )
    # Complex values inside weight/vol dicts are sanitized cleanly to 0.0
    assert normalize_weights({"A": np.complex128(0.5 + 0j), "B": 0.4}) == {"A": 0.0, "B": 0.4}
    assert apply_exception_multiplier({"A": np.complex128(0.5 + 0j), "B": 0.4}, ["B"], 1.5) == {
        "A": 0.0,
        "B": pytest.approx(0.6),
    }


def test_portfolio_builder_integration_and_randomized_constraint_invariants():
    cfg_path = Path(__file__).parents[1] / "src" / "strategies" / "AdaptiveRotationConf_v1.2.2.yaml"
    cfg = load_config(str(cfg_path))
    cfg.portfolio.weighting.scheme = "inverse_vol"
    builder = PortfolioBuilder(cfg)

    dt = pd.Timestamp("2024-06-28")
    groups = list(cfg.asset_groups.keys())
    gs = SimpleNamespace(active_groups=groups)
    rankings = {
        g: _make_ranking(g, cfg.asset_groups[g].symbols[:3], dt)
        for g in groups
    }
    exc = SimpleNamespace(get_qualified_symbols=lambda: [cfg.asset_groups[groups[0]].symbols[0]])
    vols = {s: float(0.10 + 0.05 * (i % 7)) for i, s in enumerate(cfg.get_all_symbols())}

    res = builder.build(
        regime_result=_make_regime("neutral", group_cap=0.35, cash_floor=0.1),
        group_strength=gs,
        group_rankings=rankings,
        exceptions=exc,
        as_of_date=dt,
        asset_volatilities=vols,
        max_weight=0.20,
    )
    pw = res.portfolio
    assert pw.validate()
    expected_max = min(pw.risk_budget, cfg.portfolio.max_active_groups * 0.35)
    assert pw.get_invested_weight() == pytest.approx(expected_max)
    assert all(v <= 0.20 + 1e-12 for v in pw.weights.values())
    assert all(sum(a.values()) <= 0.35 + 1e-12 for a in pw.asset_allocations.values())

    # Randomized stress test across 50 portfolios with caps & inverse-vol
    rng = np.random.default_rng(99)
    for _ in range(50):
        n_groups = 8
        g_names = [f"G{i}" for i in range(n_groups)]
        g_rank = {}
        all_syms = []
        for g in g_names:
            syms = [f"{g}_S{j}" for j in range(12)]
            all_syms.extend(syms)
            g_rank[g] = _make_ranking(g, syms, dt)
        vols_r = {s: float(rng.choice([0.05, 0.15, 0.30, 0.60, 0.0, float("nan")])) for s in all_syms}
        budget = float(rng.choice([0.0, 0.5, 0.8, 1.0]))
        exc_syms = list(rng.choice(all_syms, size=10, replace=False))
        pw_r = build_portfolio_weights(
            active_groups=g_names,
            group_rankings=g_rank,
            exception_symbols=exc_syms,
            risk_budget=budget,
            regime_state="neutral",
            as_of_date=dt,
            max_assets_per_group=6,
            exception_weight_multiplier=1.8,
            max_weight=0.08,
            max_group_weight=0.20,
            asset_volatilities=vols_r,
            weighting_scheme="inverse_vol",
        )
        assert pw_r.validate()
        assert all(0.0 <= v <= 0.08 + 1e-12 for v in pw_r.weights.values())
        assert all(sum(a.values()) <= 0.20 + 1e-12 for a in pw_r.asset_allocations.values())
        assert pw_r.get_invested_weight() <= budget + 1e-12


def test_review_regressions_all_six_portfolio_builder_fixes():
    dt = pd.Timestamp("2024-02-01")

    # 1. Per-group redistribution must NEVER violate per-asset max_weight
    rankings_1 = {
        "g1": _make_ranking("g1", ["A1", "A2", "A3"], dt),
        "g2": _make_ranking("g2", ["B1"], dt),
    }
    pw1 = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings_1,
        exception_symbols=["A1", "A2", "A3"],
        risk_budget=0.90,
        regime_state="risk_on",
        as_of_date=dt,
        max_assets_per_group=3,
        exception_weight_multiplier=3.0,
        max_weight=0.30,
        max_group_weight=0.50,
        weighting_scheme="equal",
    )
    assert pw1.validate()
    assert all(0.0 <= v <= 0.30 + 1e-12 for v in pw1.weights.values())
    assert sum(pw1.asset_allocations["g1"].values()) <= 0.50 + 1e-12
    assert sum(pw1.asset_allocations["g2"].values()) <= 0.30 + 1e-12
    assert pw1.weights["B1"] == pytest.approx(0.30)
    assert pw1.get_invested_weight() == pytest.approx(0.80)

    # 2a. Invalid/zero-vol asset must NEVER receive positive weight during redistribution
    rankings_2a = {
        "g1": _make_ranking("g1", ["A1", "A2", "A3"], dt),
        "g2": _make_ranking("g2", ["B_LOW", "B_HIGH", "B_ZERO"], dt),
    }
    pw2a = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings_2a,
        exception_symbols=["A1", "A2", "A3"],
        risk_budget=0.90,
        regime_state="risk_on",
        as_of_date=dt,
        max_assets_per_group=3,
        exception_weight_multiplier=2.0,
        max_weight=0.30,
        max_group_weight=0.50,
        asset_volatilities={"A1": 0.1, "A2": 0.1, "A3": 0.1, "B_LOW": 0.1, "B_HIGH": 0.4, "B_ZERO": 0.0},
        weighting_scheme="inverse_vol",
    )
    assert pw2a.validate()
    assert pw2a.weights["B_ZERO"] == 0.0
    assert all(0.0 <= v <= 0.30 + 1e-12 for v in pw2a.weights.values())
    assert sum(pw2a.asset_allocations["g1"].values()) <= 0.50 + 1e-12
    assert sum(pw2a.asset_allocations["g2"].values()) <= 0.50 + 1e-12

    # 2b. Inverse-vol proportionality preserved during per-group redistribution (5.0 ratio, not 1.82)
    rankings_2b = {
        "g1": _make_ranking("g1", ["A1", "A2", "A3"], dt),
        "g2": _make_ranking("g2", ["B_LOW", "B_HIGH"], dt),
    }
    pw2b = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings_2b,
        exception_symbols=["A1", "A2", "A3"],
        risk_budget=0.90,
        regime_state="risk_on",
        as_of_date=dt,
        max_assets_per_group=3,
        exception_weight_multiplier=2.0,
        max_weight=0.35,
        max_group_weight=0.50,
        asset_volatilities={"A1": 0.1, "A2": 0.1, "A3": 0.1, "B_LOW": 0.1, "B_HIGH": 0.5},
        weighting_scheme="inverse_vol",
    )
    assert pw2b.validate()
    assert all(0.0 <= v <= 0.35 + 1e-12 for v in pw2b.weights.values())
    # g2 total is 0.40 -> B_LOW = 0.5/6 * 0.40 = 1/3, B_HIGH = 0.1/6 * 0.40 = 1/15 -> ratio == 5.0
    assert pw2b.weights["B_LOW"] / pw2b.weights["B_HIGH"] == pytest.approx(5.0)

    # 3. 0.0 <= exc_mult < 1.0 must NOT bypass caps via fast path
    pw3 = build_portfolio_weights(
        active_groups=["g1"],
        group_rankings={"g1": _make_ranking("g1", ["A1", "A2"], dt)},
        exception_symbols=["A1"],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        max_assets_per_group=2,
        exception_weight_multiplier=0.5,
        max_weight=0.30,
        weighting_scheme="equal",
    )
    assert pw3.validate()
    assert all(0.0 <= v <= 0.30 + 1e-12 for v in pw3.weights.values())
    assert pw3.weights["A2"] == pytest.approx(0.30)
    assert pw3.weights["A1"] == pytest.approx(0.30)
    assert pw3.get_invested_weight() == pytest.approx(0.60)

    # 4. Fast path vs general path parity & apply_exception_multiplier preserve_total for exc_mult < 1.0
    rankings_4 = {
        "g1": _make_ranking("g1", ["A1", "A2"], dt),
        "g2": _make_ranking("g2", ["B1", "B2"], dt),
    }
    pw4_eq = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings_4,
        exception_symbols=["A1"],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        exception_weight_multiplier=0.5,
        weighting_scheme="equal",
    )
    pw4_iv = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings_4,
        exception_symbols=["A1"],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        exception_weight_multiplier=0.5,
        asset_volatilities={"A1": 0.2, "A2": 0.2, "B1": 0.2, "B2": 0.2},
        weighting_scheme="inverse_vol",
    )
    assert pw4_eq.get_invested_weight() == pytest.approx(1.0)
    assert pw4_iv.get_invested_weight() == pytest.approx(1.0)
    for sym in ("A1", "A2", "B1", "B2"):
        assert pw4_eq.weights[sym] == pytest.approx(pw4_iv.weights[sym])

    scaled_down = apply_exception_multiplier({"A": 0.25, "B": 0.25}, ["A"], 0.5, preserve_total=True)
    assert sum(scaled_down.values()) == pytest.approx(0.50)
    assert scaled_down["A"] / scaled_down["B"] == pytest.approx(0.5)

    # 5. Cross-group shared symbols: exact sync with asset_allocations, no k^2 inflation, no group cap breach
    rankings_5a = {
        "g1": _make_ranking("g1", ["NVDA", "AMD"], dt),
        "g2": _make_ranking("g2", ["NVDA", "INTC"], dt),
    }
    pw5a = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings_5a,
        exception_symbols=[],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        weighting_scheme="equal",
    )
    assert pw5a.weights["NVDA"] == pytest.approx(0.50)
    assert sum(pw5a.asset_allocations["g1"].values()) + sum(pw5a.asset_allocations["g2"].values()) == pytest.approx(1.0)

    pw5b = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings=rankings_5a,
        exception_symbols=[],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        max_group_weight=0.60,
        weighting_scheme="equal",
    )
    assert pw5b.weights["NVDA"] == pytest.approx(0.50)
    assert pw5b.weights["AMD"] == pytest.approx(0.25)
    assert pw5b.weights["INTC"] == pytest.approx(0.25)

    rankings_5c = {
        "g1": _make_ranking("g1", ["NVDA", "AMD"], dt),
        "g2": _make_ranking("g2", ["NVDA", "INTC"], dt),
        "g3": _make_ranking("g3", ["X1", "X2"], dt),
    }
    pw5c = build_portfolio_weights(
        active_groups=["g1", "g2", "g3"],
        group_rankings=rankings_5c,
        exception_symbols=[],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        max_weight=0.25,
        max_group_weight=0.35,
        weighting_scheme="equal",
    )
    assert pw5c.validate()
    assert all(0.0 <= v <= 0.25 + 1e-12 for v in pw5c.weights.values())
    assert all(sum(a.values()) <= 0.35 + 1e-12 for a in pw5c.asset_allocations.values())
    assert pw5c.weights["NVDA"] == pytest.approx(0.25)
    assert sum(pw5c.asset_allocations["g3"].values()) <= 0.35 + 1e-12
    # Exact synchronization between weights and summed asset_allocations
    for sym in pw5c.weights:
        alloc_sum = sum(a.get(sym, 0.0) for a in pw5c.asset_allocations.values())
        assert pw5c.weights[sym] == pytest.approx(alloc_sum)

    # 6. Subnormal volatility (1e-320) and total_raw overflow (1e-308) must not collapse portfolio to 0
    pw6a = build_portfolio_weights(
        active_groups=["g1"],
        group_rankings={"g1": _make_ranking("g1", ["A", "B"], dt)},
        exception_symbols=[],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        max_weight=0.60,
        asset_volatilities={"A": 1e-320, "B": 0.1},
        weighting_scheme="inverse_vol",
    )
    assert pw6a.validate()
    assert pw6a.weights["A"] == pytest.approx(0.60)
    assert pw6a.weights["B"] == pytest.approx(0.40)

    pw6b = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings={
            "g1": _make_ranking("g1", ["A1", "A2"], dt),
            "g2": _make_ranking("g2", ["B1", "B2"], dt),
        },
        exception_symbols=[],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        asset_volatilities={"A1": 1e-308, "A2": 1e-308, "B1": 1e-308, "B2": 1e-308},
        weighting_scheme="inverse_vol",
    )
    assert pw6b.validate()
    assert pw6b.get_invested_weight() == pytest.approx(1.0)
    for sym in ("A1", "A2", "B1", "B2"):
        assert pw6b.weights[sym] == pytest.approx(0.25)


def test_scale_invariant_constraints_and_valid_vol_mean():
    """Verify constraint enforcement is scale-invariant for extreme raw weights and group vol averages only valid vols."""
    from src.strategies.adaptive_rotation.portfolio_builder import (
        _enforce_portfolio_constraints_array,
        _enforce_shared_portfolio_constraints_array,
    )

    dt = pd.Timestamp("2024-06-28")

    # 1. Tiny (1e-200) and huge (1e200) raw weights in disjoint and shared constraint enforcers
    for scale in (1e-200, 1e200):
        w_raw = np.array([3.0 * scale, 1.0 * scale, 1.0 * scale, 1.0 * scale], dtype=np.float64)
        g_starts = np.array([0, 2], dtype=np.intp)
        g_ends = np.array([2, 4], dtype=np.intp)
        res = _enforce_portfolio_constraints_array(
            w_raw,
            g_starts,
            g_ends,
            True,
            2,
            target_budget=0.8,
            max_weight=0.35,
            max_group_weight=0.45,
        )
        assert np.isfinite(res).all()
        assert res.sum() == pytest.approx(0.8)
        assert res[0] == pytest.approx(0.3375)
        assert res[1] == pytest.approx(0.1125)
        assert res[2] + res[3] == pytest.approx(0.35)

        slot_raw = np.array([3.0 * scale, 1.0 * scale, 1.0 * scale, 1.0 * scale], dtype=np.float64)
        slot_to_u = np.array([0, 0, 1, 2], dtype=np.intp)
        sg_starts = np.array([0, 2], dtype=np.intp)
        sg_ends = np.array([2, 4], dtype=np.intp)
        res_s = _enforce_shared_portfolio_constraints_array(
            slot_raw,
            slot_to_u,
            3,
            sg_starts,
            sg_ends,
            True,
            2,
            target_budget=0.8,
            max_weight=0.35,
            max_group_weight=0.50,
        )
        assert np.isfinite(res_s).all()
        assert res_s.sum() == pytest.approx(0.8)
        assert res_s[0] + res_s[1] == pytest.approx(0.35)
        assert res_s[2] == pytest.approx(0.225)
        assert res_s[3] == pytest.approx(0.225)

        # Also hit max_group_weight on group 0 with 4 unique symbols at scale (1e-200 and 1e200)
        res_g = _enforce_shared_portfolio_constraints_array(
            np.array([2.0 * scale, 2.0 * scale, 1.0 * scale, 1.0 * scale], dtype=np.float64),
            np.array([0, 1, 2, 3], dtype=np.intp),
            4,
            sg_starts,
            sg_ends,
            True,
            2,
            target_budget=0.8,
            max_weight=0.35,
            max_group_weight=0.50,
        )
        assert np.isfinite(res_g).all()
        assert res_g.sum() == pytest.approx(0.8)
        assert res_g[0] + res_g[1] == pytest.approx(0.50)
        assert res_g[2] + res_g[3] == pytest.approx(0.30)

    # Extreme dynamic range across groups: group 1's 1e-20 raw weight must still absorb deficit
    w_dyn = np.array([2.0, 1.0, 1e-20], dtype=np.float64)
    res_dyn = _enforce_portfolio_constraints_array(
        w_dyn,
        np.array([0, 2], dtype=np.intp),
        np.array([2, 3], dtype=np.intp),
        True,
        2,
        target_budget=0.8,
        max_weight=0.35,
        max_group_weight=0.50,
    )
    assert res_dyn[0] == pytest.approx(1.0 / 3.0)
    assert res_dyn[1] == pytest.approx(1.0 / 6.0)
    assert res_dyn[2] == pytest.approx(0.30)

    # 2. Inverse-vol group vol calculation averages ONLY valid asset vols (ignores missing/invalid entries)
    pw_valid = build_portfolio_weights(
        active_groups=["g1", "g2"],
        group_rankings={
            "g1": _make_ranking("g1", ["A1", "A2", "A3_MISSING"], dt),
            "g2": _make_ranking("g2", ["B1"], dt),
        },
        exception_symbols=[],
        risk_budget=1.0,
        regime_state="risk_on",
        as_of_date=dt,
        asset_volatilities={"A1": 0.20, "A2": 0.20, "B1": 0.20},
        weighting_scheme="inverse_vol",
    )
    assert pw_valid.validate()
    assert pw_valid.group_budgets["g1"] == pytest.approx(0.50)
    assert pw_valid.group_budgets["g2"] == pytest.approx(0.50)
    assert pw_valid.weights["A1"] == pytest.approx(0.25)
    assert pw_valid.weights["A2"] == pytest.approx(0.25)
    assert pw_valid.weights.get("A3_MISSING", 0.0) == pytest.approx(0.0)
    assert pw_valid.weights["B1"] == pytest.approx(0.50)


