"""
Portfolio Builder
=================

Constructs target portfolio from all strategy signals.

Key Features:
- Integrates market regime, group strength, intra-group ranking, and exceptions
- Equal-weight and inverse-volatility allocation within groups and across groups
- Iterative water-filling redistribution for per-asset and per-group weight caps
- Budget-conserving exception asset priority and weight multiplier
- Market regime risk budget adjustment and cash floor conservation
- Cash as residual

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config_loader import AdaptiveRotationConfig
from .exception_framework import ExceptionDetectionResult
from .group_strength import GroupStrengthResult
from .intra_group_ranking import GroupRankingResult
from .market_regime import MarketRegimeResult


_INF = math.inf
_REAL_SCALARS = (int, float, np.floating, np.integer)
_VALID_SCHEMES = frozenset(("equal", "inverse_vol", "inverse_volatility", "risk_parity"))
_TOL = 1e-12


# ============================================================================
# Validation & Water-Filling Helpers
# ============================================================================

def _validate_unit_budget(budget: float, name: str = "budget") -> float:
    """Validate a finite risk/total budget in [0.0, 1.0]."""
    if type(budget) is float:
        if 0.0 <= budget <= 1.0:
            return budget
        raise ValueError(f"{name} must be in [0, 1], got {budget!r}")
    if isinstance(budget, bool) or not isinstance(budget, _REAL_SCALARS):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {budget!r}")
    val = float(budget)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {budget!r}")
    return val


def _validate_non_negative_budget(budget: float, name: str = "budget") -> float:
    """Validate a finite non-negative budget."""
    if type(budget) is float:
        if 0.0 <= budget < _INF:
            return budget
        raise ValueError(f"{name} must be finite and >= 0, got {budget!r}")
    if isinstance(budget, bool) or not isinstance(budget, _REAL_SCALARS):
        raise ValueError(f"{name} must be a finite non-negative number, got {budget!r}")
    val = float(budget)
    if not (0.0 <= val < _INF):
        raise ValueError(f"{name} must be finite and >= 0, got {budget!r}")
    return val


def _validate_positive_cap(cap: Optional[float], name: str) -> Optional[float]:
    """Validate an optional finite strictly-positive weight cap."""
    if cap is None:
        return None
    if type(cap) is float:
        if 0.0 < cap < _INF:
            return cap
        raise ValueError(f"{name} must be finite and > 0, got {cap!r}")
    if isinstance(cap, bool) or not isinstance(cap, _REAL_SCALARS):
        raise ValueError(f"{name} must be a finite number > 0, got {cap!r}")
    val = float(cap)
    if not (0.0 < val < _INF):
        raise ValueError(f"{name} must be finite and > 0, got {cap!r}")
    return val


def _resolve_scheme(equal_weight: bool, scheme: Optional[str]) -> str:
    """Resolve weighting scheme while preserving equal_weight=False compatibility."""
    if scheme is not None:
        s = str(scheme).strip().lower()
        if s not in _VALID_SCHEMES:
            raise ValueError(
                f"weighting scheme must be one of {sorted(_VALID_SCHEMES)}, got {scheme!r}"
            )
        return "inverse_vol" if s in ("inverse_vol", "inverse_volatility", "risk_parity") else "equal"
    if equal_weight:
        return "equal"
    raise NotImplementedError("Only equal_weight is currently supported")


def _extract_inverse_vol_raw_weights(
    keys: Sequence[str],
    volatilities: Optional[Dict[str, float]],
) -> np.ndarray:
    """
    Build positive raw weights proportional to 1 / volatility for valid entries,
    scaled by ``min_vol`` so all valid entries lie in ``(0, 1]`` without overflow.

    Entries with missing, zero, negative, or non-finite volatility receive 0.0
    weight so they never cause division by zero or inf/nan propagation.
    """
    n = len(keys)
    if n == 0 or not volatilities:
        return np.zeros(n, dtype=np.float64)

    v_get = volatilities.get
    inf = _INF
    vols = [0.0] * n
    has_valid = False
    min_vol = inf
    for i, key in enumerate(keys):
        vol = v_get(key)
        if type(vol) is float:
            fvol = vol
        elif type(vol) is int or (
            vol is not None
            and not isinstance(vol, bool)
            and isinstance(vol, (np.floating, np.integer))
        ):
            fvol = float(vol)
        else:
            continue
        if 0.0 < fvol < inf:
            vols[i] = fvol
            has_valid = True
            if fvol < min_vol:
                min_vol = fvol

    if not has_valid:
        return np.zeros(n, dtype=np.float64)

    vals = [min_vol / v if v > 0.0 else 0.0 for v in vols]
    return np.asarray(vals, dtype=np.float64)


def _waterfill_allocate_array(
    raw_weights: np.ndarray,
    budget: float,
    max_weight: Optional[float],
) -> np.ndarray:
    """
    Allocate ``budget`` proportionally to positive ``raw_weights`` subject to
    ``0 <= w_i <= max_weight`` via exact iterative water-filling redistribution.
    """
    n = raw_weights.size
    if n == 0 or budget <= 0.0:
        return np.zeros(n, dtype=np.float64)

    pos_mask = np.isfinite(raw_weights) & (raw_weights > 0.0)
    if not pos_mask.any():
        return np.zeros(n, dtype=np.float64)

    clean = np.where(pos_mask, raw_weights, 0.0)
    max_raw = float(clean.max())
    if not (max_raw > 0.0):
        return np.zeros(n, dtype=np.float64)

    # Defensively scale by max_raw into [0, 1] to eliminate total_raw overflow
    scaled = clean / max_raw

    if max_weight is None:
        total_raw = float(scaled.sum())
        if not (total_raw > 0.0):
            return np.zeros(n, dtype=np.float64)
        return (scaled / total_raw) * budget

    active_count = int(pos_mask.sum())
    effective_budget = min(budget, active_count * max_weight)

    # Fast path: single unconstrained proportional split already respects cap
    total_raw = float(scaled.sum())
    trial = (scaled / total_raw) * effective_budget
    if float(trial.max()) <= max_weight + 1e-15:
        if max_weight < float(trial.max()):
            np.minimum(trial, max_weight, out=trial)
        return trial

    # Exact iterative water-filling redistribution
    alloc = np.zeros(n, dtype=np.float64)
    free_mask = pos_mask.copy()
    remaining = effective_budget

    for _ in range(active_count):
        if remaining <= _TOL:
            break
        free_raw = scaled[free_mask]
        free_sum = float(free_raw.sum())
        if not (free_sum > 0.0):
            break

        free_idx = np.flatnonzero(free_mask)
        proposals = (free_raw / free_sum) * remaining
        capped_local = proposals > max_weight
        if not capped_local.any():
            alloc[free_idx] = proposals
            remaining = 0.0
            break

        capped_idx = free_idx[capped_local]
        alloc[capped_idx] = max_weight
        free_mask[capped_idx] = False
        remaining -= capped_idx.size * max_weight

    return alloc


def _compute_group_sums(
    arr: np.ndarray,
    group_starts: np.ndarray,
    group_ends: np.ndarray,
    strict_starts: bool,
) -> np.ndarray:
    """Compute per-group sums using O(1)-dispatch reduceat when slices are non-empty."""
    if strict_starts:
        return np.add.reduceat(arr, group_starts)
    return np.asarray(
        [float(arr[int(s):int(e)].sum()) for s, e in zip(group_starts, group_ends)],
        dtype=np.float64,
    )


def _enforce_portfolio_constraints_array(
    weights: np.ndarray,
    group_starts: np.ndarray,
    group_ends: np.ndarray,
    strict_starts: bool,
    n_groups: int,
    target_budget: float,
    max_weight: Optional[float],
    max_group_weight: Optional[float],
) -> np.ndarray:
    """
    Simultaneously enforce per-asset ``max_weight``, per-group ``max_group_weight``,
    and total ``target_budget`` via iterative water-filling redistribution using
    zero-copy contiguous group slices ``[group_starts[g]:group_ends[g]]``.
    """
    n = weights.size
    if n == 0 or target_budget <= 0.0:
        return np.zeros(n, dtype=np.float64)

    base_raw = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    max_raw = float(base_raw.max())
    if not (max_raw > 0.0):
        return np.zeros(n, dtype=np.float64)
    base_raw = base_raw / max_raw
    if float(base_raw.sum()) <= 0.0:
        return np.zeros(n, dtype=np.float64)

    # Step 1: Enforce per-asset max_weight + target_budget
    alloc = _waterfill_allocate_array(base_raw, target_budget, max_weight)

    if max_group_weight is None or n_groups == 0 or group_starts.size == 0:
        return alloc

    if float(alloc.sum()) <= _TOL:
        return alloc

    # Fast exit if no group already violates max_group_weight
    group_sums = _compute_group_sums(alloc, group_starts, group_ends, strict_starts)
    if not (group_sums > max_group_weight + 1e-12).any():
        return alloc

    # Step 2: Enforce per-group max_group_weight while keeping per-asset max_weight
    # and conserving target_budget by redistributing excess into non-saturated groups/assets.
    active_mask = (base_raw > 0.0).astype(np.float64)
    active_per_group = _compute_group_sums(active_mask, group_starts, group_ends, strict_starts)
    if max_weight is None:
        eff_group_cap = np.full(n_groups, max_group_weight, dtype=np.float64)
    else:
        eff_group_cap = np.minimum(max_group_weight, active_per_group * max_weight)

    max_possible_total = min(target_budget, float(eff_group_cap.sum()))
    for _ in range(n_groups + 2):
        group_sums = _compute_group_sums(alloc, group_starts, group_ends, strict_starts)
        over_groups = group_sums > eff_group_cap + 1e-12
        if not over_groups.any():
            break

        for g in np.flatnonzero(over_groups):
            s_i = int(group_starts[g])
            e_i = int(group_ends[g])
            if e_i > s_i:
                alloc[s_i:e_i] = _waterfill_allocate_array(
                    base_raw[s_i:e_i], float(eff_group_cap[g]), max_weight
                )

        current_total = float(alloc.sum())
        deficit = max_possible_total - current_total
        if deficit <= _TOL:
            break

        group_sums = _compute_group_sums(alloc, group_starts, group_ends, strict_starts)
        group_headroom = np.maximum(0.0, eff_group_cap - group_sums)
        if float(group_headroom.max()) <= _TOL:
            break

        group_headroom_rep = np.repeat(group_headroom, group_ends - group_starts)
        eligible_raw = np.where((active_mask > 0.0) & (group_headroom_rep > _TOL), base_raw, 0.0)
        if float(eligible_raw.sum()) <= 0.0:
            break

        # Water-fill deficit across groups bounded by true effective group headroom
        g_raw = _compute_group_sums(eligible_raw, group_starts, group_ends, strict_starts)
        g_cap_rem = group_headroom.copy()
        g_add = np.zeros(n_groups, dtype=np.float64)
        rem_def = deficit
        for _ in range(n_groups):
            avail = (g_cap_rem > _TOL) & (g_raw > 0.0)
            if not avail.any() or rem_def <= _TOL:
                break
            sub = _waterfill_allocate_array(np.where(avail, g_raw, 0.0), rem_def, None)
            over = avail & (sub > g_cap_rem + 1e-15)
            if not over.any():
                g_add += sub
                rem_def = 0.0
                break
            g_add[over] += g_cap_rem[over]
            rem_def -= float(g_cap_rem[over].sum())
            g_cap_rem[over] = 0.0

        for g in np.flatnonzero(g_add > _TOL):
            s_i = int(group_starts[g])
            e_i = int(group_ends[g])
            if e_i <= s_i:
                continue
            new_g_budget = min(float(group_sums[g] + g_add[g]), float(eff_group_cap[g]))
            if new_g_budget > float(group_sums[g]) + _TOL:
                alloc[s_i:e_i] = _waterfill_allocate_array(
                    base_raw[s_i:e_i], new_g_budget, max_weight
                )

    return np.where(np.isfinite(alloc) & (alloc > 0.0), alloc, 0.0)


def _enforce_shared_portfolio_constraints_array(
    slot_raw: np.ndarray,
    slot_to_unique: np.ndarray,
    n_unique: int,
    group_starts: np.ndarray,
    group_ends: np.ndarray,
    strict_starts: bool,
    n_groups: int,
    target_budget: float,
    max_weight: Optional[float],
    max_group_weight: Optional[float],
) -> np.ndarray:
    """
    Jointly project per-group slot weights onto per-unique-symbol ``max_weight``,
    per-group ``max_group_weight``, and total ``target_budget`` while preserving
    exact synchronization between slot allocations and aggregated unique weights.
    """
    n_slots = slot_raw.size
    if n_slots == 0 or target_budget <= 0.0:
        return np.zeros(n_slots, dtype=np.float64)

    base_raw = np.where(np.isfinite(slot_raw) & (slot_raw > 0.0), slot_raw, 0.0)
    max_raw = float(base_raw.max())
    if not (max_raw > 0.0):
        return np.zeros(n_slots, dtype=np.float64)
    base_raw = base_raw / max_raw
    total_raw = float(base_raw.sum())
    if total_raw <= 0.0:
        return np.zeros(n_slots, dtype=np.float64)

    alloc = (base_raw / total_raw) * target_budget

    sym_sums = np.bincount(slot_to_unique, weights=alloc, minlength=n_unique)
    sym_over = max_weight is not None and float(sym_sums.max()) > max_weight + 1e-12
    grp_over = (
        max_group_weight is not None
        and n_groups > 0
        and group_starts.size > 0
        and bool(
            (_compute_group_sums(alloc, group_starts, group_ends, strict_starts) > max_group_weight + 1e-12).any()
        )
    )
    if not sym_over and not grp_over:
        return alloc

    has_group_cap = max_group_weight is not None and n_groups > 0 and group_starts.size > 0
    if has_group_cap:
        active_per_group = _compute_group_sums(
            (base_raw > 0.0).astype(np.float64), group_starts, group_ends, strict_starts
        )
        if max_weight is None:
            eff_group_cap = np.full(n_groups, max_group_weight, dtype=np.float64)
        else:
            eff_group_cap = np.minimum(max_group_weight, active_per_group * max_weight)
        max_possible_total = min(target_budget, float(eff_group_cap.sum()))
    else:
        eff_group_cap = None
        max_possible_total = (
            min(target_budget, n_unique * max_weight) if max_weight is not None else target_budget
        )

    max_iters = n_unique + n_groups + 4
    for _ in range(max_iters):
        # 1. Enforce per-unique-symbol max_weight by scaling each over-cap symbol's slots
        if max_weight is not None:
            sym_sums = np.bincount(slot_to_unique, weights=alloc, minlength=n_unique)
            over_u = np.flatnonzero(sym_sums > max_weight + 1e-12)
            if over_u.size > 0:
                for u in over_u:
                    alloc[slot_to_unique == u] *= max_weight / float(sym_sums[u])

        # 2. Enforce per-group max_group_weight by scaling each over-cap group's slots
        if has_group_cap:
            group_sums = _compute_group_sums(alloc, group_starts, group_ends, strict_starts)
            over_g = np.flatnonzero(group_sums > eff_group_cap + 1e-12)
            if over_g.size > 0:
                for g in over_g:
                    s_i = int(group_starts[g])
                    e_i = int(group_ends[g])
                    if e_i > s_i:
                        alloc[s_i:e_i] *= float(eff_group_cap[g]) / float(group_sums[g])

        sym_sums = np.bincount(slot_to_unique, weights=alloc, minlength=n_unique)
        sym_viol = max_weight is not None and bool((sym_sums > max_weight + 1e-12).any())
        if has_group_cap:
            group_sums = _compute_group_sums(alloc, group_starts, group_ends, strict_starts)
            grp_viol = bool((group_sums > eff_group_cap + 1e-12).any())
        else:
            grp_viol = False

        if sym_viol or grp_viol:
            continue

        current_total = float(alloc.sum())
        deficit = max_possible_total - current_total
        if deficit <= _TOL:
            break

        sym_headroom_slot = (
            np.full(n_slots, _INF, dtype=np.float64)
            if max_weight is None
            else np.maximum(0.0, max_weight - sym_sums[slot_to_unique])
        )
        if has_group_cap:
            group_headroom = np.maximum(0.0, eff_group_cap - group_sums)
            group_headroom_slot = np.repeat(group_headroom, group_ends - group_starts)
        else:
            group_headroom = None
            group_headroom_slot = np.full(n_slots, _INF, dtype=np.float64)

        eligible = (base_raw > 0.0) & (sym_headroom_slot > _TOL) & (group_headroom_slot > _TOL)
        if not eligible.any():
            break
        elig_raw = np.where(eligible, base_raw, 0.0)

        if has_group_cap:
            g_raw = _compute_group_sums(elig_raw, group_starts, group_ends, strict_starts)
            g_sym_headroom = (
                np.full(n_groups, _INF, dtype=np.float64)
                if max_weight is None
                else _compute_group_sums(sym_headroom_slot, group_starts, group_ends, strict_starts)
            )
            g_cap_rem = np.minimum(group_headroom, g_sym_headroom)
            g_add = np.zeros(n_groups, dtype=np.float64)
            rem_def = deficit
            for _ in range(n_groups):
                avail = (g_cap_rem > _TOL) & (g_raw > 0.0)
                if not avail.any() or rem_def <= _TOL:
                    break
                sub = _waterfill_allocate_array(np.where(avail, g_raw, 0.0), rem_def, None)
                over = avail & (sub > g_cap_rem + 1e-15)
                if not over.any():
                    g_add += sub
                    rem_def = 0.0
                    break
                g_add[over] += g_cap_rem[over]
                rem_def -= float(g_cap_rem[over].sum())
                g_cap_rem[over] = 0.0

            added_any = False
            for g in np.flatnonzero(g_add > _TOL):
                s_i = int(group_starts[g])
                e_i = int(group_ends[g])
                if e_i <= s_i:
                    continue
                g_slice_raw = elig_raw[s_i:e_i]
                sub_alloc = _waterfill_allocate_array(g_slice_raw, float(g_add[g]), None)
                if float(sub_alloc.sum()) > _TOL:
                    alloc[s_i:e_i] += sub_alloc
                    added_any = True
            if not added_any:
                break
        else:
            sub_alloc = _waterfill_allocate_array(elig_raw, deficit, None)
            if float(sub_alloc.sum()) <= _TOL:
                break
            alloc += sub_alloc

    return np.where(np.isfinite(alloc) & (alloc > 0.0), alloc, 0.0)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass(slots=True)
class PortfolioWeights:
    """Portfolio construction output"""
    as_of_date: pd.Timestamp
    weights: Dict[str, float]  # symbol → weight (0 to 1)

    # Metadata for audit
    active_groups: List[str]
    exception_symbols: List[str]
    cash_weight: float

    # Regime impact
    regime_state: str
    risk_budget: float  # Total risk budget (0 to 1)

    # Allocation details
    group_budgets: Dict[str, float]  # group → budget
    asset_allocations: Dict[str, Dict[str, float]]  # group → {symbol: weight}

    def validate(self) -> bool:
        """Validate that weights are finite, non-negative, and sum to <= 1.0."""
        if not math.isfinite(self.cash_weight) or self.cash_weight < -1e-9:
            return False

        total = 0.0
        for w in self.weights.values():
            if not math.isfinite(w) or w < -1e-9:
                return False
            total += w

        return total <= 1.0 + 1e-6

    def get_weight(self, symbol: str) -> float:
        """Get weight for a specific symbol"""
        return self.weights.get(symbol, 0.0)

    def get_invested_weight(self) -> float:
        """Get total invested weight (excluding cash)"""
        return sum(self.weights.values())

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'date': self.as_of_date.strftime('%Y-%m-%d'),
            'weights': self.weights,
            'cash_weight': self.cash_weight,
            'regime_state': self.regime_state,
            'risk_budget': self.risk_budget,
            'active_groups': self.active_groups,
            'exception_symbols': self.exception_symbols,
        }


@dataclass
class PortfolioBuildResult:
    """Complete portfolio build result with diagnostics"""
    portfolio: PortfolioWeights

    # Input summaries
    regime_result: Optional[MarketRegimeResult] = None
    group_strength: Optional[GroupStrengthResult] = None
    group_rankings: Optional[Dict[str, GroupRankingResult]] = None
    exceptions: Optional[ExceptionDetectionResult] = None

    # Build diagnostics
    constraints_applied: Dict[str, any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


# ============================================================================
# Risk Budget Calculation
# ============================================================================

def calculate_risk_budget(
    regime_result: MarketRegimeResult,
    risk_on_budget: float = 1.0,
    risk_off_budget: float = 0.5,
) -> Tuple[float, str]:
    """
    Calculate risk budget based on market regime.
    """
    risk_on = _validate_unit_budget(risk_on_budget, "risk_on_budget")
    risk_off = _validate_unit_budget(risk_off_budget, "risk_off_budget")

    if regime_result.fast_risk_off.is_active:
        return risk_off, "fast_risk_off"

    slow_state = regime_result.slow_regime.state

    if slow_state.value == "risk_off":
        return risk_off, "risk_off"
    elif slow_state.value == "neutral":
        neutral_budget = (risk_on + risk_off) * 0.5
        return neutral_budget, "neutral"
    else:  # risk_on
        return risk_on, "risk_on"


# ============================================================================
# Group Budget Allocation
# ============================================================================

def allocate_group_budgets(
    active_groups: List[str],
    risk_budget: float,
    equal_weight: bool = True,
    *,
    max_group_weight: Optional[float] = None,
    volatilities: Optional[Dict[str, float]] = None,
    scheme: Optional[str] = None,
) -> Dict[str, float]:
    """
    Allocate budget to unique active groups with optional inverse-volatility
    weighting and per-group water-filling cap redistribution.
    """
    budget = _validate_unit_budget(risk_budget, "risk_budget")
    cap = _validate_positive_cap(max_group_weight, "max_group_weight")
    resolved_scheme = _resolve_scheme(equal_weight, scheme)

    unique_groups = list(dict.fromkeys(active_groups))
    n = len(unique_groups)
    if n == 0:
        return {}
    if budget == 0.0:
        return dict.fromkeys(unique_groups, 0.0)

    if resolved_scheme == "equal":
        eff = budget if cap is None else min(budget, n * cap)
        w = eff / n if cap is None else min(eff / n, cap)
        return dict.fromkeys(unique_groups, w)

    raw = _extract_inverse_vol_raw_weights(unique_groups, volatilities)
    alloc = _waterfill_allocate_array(raw, budget, cap)
    return dict(zip(unique_groups, alloc.tolist()))


# ============================================================================
# Asset Weight Calculation
# ============================================================================

def calculate_asset_weights_in_group(
    group_name: str,
    group_budget: float,
    top_assets: List[str],
    equal_weight: bool = True,
    *,
    volatilities: Optional[Dict[str, float]] = None,
    max_weight: Optional[float] = None,
    scheme: Optional[str] = None,
) -> Dict[str, float]:
    """
    Calculate asset weights within a group with optional inverse-volatility
    weighting and per-asset water-filling cap redistribution.
    """
    budget = _validate_non_negative_budget(group_budget, "group_budget")
    cap = _validate_positive_cap(max_weight, "max_weight")
    resolved_scheme = _resolve_scheme(equal_weight, scheme)

    unique_assets = list(dict.fromkeys(top_assets))
    n = len(unique_assets)
    if n == 0:
        return {}
    if budget == 0.0:
        return dict.fromkeys(unique_assets, 0.0)

    if resolved_scheme == "equal":
        eff = budget if cap is None else min(budget, n * cap)
        w = eff / n if cap is None else min(eff / n, cap)
        return dict.fromkeys(unique_assets, w)

    raw = _extract_inverse_vol_raw_weights(unique_assets, volatilities)
    alloc = _waterfill_allocate_array(raw, budget, cap)
    return dict(zip(unique_assets, alloc.tolist()))


def apply_exception_multiplier(
    weights: Dict[str, float],
    exception_symbols: List[str],
    multiplier: float,
    *,
    preserve_total: bool = False,
) -> Dict[str, float]:
    """
    Apply weight multiplier to unique exception assets.

    Non-finite and negative weights are sanitized to 0.0, and duplicate entries
    in ``exception_symbols`` are applied once rather than compounded. When
    ``preserve_total=True``, the post-multiplier weights are rescaled to conserve
    the pre-multiplier total invested weight.
    """
    if type(multiplier) is float:
        if not (0.0 <= multiplier < _INF):
            raise ValueError(f"multiplier must be finite and >= 0, got {multiplier!r}")
        mult = multiplier
    elif isinstance(multiplier, bool) or not isinstance(multiplier, _REAL_SCALARS):
        raise ValueError(f"multiplier must be a finite number >= 0, got {multiplier!r}")
    else:
        mult = float(multiplier)
        if not (0.0 <= mult < _INF):
            raise ValueError(f"multiplier must be finite and >= 0, got {multiplier!r}")

    if not weights:
        return {}

    exc_set = set(exception_symbols)
    inf = _INF
    all_clean = True
    for w in weights.values():
        if type(w) is float:
            if not (0.0 <= w < inf):
                all_clean = False
                break
        elif isinstance(w, bool) or not isinstance(w, _REAL_SCALARS) or not (0.0 <= float(w) < inf):
            all_clean = False
            break

    if all_clean:
        updated = weights.copy()
        if exc_set:
            for sym in exc_set:
                if sym in updated:
                    updated[sym] *= mult
        if preserve_total:
            new_total = sum(updated.values())
            orig_total = sum(weights.values())
            if new_total > 0.0 and orig_total > 0.0 and new_total != orig_total:
                scale = orig_total / new_total
                for sym in updated:
                    updated[sym] *= scale
        return updated

    sanitized: Dict[str, float] = {}
    orig_total = 0.0
    new_total = 0.0
    for sym, w in weights.items():
        fw = float(w) if (not isinstance(w, bool) and isinstance(w, _REAL_SCALARS)) else 0.0
        if not (0.0 <= fw < inf):
            fw = 0.0
        orig_total += fw
        if sym in exc_set:
            fw *= mult
        sanitized[sym] = fw
        new_total += fw

    if preserve_total and new_total > 0.0 and orig_total > 0.0 and new_total != orig_total:
        scale = orig_total / new_total
        for sym in sanitized:
            sanitized[sym] *= scale

    return sanitized


# ============================================================================
# Portfolio Construction
# ============================================================================

def normalize_weights(
    weights: Dict[str, float],
    max_total: float = 1.0,
) -> Dict[str, float]:
    """
    Sanitize and normalize weights so all entries are finite, non-negative,
    and sum to at most ``max_total``. Always returns a fresh dictionary.
    """
    max_w = _validate_non_negative_budget(max_total, "max_total")

    if not weights:
        return {}
    if max_w == 0.0:
        return dict.fromkeys(weights, 0.0)

    inf = _INF
    all_clean = True
    total = 0.0
    for w in weights.values():
        if type(w) is float:
            if 0.0 <= w < inf:
                total += w
            else:
                all_clean = False
                break
        elif isinstance(w, bool) or not isinstance(w, _REAL_SCALARS):
            all_clean = False
            break
        else:
            fw = float(w)
            if 0.0 <= fw < inf:
                total += fw
            else:
                all_clean = False
                break

    if all_clean:
        if total > max_w and total > 0.0:
            scale = max_w / total
            return {sym: w * scale for sym, w in weights.items()}
        return weights.copy()

    clean: Dict[str, float] = {}
    total = 0.0
    for sym, w in weights.items():
        fw = float(w) if (not isinstance(w, bool) and isinstance(w, _REAL_SCALARS)) else 0.0
        if not (0.0 <= fw < inf):
            fw = 0.0
        clean[sym] = fw
        total += fw

    if total > max_w and total > 0.0:
        scale = max_w / total
        for sym in clean:
            clean[sym] *= scale

    return clean


def build_fallback_portfolio(
    fallback_symbols: List[str],
    risk_budget: float,
    regime_state: str,
    as_of_date: pd.Timestamp,
    *,
    max_weight: Optional[float] = None,
    volatilities: Optional[Dict[str, float]] = None,
    scheme: str = "equal",
) -> PortfolioWeights:
    """
    Build fallback portfolio when no groups qualify.
    """
    budget = _validate_unit_budget(risk_budget, "risk_budget")
    cap = _validate_positive_cap(max_weight, "max_weight")
    resolved_scheme = _resolve_scheme(True, scheme)

    unique_symbols = list(dict.fromkeys(fallback_symbols))
    n_symbols = len(unique_symbols)
    if n_symbols == 0:
        return PortfolioWeights(
            as_of_date=as_of_date,
            weights={},
            active_groups=["FALLBACK"],
            exception_symbols=[],
            cash_weight=1.0,
            regime_state=regime_state,
            risk_budget=budget,
            group_budgets={},
            asset_allocations={},
        )

    if budget == 0.0:
        return PortfolioWeights(
            as_of_date=as_of_date,
            weights=dict.fromkeys(unique_symbols, 0.0),
            active_groups=["FALLBACK"],
            exception_symbols=[],
            cash_weight=1.0,
            regime_state=regime_state,
            risk_budget=0.0,
            group_budgets={"FALLBACK": 0.0},
            asset_allocations={"FALLBACK": dict.fromkeys(unique_symbols, 0.0)},
        )

    if resolved_scheme == "equal":
        eff = budget if cap is None else min(budget, n_symbols * cap)
        w = eff / n_symbols if cap is None else min(eff / n_symbols, cap)
        weights = dict.fromkeys(unique_symbols, w)
        invested = w * n_symbols
    else:
        raw = _extract_inverse_vol_raw_weights(unique_symbols, volatilities)
        alloc = _waterfill_allocate_array(raw, budget, cap)
        weights = dict(zip(unique_symbols, alloc.tolist()))
        invested = float(alloc.sum())

    cash_weight = max(0.0, 1.0 - invested)

    return PortfolioWeights(
        as_of_date=as_of_date,
        weights=weights,
        active_groups=["FALLBACK"],
        exception_symbols=[],
        cash_weight=cash_weight,
        regime_state=regime_state,
        risk_budget=budget,
        group_budgets={"FALLBACK": invested},
        asset_allocations={"FALLBACK": weights.copy()},
    )


def build_portfolio_weights(
    active_groups: List[str],
    group_rankings: Dict[str, GroupRankingResult],
    exception_symbols: List[str],
    risk_budget: float,
    regime_state: str,
    as_of_date: pd.Timestamp,
    max_assets_per_group: int = 2,
    exception_weight_multiplier: float = 1.5,
    *,
    max_weight: Optional[float] = None,
    max_group_weight: Optional[float] = None,
    asset_volatilities: Optional[Dict[str, float]] = None,
    weighting_scheme: str = "equal",
) -> PortfolioWeights:
    """
    Build portfolio weights from all inputs with vectorized constraint enforcement,
    budget-conserving exception weighting, and safe handling of duplicate symbols,
    empty groups, and invalid volatilities.
    """
    budget = _validate_unit_budget(risk_budget, "risk_budget")
    asset_cap = _validate_positive_cap(max_weight, "max_weight")
    group_cap = _validate_positive_cap(max_group_weight, "max_group_weight")
    resolved_scheme = _resolve_scheme(True, weighting_scheme)

    if isinstance(max_assets_per_group, bool) or not isinstance(max_assets_per_group, (int, np.integer)):
        raise ValueError(f"max_assets_per_group must be a positive integer, got {max_assets_per_group!r}")
    max_per_group = int(max_assets_per_group)
    if max_per_group < 1:
        raise ValueError(f"max_assets_per_group must be >= 1, got {max_assets_per_group}")

    if type(exception_weight_multiplier) is float:
        if not (0.0 <= exception_weight_multiplier < _INF):
            raise ValueError(
                f"exception_weight_multiplier must be finite and >= 0, got {exception_weight_multiplier}"
            )
        exc_mult = exception_weight_multiplier
    elif isinstance(exception_weight_multiplier, bool) or not isinstance(
        exception_weight_multiplier, _REAL_SCALARS
    ):
        raise ValueError(
            f"exception_weight_multiplier must be finite and >= 0, got {exception_weight_multiplier!r}"
        )
    else:
        exc_mult = float(exception_weight_multiplier)
        if not (0.0 <= exc_mult < _INF):
            raise ValueError(
                f"exception_weight_multiplier must be finite and >= 0, got {exception_weight_multiplier}"
            )

    unique_active = list(dict.fromkeys(active_groups))
    exc_unique = list(dict.fromkeys(exception_symbols))
    if not unique_active or budget == 0.0:
        return PortfolioWeights(
            as_of_date=as_of_date,
            weights={},
            active_groups=unique_active,
            exception_symbols=exc_unique,
            cash_weight=1.0,
            regime_state=regime_state,
            risk_budget=budget,
            group_budgets={},
            asset_allocations={},
        )

    # Step 1: Collect selected assets for valid groups (deduplicated per group)
    valid_groups: List[str] = []
    group_assets_list: List[List[str]] = []
    group_sizes: List[int] = []
    min_group_size: Optional[int] = None

    for group_name in unique_active:
        ranking_result = group_rankings.get(group_name)
        if ranking_result is None:
            continue
        raw_top = ranking_result.get_top_n(max_per_group)
        if not raw_top:
            continue
        top_assets = list(dict.fromkeys(raw_top)) if len(raw_top) > 1 else list(raw_top)
        na = len(top_assets)
        if min_group_size is None or na < min_group_size:
            min_group_size = na
        valid_groups.append(group_name)
        group_assets_list.append(top_assets)
        group_sizes.append(na)

    n_groups = len(valid_groups)
    if n_groups == 0:
        return PortfolioWeights(
            as_of_date=as_of_date,
            weights={},
            active_groups=[],
            exception_symbols=exc_unique,
            cash_weight=1.0,
            regime_state=regime_state,
            risk_budget=budget,
            group_budgets={},
            asset_allocations={},
        )

    # Step 2: Allocate group budgets across valid groups (and pre-extract inverse-vol once)
    inv_vol_groups: Optional[List[List[float]]] = None
    if resolved_scheme == "equal":
        eff_g = budget if group_cap is None else min(budget, n_groups * group_cap)
        g_w = eff_g / n_groups if group_cap is None else min(eff_g / n_groups, group_cap)
        group_budgets = dict.fromkeys(valid_groups, g_w)
        group_budget_list = [g_w] * n_groups
    else:
        # Extract valid asset vols ONCE and compute overflow-safe scaled 1/vol group weights
        inv_vol_groups = []
        group_vols = [0.0] * n_groups
        if asset_volatilities:
            v_get = asset_volatilities.get
            inf = _INF
            for g_idx, (g_name, assets) in enumerate(zip(valid_groups, group_assets_list)):
                direct = v_get(g_name)
                direct_vol = 0.0
                if type(direct) is float:
                    if 0.0 < direct < inf:
                        direct_vol = direct
                elif type(direct) is int or (
                    direct is not None and not isinstance(direct, bool) and isinstance(direct, (np.floating, np.integer))
                ):
                    fd = float(direct)
                    if 0.0 < fd < inf:
                        direct_vol = fd

                asset_vols_g: List[float] = []
                av_append = asset_vols_g.append
                v_max = 0.0
                for sym in assets:
                    vol = v_get(sym)
                    if type(vol) is float:
                        fvol = vol
                    elif type(vol) is int or (
                        vol is not None and not isinstance(vol, bool) and isinstance(vol, (np.floating, np.integer))
                    ):
                        fvol = float(vol)
                    else:
                        fvol = 0.0
                    if 0.0 < fvol < inf:
                        av_append(fvol)
                        if fvol > v_max:
                            v_max = fvol
                    else:
                        av_append(0.0)
                inv_vol_groups.append(asset_vols_g)
                if direct_vol > 0.0:
                    group_vols[g_idx] = direct_vol
                elif v_max > 0.0:
                    valid_vols = [v / v_max for v in asset_vols_g if v > 0.0]
                    group_vols[g_idx] = (sum(valid_vols) / len(valid_vols)) * v_max
        else:
            inv_vol_groups = [[0.0] * len(assets) for assets in group_assets_list]

        valid_g_vols = [gv for gv in group_vols if gv > 0.0]
        if valid_g_vols:
            min_g_vol = min(valid_g_vols)
            group_raw = np.asarray(
                [min_g_vol / gv if gv > 0.0 else 0.0 for gv in group_vols],
                dtype=np.float64,
            )
        else:
            group_raw = np.zeros(n_groups, dtype=np.float64)
        group_budget_arr = _waterfill_allocate_array(group_raw, budget, group_cap)
        group_budget_list = group_budget_arr.tolist()
        group_budgets = dict(zip(valid_groups, group_budget_list))

    exc_set = set(exc_unique)
    use_exc = bool(exc_set) and exc_mult != 1.0

    # Fast C-dict path for equal weighting when exc_mult >= 1.0, caps do not bind, and symbols are unique
    if resolved_scheme == "equal" and (not use_exc or exc_mult > 1.0):
        scale = 1.0
        if use_exc:
            pre_total = 0.0
            for top_assets, na, gb in zip(group_assets_list, group_sizes, group_budget_list):
                if gb <= 0.0:
                    continue
                nh = len(exc_set.intersection(top_assets))
                pre_total += (gb / na) * (na + (exc_mult - 1.0) * nh) if nh else gb
            eff_total = sum(group_budget_list)
            if pre_total > eff_total > 0.0:
                scale = eff_total / pre_total

        mult_factor = (exc_mult if use_exc else 1.0) * scale
        max_w_pos = (max(group_budget_list) / min_group_size) * mult_factor
        max_g_pos = max(group_budget_list) * mult_factor
        caps_ok = (asset_cap is None or max_w_pos <= asset_cap) and (
            group_cap is None or max_g_pos <= group_cap
        )
        if caps_ok:
            all_w: Dict[str, float] = {}
            allocs: Dict[str, Dict[str, float]] = {}
            shared = False
            for g_name, top_assets, na, gb in zip(valid_groups, group_assets_list, group_sizes, group_budget_list):
                w_norm = (gb / na) * scale if scale != 1.0 else (gb / na)
                gw = dict.fromkeys(top_assets, w_norm)
                if use_exc and gb > 0.0:
                    hits = gw.keys() & exc_set
                    if hits:
                        w_e = w_norm * exc_mult
                        for s in hits:
                            gw[s] = w_e
                allocs[g_name] = gw
                prev_len = len(all_w)
                all_w.update(gw)
                if len(all_w) != prev_len + na:
                    shared = True

            if not shared:
                invested_weight = sum(all_w.values())
                cash_weight = max(0.0, 1.0 - invested_weight)
                return PortfolioWeights(
                    as_of_date=as_of_date,
                    weights=all_w,
                    active_groups=valid_groups,
                    exception_symbols=exc_unique,
                    cash_weight=cash_weight,
                    regime_state=regime_state,
                    risk_budget=budget,
                    group_budgets=group_budgets,
                    asset_allocations=allocs,
                )

    # Step 3: General vectorized path (inverse-volatility, exc_mult < 1, binding caps, or shared symbols)
    symbols: List[str] = []
    sym_extend = symbols.extend
    group_starts_list: List[int] = []
    group_ends_list: List[int] = []
    raw_asset_weights: List[float] = []
    w_extend = raw_asset_weights.extend

    for g_idx, (top_assets, gb) in enumerate(zip(group_assets_list, group_budget_list)):
        n_g = len(top_assets)
        if gb <= 0.0:
            sub_list = [0.0] * n_g
        elif resolved_scheme == "equal":
            eff_sub = gb if asset_cap is None else min(gb, n_g * asset_cap)
            w_sub = eff_sub / n_g if asset_cap is None else min(eff_sub / n_g, asset_cap)
            sub_list = [w_sub] * n_g
        else:
            asset_vols_g = inv_vol_groups[g_idx]
            pos_vols = [v for v in asset_vols_g if v > 0.0]
            if pos_vols:
                min_v = min(pos_vols)
                sub_raw = np.asarray(
                    [min_v / v if v > 0.0 else 0.0 for v in asset_vols_g],
                    dtype=np.float64,
                )
            else:
                sub_raw = np.zeros(n_g, dtype=np.float64)
            sub_list = _waterfill_allocate_array(sub_raw, gb, asset_cap).tolist()

        group_starts_list.append(len(symbols))
        sym_extend(top_assets)
        w_extend(sub_list)
        group_ends_list.append(len(symbols))

    weights_arr = np.asarray(raw_asset_weights, dtype=np.float64)
    n_slots = len(symbols)
    group_starts_arr = np.asarray(group_starts_list, dtype=np.int64)
    group_ends_arr = np.asarray(group_ends_list, dtype=np.int64)
    strict_starts = bool(np.all(group_starts_arr[1:] > group_starts_arr[:-1])) if n_groups > 1 else True

    # Fast duplicate check via dict construction (avoids symbol_to_idx dict in the 99.9% unique case)
    weights_list = weights_arr.tolist()
    all_weights_probe = dict(zip(symbols, weights_list))
    has_shared = len(all_weights_probe) != n_slots

    if not has_shared:
        # Step 4: Apply exception multiplier (deduplicated)
        if use_exc:
            for i, sym in enumerate(symbols):
                if sym in exc_set:
                    weights_list[i] *= exc_mult
            weights_arr = np.asarray(weights_list, dtype=np.float64)

        # Step 5: Enforce per-asset cap, per-group cap, and total budget conservation
        weights_arr = _enforce_portfolio_constraints_array(
            weights_arr,
            group_starts=group_starts_arr,
            group_ends=group_ends_arr,
            strict_starts=strict_starts,
            n_groups=n_groups,
            target_budget=budget,
            max_weight=asset_cap,
            max_group_weight=group_cap,
        )
        weights_list = weights_arr.tolist()

        # Step 6: Build final output dictionaries
        all_weights = dict(zip(symbols, weights_list))
        asset_allocations: Dict[str, Dict[str, float]] = {}
        for g_name, s_i, e_i in zip(valid_groups, group_starts_list, group_ends_list):
            asset_allocations[g_name] = dict(zip(symbols[s_i:e_i], weights_list[s_i:e_i]))
        invested_weight = float(weights_arr.sum())
    else:
        # Rare path: symbols shared across multiple groups — keep slot_weights as true per-group contributions
        sym_to_unique: Dict[str, int] = {}
        unique_syms: List[str] = []
        slot_to_unique_list: List[int] = []
        for sym in symbols:
            u_idx = sym_to_unique.get(sym)
            if u_idx is None:
                u_idx = len(unique_syms)
                sym_to_unique[sym] = u_idx
                unique_syms.append(sym)
            slot_to_unique_list.append(u_idx)

        slot_to_unique = np.asarray(slot_to_unique_list, dtype=np.int64)
        n_unique = len(unique_syms)
        slot_raw = weights_arr.copy()

        # Step 4: Apply exception multiplier once per slot of an exception symbol
        if use_exc:
            for i, sym in enumerate(symbols):
                if sym in exc_set:
                    slot_raw[i] *= exc_mult

        # Step 5: Jointly project slot weights onto unique-symbol cap, per-group cap, and total budget
        slot_weights = _enforce_shared_portfolio_constraints_array(
            slot_raw,
            slot_to_unique=slot_to_unique,
            n_unique=n_unique,
            group_starts=group_starts_arr,
            group_ends=group_ends_arr,
            strict_starts=strict_starts,
            n_groups=n_groups,
            target_budget=budget,
            max_weight=asset_cap,
            max_group_weight=group_cap,
        )

        # Step 6: Aggregate unique symbol weights directly from final slot contributions
        agg_weights = np.bincount(slot_to_unique, weights=slot_weights, minlength=n_unique)
        all_weights = dict(zip(unique_syms, agg_weights.tolist()))
        invested_weight = float(agg_weights.sum())

        slot_weights_list = slot_weights.tolist()
        asset_allocations = {}
        for g_name, s_i, e_i in zip(valid_groups, group_starts_list, group_ends_list):
            asset_allocations[g_name] = dict(zip(symbols[s_i:e_i], slot_weights_list[s_i:e_i]))

    cash_weight = max(0.0, 1.0 - invested_weight)

    return PortfolioWeights(
        as_of_date=as_of_date,
        weights=all_weights,
        active_groups=valid_groups,
        exception_symbols=exc_unique,
        cash_weight=cash_weight,
        regime_state=regime_state,
        risk_budget=budget,
        group_budgets=group_budgets,
        asset_allocations=asset_allocations,
    )


# ============================================================================
# High-Level API
# ============================================================================

class PortfolioBuilder:
    """
    Builds target portfolio from strategy signals.
    """

    def __init__(self, config: AdaptiveRotationConfig):
        """
        Initialize portfolio builder.
        """
        self.config = config

        # Portfolio constraints
        self.max_active_groups = config.portfolio.max_active_groups
        self.max_assets_per_group = config.ranking.top_n_per_group
        self.allow_exception = config.portfolio.allow_exception
        self.exception_weight_multiplier = config.portfolio.exception_weight_multiplier
        self.weighting_scheme = config.portfolio.weighting.scheme

        # Regime budgets
        self.risk_on_budget = 1.0 - config.market_regime.slow_regime.mapping.risk_on.cash_floor
        self.risk_off_budget = 1.0 - config.market_regime.slow_regime.mapping.risk_off.cash_floor

    def build(
        self,
        regime_result: MarketRegimeResult,
        group_strength: GroupStrengthResult,
        group_rankings: Dict[str, GroupRankingResult],
        exceptions: ExceptionDetectionResult,
        as_of_date: pd.Timestamp,
        *,
        asset_volatilities: Optional[Dict[str, float]] = None,
        max_weight: Optional[float] = None,
        max_group_weight: Optional[float] = None,
    ) -> PortfolioBuildResult:
        """
        Build portfolio from all strategy signals.
        """
        warnings: List[str] = []
        constraints: Dict[str, any] = {}

        # Step 1: Calculate risk budget from regime
        risk_budget, regime_state = calculate_risk_budget(
            regime_result,
            self.risk_on_budget,
            self.risk_off_budget,
        )
        constraints['risk_budget'] = risk_budget
        constraints['regime_state'] = regime_state

        # Resolve effective per-group cap from explicit override or regime effective_group_cap
        effective_group_cap = max_group_weight
        if effective_group_cap is None:
            regime_cap = getattr(regime_result, "effective_group_cap", None)
            if (
                regime_cap is not None
                and not isinstance(regime_cap, bool)
                and isinstance(regime_cap, _REAL_SCALARS)
                and 0.0 < float(regime_cap) < _INF
            ):
                effective_group_cap = float(regime_cap)

        # Use configured weighting scheme when volatilities are supplied; otherwise fall back to equal
        effective_scheme = self.weighting_scheme
        if effective_scheme in ("inverse_vol", "inverse_volatility", "risk_parity") and not asset_volatilities:
            effective_scheme = "equal"

        # Step 2: Get active groups (guard non-positive max_active_groups)
        if self.max_active_groups <= 0:
            active_groups: List[str] = []
        else:
            active_groups = group_strength.active_groups[: self.max_active_groups]

        # Check if fallback is needed
        use_fallback = False
        fallback_symbols: List[str] = []

        if len(active_groups) == 0:
            fallback_config = getattr(self.config.portfolio, 'fallback', None)
            if fallback_config is not None and fallback_config.enabled:
                use_fallback = True
                fallback_symbols = fallback_config.symbols
                warnings.append(
                    f"No active groups selected - using fallback: {', '.join(fallback_symbols)}"
                )
            else:
                warnings.append("No active groups selected")

        constraints['max_active_groups'] = self.max_active_groups
        constraints['actual_active_groups'] = len(active_groups)
        constraints['fallback_enabled'] = use_fallback
        constraints['weighting_scheme'] = effective_scheme
        if effective_group_cap is not None:
            constraints['max_group_weight'] = effective_group_cap
        if max_weight is not None:
            constraints['max_weight'] = max_weight

        # Step 3: Get exception symbols
        exception_symbols: List[str] = []
        if self.allow_exception:
            exception_symbols = exceptions.get_qualified_symbols()

        constraints['allow_exception'] = self.allow_exception
        constraints['exception_count'] = len(exception_symbols)

        # Step 4: Build portfolio
        if use_fallback:
            portfolio = build_fallback_portfolio(
                fallback_symbols=fallback_symbols,
                risk_budget=risk_budget,
                regime_state=regime_state,
                as_of_date=as_of_date,
                max_weight=max_weight,
                volatilities=asset_volatilities,
                scheme=effective_scheme,
            )
        else:
            portfolio = build_portfolio_weights(
                active_groups=active_groups,
                group_rankings=group_rankings,
                exception_symbols=exception_symbols,
                risk_budget=risk_budget,
                regime_state=regime_state,
                as_of_date=as_of_date,
                max_assets_per_group=self.max_assets_per_group,
                exception_weight_multiplier=self.exception_weight_multiplier,
                max_weight=max_weight,
                max_group_weight=effective_group_cap,
                asset_volatilities=asset_volatilities,
                weighting_scheme=effective_scheme,
            )

        # Step 5: Validate
        invested_weight = sum(portfolio.weights.values())
        if not math.isfinite(invested_weight) or invested_weight > 1.0 + 1e-6 or invested_weight < -1e-9:
            warnings.append(f"Portfolio weights sum to {invested_weight:.4f} > 1.0")

        return PortfolioBuildResult(
            portfolio=portfolio,
            regime_result=regime_result,
            group_strength=group_strength,
            group_rankings=group_rankings,
            exceptions=exceptions,
            constraints_applied=constraints,
            warnings=warnings,
        )


if __name__ == "__main__":
    """Quick test of portfolio builder"""

    print("Testing Portfolio Builder")
    print("=" * 60)
    print("\n[Note: Full integration testing requires all strategy modules]")
    print("      Portfolio builder will be tested via unit tests")
    print(f"\n{'=' * 60}")
    print("[INFO] Portfolio builder module loaded successfully!")
