"""
Intra-Group Asset Ranking
==========================

Ranks assets within each active group based on residual momentum.

Key Concepts:
- Residual Momentum = Asset Return - Group Return
- Robust Z-score normalization using MAD
- Top-N selection per group

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .utils.robust_stats import robust_zscore
from .config_loader import AdaptiveRotationConfig


_ZSCORE_WINDOW = 12
_MAX_ZSCORE = 20.0
_MIN_MAD_THRESHOLD = 1e-6
_NUMERIC_DTYPES = frozenset(
    np.dtype(t)
    for t in (
        "float64",
        "float32",
        "float16",
        "int64",
        "int32",
        "int16",
        "int8",
        "uint64",
        "uint32",
        "uint16",
        "uint8",
    )
)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class AssetScore:
    """Asset ranking result within a group"""
    symbol: str
    zscore: float              # Robust Z-score of residual momentum
    residual_momentum: float   # Recent residual return
    rank: int                  # Rank within group (1=best)
    is_valid: bool = True      # Whether sufficient data exists

    # Raw metrics for debugging
    asset_return: float = 0.0
    group_return: float = 0.0
    lookback_periods: int = 0


@dataclass
class GroupRankingResult:
    """Asset ranking result for a single group"""
    group_name: str
    asset_scores: Dict[str, AssetScore]  # symbol → score
    ranked_assets: List[str]             # Assets sorted by Z-score (best first)
    top_n_assets: List[str]              # Top N assets selected
    as_of_date: pd.Timestamp

    def get_asset_score(self, symbol: str) -> Optional[AssetScore]:
        """Get score for a specific asset"""
        return self.asset_scores.get(symbol)

    def get_top_n(self, n: int) -> List[str]:
        """Get top N assets"""
        if n <= 0:
            return []
        return self.ranked_assets[:n]


# ============================================================================
# Internal Fast-Path Helpers (Zero-Copy Tail Extraction & Vectorized Math)
# ============================================================================

def _extract_tail_float64(
    series: pd.Series,
    start: int = 0,
) -> Tuple[np.ndarray, int, pd.Index]:
    """Extract tail slice as 1D float64 ndarray, full length, and Index safely."""
    mgr = getattr(series, "_mgr", None)
    if mgr is not None:
        blocks = getattr(mgr, "blocks", None)
        axes = getattr(mgr, "axes", None)
        if blocks is not None and axes is not None and len(blocks) == 1:
            vals = getattr(blocks[0], "values", None)
            if type(vals) is np.ndarray and vals.ndim == 1 and vals.dtype in _NUMERIC_DTYPES:
                sl = vals[start:]
                if sl.dtype != np.float64:
                    sl = sl.astype(np.float64, copy=False)
                return sl, vals.shape[0], axes[0]
    sl = series.iloc[start:].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    return sl, len(series), series.index


def _prepare_index_fingerprint(
    idx: pd.Index,
    start: int,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    """Build compact tail representation for fast index equality checks."""
    if isinstance(idx, pd.RangeIndex):
        n = len(idx)
        if start >= n:
            return None, (idx.start, idx.stop, idx.step)
        return None, (idx.start + start * idx.step, idx.stop, idx.step)
    if isinstance(idx, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        asi8 = idx.asi8[start:]
        if asi8.flags.c_contiguous:
            return asi8, None
        return np.ascontiguousarray(asi8), None
    return None, None


def _single_point_robust_z(arr: np.ndarray) -> float:
    """Compute robust Z-score of the trailing element matching robust_stats.robust_zscore."""
    center = float(np.median(arr))
    mad = float(np.median(np.abs(arr - center)))
    diff = float(arr[-1]) - center
    if mad < _MIN_MAD_THRESHOLD:
        z = 0.0 if abs(diff) < _MIN_MAD_THRESHOLD else 10.0 * float(np.sign(diff))
    else:
        z = diff / mad
    if z > _MAX_ZSCORE:
        return _MAX_ZSCORE
    if z < -_MAX_ZSCORE:
        return -_MAX_ZSCORE
    return z if np.isfinite(z) else 0.0


def _single_point_standard_z(arr: np.ndarray) -> float:
    """Compute standard Z-score of the trailing element with finite/zero-std protection."""
    n = len(arr)
    if n <= 1:
        return 0.0
    mean = float(arr.mean())
    std = float(np.std(arr, ddof=1))
    tol = 1e-12 * max(1.0, abs(mean))
    if std <= tol or not np.isfinite(std) or not np.isfinite(mean):
        return 0.0
    z = (float(arr[-1]) - mean) / std
    if not np.isfinite(z):
        return 0.0
    if z > _MAX_ZSCORE:
        return _MAX_ZSCORE
    if z < -_MAX_ZSCORE:
        return -_MAX_ZSCORE
    return z


def _score_pair_arrays(
    asset_vals: np.ndarray,
    group_vals: np.ndarray,
    robust: bool,
) -> Tuple[Optional[float], float, float, float, int]:
    """
    Score aligned 1D return arrays, filtering out non-finite pairs first.

    Returns:
        (zscore_or_None_if_invalid, residual_momentum, asset_return, group_return, n_valid)
    """
    res = asset_vals - group_vals
    valid = np.isfinite(res)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return None, 0.0, 0.0, 0.0, 0

    if n_valid == len(res):
        a_v = asset_vals
        g_v = group_vals
        res_v = res
    else:
        a_v = asset_vals[valid]
        g_v = group_vals[valid]
        res_v = res[valid]

    if robust:
        w = _ZSCORE_WINDOW if n_valid >= _ZSCORE_WINDOW else n_valid
        z = _single_point_robust_z(res_v[-w:])
    else:
        z = _single_point_standard_z(res_v)
    res_mom = float(np.prod(1.0 + res_v) - 1.0)
    a_cum = float(np.prod(1.0 + a_v) - 1.0)
    g_cum = float(np.prod(1.0 + g_v) - 1.0)
    return z, res_mom, a_cum, g_cum, n_valid


def _rank_group_core(
    asset_returns_dict: Dict[str, pd.Series],
    group_returns: pd.Series,
    group_name: str,
    group_members: List[str],
    as_of_date: Optional[pd.Timestamp],
    lookback_periods: int,
    top_n: int,
    robust: bool,
    a_buf: Optional[np.ndarray] = None,
    res_buf: Optional[np.ndarray] = None,
    tmp_buf: Optional[np.ndarray] = None,
    z_buf: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, AssetScore], List[str], Optional[GroupRankingResult]]:
    """Core vectorized intra-group ranking engine."""
    unique_members = group_members if len(group_members) <= 1 else list(dict.fromkeys(group_members))
    m_count = len(unique_members)
    if m_count == 0 or lookback_periods <= 0:
        scores = {
            sym: AssetScore(symbol=sym, zscore=0.0, residual_momentum=0.0, rank=999, is_valid=False)
            for sym in unique_members
        }
        return scores, [], (
            GroupRankingResult(group_name, scores, [], [], as_of_date)
            if as_of_date is not None
            else None
        )

    min_valid = lookback_periods * 0.8

    g_len = len(group_returns)
    if g_len == 0:
        scores = {
            sym: AssetScore(
                symbol=sym,
                zscore=0.0,
                residual_momentum=0.0,
                rank=999,
                is_valid=False,
                lookback_periods=0,
            )
            for sym in unique_members
        }
        return scores, [], (
            GroupRankingResult(group_name, scores, [], [], as_of_date)
            if as_of_date is not None
            else None
        )

    g_full_idx = group_returns.index
    g_idx_unique = g_full_idx.is_unique
    g_start = g_len - lookback_periods if g_len > lookback_periods else 0
    g_win, _, _ = _extract_tail_float64(group_returns, g_start)
    n_w = len(g_win)

    g_fp_ready = False
    g_tail_asi8: Optional[np.ndarray] = None
    g_tail_range: Optional[Tuple[int, int, int]] = None
    g_win_idx: Optional[pd.Index] = None
    g_win_ser: Optional[pd.Series] = None

    if a_buf is None or a_buf.shape[0] < m_count or a_buf.shape[1] < max(n_w, 1):
        cols = max(n_w, 1)
        rows = max(m_count, 1)
        a_buf = np.empty((rows, cols), dtype=np.float64)
        res_buf = np.empty((rows, cols), dtype=np.float64)
        tmp_buf = np.empty((rows, cols), dtype=np.float64)
        z_buf = np.empty((rows, min(_ZSCORE_WINDOW, cols)), dtype=np.float64)
    elif tmp_buf is None or tmp_buf.shape[0] < m_count or tmp_buf.shape[1] < max(n_w, 1):
        tmp_buf = np.empty((a_buf.shape[0], max(n_w, 1)), dtype=np.float64)
        z_buf = np.empty((a_buf.shape[0], min(_ZSCORE_WINDOW, max(n_w, 1))), dtype=np.float64)

    np_ndarray = np.ndarray
    np_float64 = np.float64
    numeric_dtypes = _NUMERIC_DTYPES
    np_subtract = np.subtract
    np_add = np.add
    np_isfinite = np.isfinite
    mul_reduce = np.multiply.reduce
    array_equal = np.array_equal

    scores: Dict[str, AssetScore] = {}
    aligned_syms: List[Optional[str]] = [None] * m_count
    aligned_rows = 0
    misaligned = None
    non_unique = None

    for sym in unique_members:
        s = asset_returns_dict.get(sym)
        if s is None:
            scores[sym] = AssetScore(
                symbol=sym,
                zscore=0.0,
                residual_momentum=0.0,
                rank=999,
                is_valid=False,
            )
            continue

        mgr = getattr(s, "_mgr", None)
        s_idx: Optional[pd.Index] = None
        slen = 0
        vals_1d: Optional[np.ndarray] = None
        if mgr is not None:
            blks = getattr(mgr, "blocks", None)
            axes = getattr(mgr, "axes", None)
            if blks is not None and axes is not None and len(blks) == 1:
                raw_vals = getattr(blks[0], "values", None)
                if type(raw_vals) is np_ndarray and raw_vals.ndim == 1 and raw_vals.dtype in numeric_dtypes:
                    vals_1d = raw_vals
                    slen = raw_vals.shape[0]
                    s_idx = axes[0]
        if vals_1d is None:
            s_idx = s.index
            slen = len(s)

        if slen == 0:
            scores[sym] = AssetScore(
                symbol=sym,
                zscore=0.0,
                residual_momentum=0.0,
                rank=999,
                is_valid=False,
                lookback_periods=0,
            )
            continue

        s_unique = (g_idx_unique and s_idx.is_unique) if (s_idx is not g_full_idx) else g_idx_unique
        if not s_unique:
            if non_unique is None:
                non_unique = []
            non_unique.append((sym, s))
            continue

        s_start = slen - lookback_periods if slen > lookback_periods else 0
        if vals_1d is not None:
            sl = vals_1d[s_start:]
            arr = sl if sl.dtype == np_float64 else sl.astype(np_float64, copy=False)
        else:
            arr = s.iloc[s_start:].to_numpy(dtype=np_float64, na_value=np.nan, copy=False)

        if s_idx is g_full_idx and slen == g_len:
            a_buf[aligned_rows, :n_w] = arr
            aligned_syms[aligned_rows] = sym
            aligned_rows += 1
            continue

        if len(arr) == n_w and type(s_idx) is type(g_full_idx) and s_idx.dtype == g_full_idx.dtype:
            if not g_fp_ready:
                g_tail_asi8, g_tail_range = _prepare_index_fingerprint(g_full_idx, g_start)
                g_fp_ready = True
            if g_tail_asi8 is not None:
                if array_equal(s_idx.asi8[s_start:], g_tail_asi8):
                    a_buf[aligned_rows, :n_w] = arr
                    aligned_syms[aligned_rows] = sym
                    aligned_rows += 1
                    continue
            elif g_tail_range is not None:
                s_tail_start = s_idx.start + s_start * s_idx.step
                if (
                    s_tail_start == g_tail_range[0]
                    and s_idx.stop == g_tail_range[1]
                    and s_idx.step == g_tail_range[2]
                ):
                    a_buf[aligned_rows, :n_w] = arr
                    aligned_syms[aligned_rows] = sym
                    aligned_rows += 1
                    continue

        if misaligned is None:
            misaligned = []
        misaligned.append((sym, arr, s_idx[s_start:]))

    valid_pairs: List[Tuple[str, float]] = []
    fast_rows = 0

    # Single 2D subtraction + single 2D isfinite check across all aligned symbols in the group.
    # By IEEE-754 arithmetic, (a - g) is finite iff both a and g are finite.
    if aligned_rows > 0 and n_w >= min_valid:
        a_sub = a_buf[:aligned_rows, :n_w]
        res_sub = res_buf[:aligned_rows, :n_w]
        np_subtract(a_sub, g_win, out=res_sub)
        fin_mask = np_isfinite(res_sub)
        if fin_mask.all():
            fast_rows = aligned_rows
        else:
            row_fin = fin_mask.all(axis=1)
            if misaligned is None:
                misaligned = []
            keep = 0
            for r_i in range(aligned_rows):
                sym = aligned_syms[r_i]
                if row_fin[r_i]:
                    if keep != r_i:
                        a_buf[keep, :n_w] = a_buf[r_i, :n_w]
                        res_buf[keep, :n_w] = res_buf[r_i, :n_w]
                        aligned_syms[keep] = sym
                    keep += 1
                else:
                    misaligned.append((sym, a_buf[r_i, :n_w].copy(), None))
            aligned_rows = keep
            fast_rows = keep
    elif aligned_rows > 0:
        a_sub = a_buf[:aligned_rows, :n_w]
        res_sub = res_buf[:aligned_rows, :n_w]
        np_subtract(a_sub, g_win, out=res_sub)
        row_counts = np_isfinite(res_sub).sum(axis=1)
        for r_i in range(aligned_rows):
            sym = aligned_syms[r_i]
            scores[sym] = AssetScore(
                symbol=sym,
                zscore=0.0,
                residual_momentum=0.0,
                rank=999,
                is_valid=False,
                lookback_periods=int(row_counts[r_i]),
            )

    if fast_rows > 0:
        a_sub = a_buf[:fast_rows, :n_w]
        res_sub = res_buf[:fast_rows, :n_w]
        tmp_sub = tmp_buf[:fast_rows, :n_w]
        w = _ZSCORE_WINDOW if n_w >= _ZSCORE_WINDOW else n_w

        if robust:
            zb = z_buf[:fast_rows, :w]
            if w == n_w:
                zb[:] = res_sub
            else:
                zb[:] = res_sub[:, -w:]
            k = w // 2
            if w & 1:
                zb.partition(k, axis=1)
                center = zb[:, k].copy()
            else:
                zb.partition((k - 1, k), axis=1)
                center = 0.5 * (zb[:, k - 1] + zb[:, k])
            np_subtract(res_sub[:, -w:] if w < n_w else res_sub, center[:, None], out=zb)
            np.abs(zb, out=zb)
            if w & 1:
                zb.partition(k, axis=1)
                mad = zb[:, k]
            else:
                zb.partition((k - 1, k), axis=1)
                mad = 0.5 * (zb[:, k - 1] + zb[:, k])

            diff = res_sub[:, -1] - center
            small = mad < _MIN_MAD_THRESHOLD
            z_arr = np.empty(fast_rows, dtype=np.float64)
            not_small = ~small
            if not_small.any():
                z_arr[not_small] = diff[not_small] / mad[not_small]
            if small.any():
                d_sm = diff[small]
                z_arr[small] = np.where(
                    np.abs(d_sm) < _MIN_MAD_THRESHOLD,
                    0.0,
                    10.0 * np.sign(d_sm),
                )
            np.clip(z_arr, -_MAX_ZSCORE, _MAX_ZSCORE, out=z_arr)
        else:
            mean = res_sub.mean(axis=1)
            std = res_sub.std(axis=1, ddof=1) if n_w > 1 else np.zeros(fast_rows, dtype=np.float64)
            tols = 1e-12 * np.maximum(1.0, np.abs(mean))
            valid_std = (std > tols) & np_isfinite(std) & np_isfinite(mean)
            z_arr = np.zeros(fast_rows, dtype=np.float64)
            if valid_std.any():
                z_arr[valid_std] = (res_sub[valid_std, -1] - mean[valid_std]) / std[valid_std]
            np.clip(z_arr, -_MAX_ZSCORE, _MAX_ZSCORE, out=z_arr)

        np_add(res_sub, 1.0, out=tmp_sub)
        res_mom_arr = mul_reduce(tmp_sub, axis=1) - 1.0
        np_add(a_sub, 1.0, out=tmp_sub)
        a_cum_arr = mul_reduce(tmp_sub, axis=1) - 1.0
        g_cum = float(mul_reduce(g_win + 1.0) - 1.0)

        for i in range(fast_rows):
            sym = aligned_syms[i]
            zv = float(z_arr[i])
            if np_isfinite(zv):
                scores[sym] = AssetScore(
                    symbol=sym,
                    zscore=zv,
                    residual_momentum=float(res_mom_arr[i]),
                    rank=0,
                    is_valid=True,
                    asset_return=float(a_cum_arr[i]),
                    group_return=g_cum,
                    lookback_periods=n_w,
                )
                valid_pairs.append((sym, zv))
            else:
                scores[sym] = AssetScore(
                    symbol=sym,
                    zscore=0.0,
                    residual_momentum=0.0,
                    rank=999,
                    is_valid=False,
                    lookback_periods=n_w,
                )

    if misaligned is not None:
        for sym, a_c, s_idx in misaligned:
            if s_idx is None:
                zv, res_mom, a_cum, g_cum_v, n_valid = _score_pair_arrays(a_c, g_win, robust)
                if zv is None or not np_isfinite(zv) or n_valid < min_valid:
                    scores[sym] = AssetScore(
                        symbol=sym,
                        zscore=0.0,
                        residual_momentum=0.0,
                        rank=999,
                        is_valid=False,
                        lookback_periods=n_valid,
                    )
                else:
                    scores[sym] = AssetScore(
                        symbol=sym,
                        zscore=zv,
                        residual_momentum=res_mom,
                        rank=0,
                        is_valid=True,
                        asset_return=a_cum,
                        group_return=g_cum_v,
                        lookback_periods=n_valid,
                    )
                    valid_pairs.append((sym, zv))
            else:
                if g_win_ser is None:
                    g_win_idx = g_full_idx[g_start:]
                    g_win_ser = pd.Series(g_win, index=g_win_idx, dtype=np.float64)
                s_ser = pd.Series(a_c, index=s_idx, dtype=np.float64)
                common = s_idx.intersection(g_win_idx)
                if len(common) == 0:
                    scores[sym] = AssetScore(
                        symbol=sym,
                        zscore=0.0,
                        residual_momentum=0.0,
                        rank=999,
                        is_valid=False,
                        lookback_periods=0,
                    )
                    continue
                a_al = s_ser.loc[common].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
                g_al = g_win_ser.loc[common].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
                res_al = a_al - g_al
                n_common_valid = int(np_isfinite(res_al).sum())
                if n_common_valid < min_valid or n_common_valid == 0:
                    scores[sym] = AssetScore(
                        symbol=sym,
                        zscore=0.0,
                        residual_momentum=0.0,
                        rank=999,
                        is_valid=False,
                        lookback_periods=n_common_valid,
                    )
                    continue
                zv, res_mom, a_cum, g_cum_v, n_valid = _score_pair_arrays(a_al, g_al, robust)
                if zv is None or not np_isfinite(zv) or n_valid < min_valid:
                    scores[sym] = AssetScore(
                        symbol=sym,
                        zscore=0.0,
                        residual_momentum=0.0,
                        rank=999,
                        is_valid=False,
                        lookback_periods=n_valid,
                    )
                else:
                    scores[sym] = AssetScore(
                        symbol=sym,
                        zscore=zv,
                        residual_momentum=res_mom,
                        rank=0,
                        is_valid=True,
                        asset_return=a_cum,
                        group_return=g_cum_v,
                        lookback_periods=n_valid,
                    )
                    valid_pairs.append((sym, zv))

    if non_unique is not None:
        g_clean_full = (
            group_returns
            if g_idx_unique
            else group_returns[~g_full_idx.duplicated(keep="last")]
        )
        g_win_ser = g_clean_full.tail(lookback_periods)
        for sym, s in non_unique:
            s_idx = s.index
            if s_idx.is_unique:
                s_start = len(s) - lookback_periods if len(s) > lookback_periods else 0
                s_ser = s.iloc[s_start:]
            else:
                s_ser = s[~s_idx.duplicated(keep="last")].tail(lookback_periods)
            common = s_ser.index.intersection(g_win_ser.index)
            if len(common) == 0:
                scores[sym] = AssetScore(
                    symbol=sym,
                    zscore=0.0,
                    residual_momentum=0.0,
                    rank=999,
                    is_valid=False,
                    lookback_periods=0,
                )
                continue
            a_al = s_ser.loc[common].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            g_al = g_win_ser.loc[common].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            res_al = a_al - g_al
            n_common_valid = int(np_isfinite(res_al).sum())
            if n_common_valid < min_valid or n_common_valid == 0:
                scores[sym] = AssetScore(
                    symbol=sym,
                    zscore=0.0,
                    residual_momentum=0.0,
                    rank=999,
                    is_valid=False,
                    lookback_periods=n_common_valid,
                )
                continue
            zv, res_mom, a_cum, g_cum_v, n_valid = _score_pair_arrays(a_al, g_al, robust)
            if zv is None or not np_isfinite(zv) or n_valid < min_valid:
                scores[sym] = AssetScore(
                    symbol=sym,
                    zscore=0.0,
                    residual_momentum=0.0,
                    rank=999,
                    is_valid=False,
                    lookback_periods=n_valid,
                )
            else:
                scores[sym] = AssetScore(
                    symbol=sym,
                    zscore=zv,
                    residual_momentum=res_mom,
                    rank=0,
                    is_valid=True,
                    asset_return=a_cum,
                    group_return=g_cum_v,
                    lookback_periods=n_valid,
                )
                valid_pairs.append((sym, zv))

    if not valid_pairs:
        return scores, [], (
            GroupRankingResult(group_name, scores, [], [], as_of_date)
            if as_of_date is not None
            else None
        )

    valid_pairs.sort(key=lambda x: x[1], reverse=True)
    ranked: List[str] = []
    for rank, (sym, _) in enumerate(valid_pairs, start=1):
        scores[sym].rank = rank
        ranked.append(sym)

    result = (
        GroupRankingResult(
            group_name=group_name,
            asset_scores=scores,
            ranked_assets=ranked,
            top_n_assets=ranked[: max(0, top_n)],
            as_of_date=as_of_date,
        )
        if as_of_date is not None
        else None
    )
    return scores, ranked, result


# ============================================================================
# Residual Momentum Computation
# ============================================================================

def compute_residual_returns(
    asset_returns: pd.Series,
    group_returns: pd.Series,
) -> pd.Series:
    """
    Compute residual returns (asset - group)

    Args:
        asset_returns: Asset return series
        group_returns: Group return series

    Returns:
        Series of residual returns

    Note:
        Returns are aligned by index. Missing dates are handled by
        using only common dates. Duplicate timestamps are deduplicated
        keeping the latest entry.
    """
    if len(asset_returns) == 0 or len(group_returns) == 0:
        return pd.Series(dtype=float)

    a_idx = asset_returns.index
    g_idx = group_returns.index
    if a_idx.is_unique and g_idx.is_unique:
        if a_idx.equals(g_idx):
            return asset_returns - group_returns
        common_dates = a_idx.intersection(g_idx)
        if len(common_dates) == 0:
            return pd.Series(dtype=float)
        return asset_returns.loc[common_dates] - group_returns.loc[common_dates]

    a_clean = asset_returns[~a_idx.duplicated(keep="last")]
    g_clean = group_returns[~g_idx.duplicated(keep="last")]
    common_dates = a_clean.index.intersection(g_clean.index)
    if len(common_dates) == 0:
        return pd.Series(dtype=float)
    return a_clean.loc[common_dates] - g_clean.loc[common_dates]


def compute_residual_momentum(
    asset_returns: pd.Series,
    group_returns: pd.Series,
    lookback_periods: Optional[int] = None,
) -> float:
    """
    Compute recent residual momentum (cumulative residual return)

    Args:
        asset_returns: Asset return series
        group_returns: Group return series
        lookback_periods: Lookback window (if None, use all data)

    Returns:
        Cumulative residual return over lookback period

    Examples:
        >>> asset_ret = pd.Series([0.01, 0.02, 0.015])
        >>> group_ret = pd.Series([0.008, 0.015, 0.012])
        >>> momentum = compute_residual_momentum(asset_ret, group_ret)
        >>> print(f"Residual momentum: {momentum:.4f}")
    """
    if lookback_periods is not None and lookback_periods <= 0:
        return 0.0

    residual = compute_residual_returns(asset_returns, group_returns)
    if len(residual) == 0:
        return 0.0

    if lookback_periods is not None:
        residual = residual.tail(lookback_periods)

    vals = residual.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    valid = vals[np.isfinite(vals)]
    if len(valid) == 0:
        return 0.0

    cum_residual = float(np.prod(1.0 + valid) - 1.0)
    return cum_residual if np.isfinite(cum_residual) else 0.0


# ============================================================================
# Asset Ranking
# ============================================================================

def compute_asset_score(
    asset_returns: pd.Series,
    group_returns: pd.Series,
    symbol: str,
    lookback_periods: int,
    robust: bool = True,
) -> AssetScore:
    """
    Compute ranking score for a single asset

    Args:
        asset_returns: Asset return series
        group_returns: Group return series
        symbol: Asset symbol
        lookback_periods: Lookback window
        robust: Whether to use robust Z-score

    Returns:
        AssetScore object

    Examples:
        >>> score = compute_asset_score(
        ...     asset_returns=aapl_returns,
        ...     group_returns=tech_group_returns,
        ...     symbol="AAPL",
        ...     lookback_periods=12
        ... )
        >>> print(f"AAPL Z-score: {score.zscore:.2f}")
    """
    a_len = len(asset_returns)
    g_len = len(group_returns)
    if lookback_periods <= 0 or a_len == 0 or g_len == 0:
        return AssetScore(
            symbol=symbol,
            zscore=0.0,
            residual_momentum=0.0,
            rank=999,
            is_valid=False,
            lookback_periods=0,
        )

    a_idx = asset_returns.index
    g_idx = group_returns.index
    a_start = a_len - lookback_periods if a_len > lookback_periods else 0
    g_start = g_len - lookback_periods if g_len > lookback_periods else 0

    a_unique = a_idx.is_unique
    g_unique = g_idx.is_unique
    if a_unique and g_unique and (
        (a_idx is g_idx and a_len == g_len) or a_idx[a_start:].equals(g_idx[g_start:])
    ):
        a_aligned, _, _ = _extract_tail_float64(asset_returns, a_start)
        g_aligned, _, _ = _extract_tail_float64(group_returns, g_start)
    else:
        a_ser = (
            asset_returns.iloc[a_start:]
            if a_unique
            else asset_returns[~a_idx.duplicated(keep="last")].tail(lookback_periods)
        )
        g_ser = (
            group_returns.iloc[g_start:]
            if g_unique
            else group_returns[~g_idx.duplicated(keep="last")].tail(lookback_periods)
        )
        common_dates = a_ser.index.intersection(g_ser.index)
        if len(common_dates) == 0:
            return AssetScore(
                symbol=symbol,
                zscore=0.0,
                residual_momentum=0.0,
                rank=999,
                is_valid=False,
                lookback_periods=0,
            )
        a_aligned = a_ser.loc[common_dates].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        g_aligned = g_ser.loc[common_dates].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)

    res = a_aligned - g_aligned
    n_valid = int(np.isfinite(res).sum())
    if n_valid < lookback_periods * 0.8 or n_valid == 0:
        return AssetScore(
            symbol=symbol,
            zscore=0.0,
            residual_momentum=0.0,
            rank=999,
            is_valid=False,
            lookback_periods=n_valid,
        )

    zv, res_mom, a_cum, g_cum, n_valid = _score_pair_arrays(a_aligned, g_aligned, robust)
    if zv is None or not np.isfinite(zv):
        return AssetScore(
            symbol=symbol,
            zscore=0.0,
            residual_momentum=0.0,
            rank=999,
            is_valid=False,
            lookback_periods=n_valid,
        )

    return AssetScore(
        symbol=symbol,
        zscore=zv,
        residual_momentum=res_mom,
        rank=0,
        is_valid=True,
        asset_return=a_cum,
        group_return=g_cum,
        lookback_periods=n_valid,
    )


def rank_assets_in_group(
    asset_returns_dict: Dict[str, pd.Series],
    group_returns: pd.Series,
    group_members: List[str],
    lookback_periods: int,
    top_n: int = 3,
    robust: bool = True,
) -> Tuple[Dict[str, AssetScore], List[str]]:
    """
    Rank all assets in a group

    Args:
        asset_returns_dict: Dict mapping symbol → return series
        group_returns: Group return series
        group_members: List of symbols in this group
        lookback_periods: Lookback window
        top_n: Number of assets to select
        robust: Whether to use robust Z-score

    Returns:
        Tuple of (scores_dict, ranked_symbols)

    Examples:
        >>> scores, ranked = rank_assets_in_group(
        ...     returns_dict,
        ...     tech_returns,
        ...     ["AAPL", "MSFT", "NVDA"],
        ...     lookback_periods=12,
        ...     top_n=2
        ... )
        >>> print(f"Top 2: {ranked[:2]}")
    """
    scores, ranked, _ = _rank_group_core(
        asset_returns_dict=asset_returns_dict,
        group_returns=group_returns,
        group_name="",
        group_members=group_members,
        as_of_date=None,
        lookback_periods=lookback_periods,
        top_n=top_n,
        robust=robust,
    )
    return scores, ranked


# ============================================================================
# High-Level API
# ============================================================================

class IntraGroupRanker:
    """
    Ranks assets within groups based on residual momentum

    Examples:
        >>> ranker = IntraGroupRanker(lookback_weeks=12)
        >>>
        >>> result = ranker.rank_group(
        ...     asset_returns_dict=returns_dict,
        ...     group_returns=tech_returns,
        ...     group_name="group_a_growth_tech",
        ...     group_members=["AAPL", "MSFT", "NVDA"],
        ...     as_of_date=pd.Timestamp("2024-02-01"),
        ...     top_n=2
        ... )
        >>>
        >>> print(f"Top 2 assets: {result.top_n_assets}")
    """

    def __init__(
        self,
        lookback_weeks: int = 12,
        robust: bool = True,
    ):
        """
        Initialize ranker

        Args:
            lookback_weeks: Lookback window for Z-score
            robust: Whether to use robust Z-score (MAD-based)
        """
        self.lookback_weeks = lookback_weeks
        self.robust = robust

    def rank_group(
        self,
        asset_returns_dict: Dict[str, pd.Series],
        group_returns: pd.Series,
        group_name: str,
        group_members: List[str],
        as_of_date: pd.Timestamp,
        top_n: int = 3,
    ) -> GroupRankingResult:
        """
        Rank assets within a single group

        Args:
            asset_returns_dict: Dict mapping symbol → return series
            group_returns: Group return series
            group_name: Name of the group
            group_members: List of symbols in this group
            as_of_date: Current decision date
            top_n: Number of assets to select

        Returns:
            GroupRankingResult object
        """
        _, _, result = _rank_group_core(
            asset_returns_dict=asset_returns_dict,
            group_returns=group_returns,
            group_name=group_name,
            group_members=group_members,
            as_of_date=as_of_date,
            lookback_periods=self.lookback_weeks,
            top_n=top_n,
            robust=self.robust,
        )
        return result

    def rank_multiple_groups(
        self,
        asset_returns_dict: Dict[str, pd.Series],
        group_returns_dict: Dict[str, pd.Series],
        group_members_dict: Dict[str, List[str]],
        active_groups: List[str],
        as_of_date: pd.Timestamp,
        top_n: int = 3,
    ) -> Dict[str, GroupRankingResult]:
        """
        Rank assets in multiple groups

        Args:
            asset_returns_dict: Dict mapping symbol → return series
            group_returns_dict: Dict mapping group_name → return series
            group_members_dict: Dict mapping group_name → list of symbols
            active_groups: List of groups to rank
            as_of_date: Current decision date
            top_n: Number of assets to select per group

        Returns:
            Dict mapping group_name → GroupRankingResult

        Examples:
            >>> results = ranker.rank_multiple_groups(
            ...     asset_returns_dict=returns,
            ...     group_returns_dict=group_rets,
            ...     group_members_dict=config.get_group_symbols(),
            ...     active_groups=["group_a", "group_b"],
            ...     as_of_date=date,
            ...     top_n=2
            ... )
        """
        if not active_groups:
            return {}

        if self.lookback_weeks <= 0:
            results: Dict[str, GroupRankingResult] = {}
            for gn in active_groups:
                if gn in group_returns_dict and gn in group_members_dict:
                    unique_members = list(dict.fromkeys(group_members_dict[gn]))
                    scores = {
                        sym: AssetScore(
                            symbol=sym,
                            zscore=0.0,
                            residual_momentum=0.0,
                            rank=999,
                            is_valid=False,
                        )
                        for sym in unique_members
                    }
                    results[gn] = GroupRankingResult(gn, scores, [], [], as_of_date)
            return results

        max_group_size = 0
        for gn in active_groups:
            if gn in group_returns_dict and gn in group_members_dict:
                size = len(group_members_dict[gn])
                if size > max_group_size:
                    max_group_size = size

        rows = max(max_group_size, 1)
        cols = max(self.lookback_weeks, 1)
        a_buf = np.empty((rows, cols), dtype=np.float64)
        res_buf = np.empty((rows, cols), dtype=np.float64)
        tmp_buf = np.empty((rows, cols), dtype=np.float64)
        z_buf = np.empty((rows, min(_ZSCORE_WINDOW, cols)), dtype=np.float64)

        results: Dict[str, GroupRankingResult] = {}
        for group_name in active_groups:
            if group_name not in group_returns_dict or group_name not in group_members_dict:
                continue

            _, _, result = _rank_group_core(
                asset_returns_dict=asset_returns_dict,
                group_returns=group_returns_dict[group_name],
                group_name=group_name,
                group_members=group_members_dict[group_name],
                as_of_date=as_of_date,
                lookback_periods=self.lookback_weeks,
                top_n=top_n,
                robust=self.robust,
                a_buf=a_buf,
                res_buf=res_buf,
                tmp_buf=tmp_buf,
                z_buf=z_buf,
            )
            results[group_name] = result

        return results


if __name__ == "__main__":
    """Quick test of intra-group ranking"""

    print("Testing Intra-Group Ranking")
    print("=" * 60)

    # Create sample data
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="W-FRI")

    np.random.seed(42)

    # Strong performer
    aapl_returns = pd.Series(
        np.random.randn(len(dates)) * 0.02 + 0.003,  # 0.3% mean
        index=dates
    )

    # Moderate performer
    msft_returns = pd.Series(
        np.random.randn(len(dates)) * 0.02 + 0.002,  # 0.2% mean
        index=dates
    )

    # Weak performer
    nvda_returns = pd.Series(
        np.random.randn(len(dates)) * 0.02 + 0.001,  # 0.1% mean
        index=dates
    )

    # Group average
    group_returns = pd.Series(
        (aapl_returns + msft_returns + nvda_returns) / 3,
        index=dates
    )

    # Create returns dict
    returns_dict = {
        "AAPL": aapl_returns,
        "MSFT": msft_returns,
        "NVDA": nvda_returns,
    }

    # Test ranking
    ranker = IntraGroupRanker(lookback_weeks=12)

    test_date = pd.Timestamp("2024-06-30")

    # Get data as of date
    returns_as_of = {
        sym: series[series.index <= test_date]
        for sym, series in returns_dict.items()
    }
    group_ret_as_of = group_returns[group_returns.index <= test_date]

    result = ranker.rank_group(
        asset_returns_dict=returns_as_of,
        group_returns=group_ret_as_of,
        group_name="test_tech",
        group_members=["AAPL", "MSFT", "NVDA"],
        as_of_date=test_date,
        top_n=2,
    )

    print(f"\n[Test Date: {test_date.date()}]")
    print(f"\nAsset Rankings:")
    for symbol in result.ranked_assets:
        score = result.asset_scores[symbol]
        print(f"  {score.rank}. {symbol}")
        print(f"     Z-score: {score.zscore:.3f}")
        print(f"     Residual Momentum: {score.residual_momentum:.2%}")
        print(f"     Asset Return: {score.asset_return:.2%}")
        print(f"     Group Return: {score.group_return:.2%}")

    print(f"\nTop {len(result.top_n_assets)} Selected:")
    for sym in result.top_n_assets:
        print(f"  - {sym}")

    print(f"\n{'='*60}")
    print("[PASS] Intra-group ranking test complete!")
