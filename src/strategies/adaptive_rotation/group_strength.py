"""
Group Strength Computation
===========================

Computes strength metrics for asset groups to determine which groups
should be activated in the portfolio.

Key Metrics:
- Excess return vs benchmark (QQQ)
- Robust Information Ratio (using MAD)
- Group ranking

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .utils.robust_stats import compute_information_ratio
from .config_loader import AdaptiveRotationConfig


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
class GroupStrengthMetrics:
    """Strength metrics for a single group"""
    group_name: str
    excess_return: float  # vs benchmark
    information_ratio: float  # robust IR
    is_valid: bool  # Whether sufficient data exists
    rank: Optional[int] = None  # Rank among all groups (1=strongest)

    # Raw metrics for debugging
    group_return: float = 0.0
    benchmark_return: float = 0.0
    lookback_periods: int = 0


@dataclass
class GroupStrengthResult:
    """Complete group strength analysis result"""
    groups: Dict[str, GroupStrengthMetrics]  # group_name → metrics
    ranked_groups: List[str]  # Groups sorted by strength (strongest first)
    active_groups: List[str]  # Top N groups to activate
    as_of_date: pd.Timestamp
    benchmark_symbol: str

    def get_group_metrics(self, group_name: str) -> Optional[GroupStrengthMetrics]:
        """Get metrics for a specific group"""
        return self.groups.get(group_name)

    def get_top_n_groups(self, n: int) -> List[str]:
        """Get top N strongest groups"""
        if n <= 0:
            return []
        return self.ranked_groups[:n]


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


def _pct_returns_1d(prices_arr: np.ndarray) -> np.ndarray:
    """Compute 1D simple period returns with fill_method=None and non-finite -> NaN."""
    if len(prices_arr) < 2:
        return np.empty(0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = prices_arr[1:] / prices_arr[:-1] - 1.0
    if not np.isfinite(ret).all():
        ret = np.where(np.isfinite(ret), ret, np.nan)
    return ret


def _batched_median_rows(mat: np.ndarray) -> np.ndarray:
    """Compute exact row-wise medians on a 2D finite float64 array via np.partition."""
    n = mat.shape[1]
    k = n // 2
    if n & 1:
        return np.partition(mat, k, axis=1)[:, k]
    part = np.partition(mat, (k - 1, k), axis=1)
    return 0.5 * (part[:, k - 1] + part[:, k])


def _compute_ir_1d(
    ex_v: np.ndarray,
    n_valid: int,
    robust: bool,
) -> float:
    """Compute Information Ratio matching robust_stats.compute_information_ratio."""
    mean_ex = float(ex_v.mean())
    if not np.isfinite(mean_ex):
        return 0.0

    if robust:
        med = float(np.median(ex_v))
        mad = float(np.median(np.abs(ex_v - med)))
        if mad != 0.0 and np.isfinite(mad):
            variability = mad
        else:
            variability = float(np.std(ex_v, ddof=1)) if n_valid > 1 else np.nan
    else:
        variability = float(np.std(ex_v, ddof=1)) if n_valid > 1 else np.nan

    if variability == 0.0 or not np.isfinite(variability):
        return 0.0

    ir_val = mean_ex / variability
    return float(ir_val) if np.isfinite(ir_val) else 0.0


def _compute_benchmark_tail(
    benchmark_series: pd.Series,
    lookback_periods: Optional[int],
) -> Tuple[np.ndarray, int, pd.Index, int, Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    """Extract benchmark tail returns over `lookback_periods` return bars."""
    if lookback_periods is not None and lookback_periods <= 0:
        return np.empty(0, dtype=np.float64), len(benchmark_series), benchmark_series.index, 0, None, None

    b_idx = benchmark_series.index
    if not b_idx.is_unique:
        benchmark_series = benchmark_series[~b_idx.duplicated(keep="last")]

    b_len = len(benchmark_series)
    if b_len < 2:
        return np.empty(0, dtype=np.float64), b_len, benchmark_series.index, 0, None, None

    if lookback_periods is not None:
        b_take = lookback_periods + 1
        b_start = b_len - b_take if b_len > b_take else 0
    else:
        b_start = 0

    b_arr, _, b_full_idx = _extract_tail_float64(benchmark_series, b_start)
    bench_ret = _pct_returns_1d(b_arr)
    if lookback_periods is not None and len(bench_ret) > lookback_periods:
        bench_ret = bench_ret[-lookback_periods:]
        b_trim = b_len - lookback_periods
    else:
        b_trim = b_start + 1

    b_tail_asi8, b_tail_range = _prepare_index_fingerprint(b_full_idx, b_trim)
    return bench_ret, b_len, b_full_idx, b_trim, b_tail_asi8, b_tail_range


def _evaluate_group_from_arrays(
    prices: Dict[str, pd.Series],
    group_name: str,
    group_symbols: List[str],
    bench_ret: np.ndarray,
    b_len: int,
    b_full_idx: pd.Index,
    b_trim: int,
    b_tail_asi8: Optional[np.ndarray],
    b_tail_range: Optional[Tuple[int, int, int]],
    lookback_periods: Optional[int],
    min_valid: float,
    robust: bool,
    prices_buf: np.ndarray,
    scratch: np.ndarray,
    bench_ret_idx_holder: List[Optional[pd.Index]],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int, GroupStrengthMetrics]:
    """
    Compute excess-return rows for a single group using pre-allocated buffers.

    Returns:
        If the group is aligned, complete (all finite), and eligible for cross-group
        batched statistics, returns (ex_v, g_v, b_v, n_valid, placeholder_invalid_metrics=None).
        Otherwise returns (None, None, None, n_valid, metrics).
    """
    n_b = len(bench_ret)
    b_take = (n_b + 1) if lookback_periods is not None else b_len

    np_ndarray = np.ndarray
    np_float64 = np.float64
    numeric_dtypes = _NUMERIC_DTYPES
    np_divide = np.divide
    np_isfinite = np.isfinite
    array_equal = np.array_equal
    errstate = np.errstate

    unique_symbols = group_symbols if len(group_symbols) <= 1 else list(dict.fromkeys(group_symbols))
    b_idx_unique = b_full_idx.is_unique

    row_idx = 0
    fallback_items = None
    for sym in unique_symbols:
        s = prices.get(sym)
        if s is None:
            continue
        mgr = getattr(s, "_mgr", None)
        s_idx: Optional[pd.Index] = None
        slen = 0
        vals_1d: Optional[np.ndarray] = None
        if mgr is not None:
            blocks = getattr(mgr, "blocks", None)
            axes = getattr(mgr, "axes", None)
            if blocks is not None and axes is not None and len(blocks) == 1:
                raw_vals = getattr(blocks[0], "values", None)
                if type(raw_vals) is np_ndarray and raw_vals.ndim == 1 and raw_vals.dtype in numeric_dtypes:
                    vals_1d = raw_vals
                    slen = raw_vals.shape[0]
                    s_idx = axes[0]
        if vals_1d is None:
            s_idx = s.index
            slen = len(s)

        if slen < 2:
            continue
        if s_idx is b_full_idx:
            if not b_idx_unique:
                s = s[~s_idx.duplicated(keep="last")]
                s_idx = s.index
                slen = len(s)
                vals_1d = None
                if slen < 2:
                    continue
        elif not s_idx.is_unique:
            s = s[~s_idx.duplicated(keep="last")]
            s_idx = s.index
            slen = len(s)
            vals_1d = None
            if slen < 2:
                continue

        if lookback_periods is not None:
            s_start = slen - b_take if slen > b_take else 0
        else:
            s_start = 0

        if vals_1d is not None:
            sl = vals_1d[s_start:]
            arr = sl if sl.dtype == np_float64 else sl.astype(np_float64, copy=False)
        else:
            arr = s.iloc[s_start:].to_numpy(dtype=np_float64, na_value=np.nan, copy=False)

        aligned = False
        if s_idx is b_full_idx and slen == b_len:
            aligned = True
        elif type(s_idx) is type(b_full_idx) and s_idx.dtype == b_full_idx.dtype:
            if slen >= n_b + 1:
                if b_tail_asi8 is not None:
                    aligned = bool(array_equal(s_idx.asi8[slen - n_b:], b_tail_asi8))
                elif b_tail_range is not None:
                    s_tail_start = s_idx.start + (slen - n_b) * s_idx.step
                    aligned = (
                        s_tail_start == b_tail_range[0]
                        and s_idx.stop == b_tail_range[1]
                        and s_idx.step == b_tail_range[2]
                    )

        if aligned and len(arr) == n_b + 1:
            prices_buf[row_idx] = arr
            row_idx += 1
        else:
            r = _pct_returns_1d(arr)
            if bench_ret_idx_holder[0] is None:
                bench_ret_idx_holder[0] = b_full_idx[b_trim:]
            if fallback_items is None:
                fallback_items = []
            fallback_items.append((r, s_idx[s_start + 1:]))

    if row_idx == 0 and fallback_items is None:
        return None, None, None, 0, GroupStrengthMetrics(
            group_name=group_name,
            excess_return=0.0,
            information_ratio=0.0,
            is_valid=False,
            lookback_periods=0,
        )

    if fallback_items is None and row_idx > 0:
        p_sub = prices_buf[:row_idx]
        sub = scratch[:row_idx, :n_b]
        with errstate(divide="ignore", invalid="ignore"):
            np_divide(p_sub[:, 1:], p_sub[:, :-1], out=sub)
        sub -= 1.0
        sub -= bench_ret

        if np_isfinite(sub).all():
            ex_v = sub.mean(axis=0)
            if n_b == 0 or n_b < min_valid:
                return None, None, None, n_b, GroupStrengthMetrics(
                    group_name=group_name,
                    excess_return=0.0,
                    information_ratio=0.0,
                    is_valid=False,
                    lookback_periods=n_b,
                )
            # Defer stats to caller for cross-group vectorized batching
            return ex_v, ex_v + bench_ret, bench_ret, n_b, None

        if row_idx == 1:
            excess = sub[0]
            valid_mask = np_isfinite(excess)
        else:
            valid_counts = np_isfinite(sub).sum(axis=0)
            valid_mask = valid_counts > 0
            excess = np.full(n_b, np.nan, dtype=np.float64)
            if valid_mask.any():
                totals = np.where(np_isfinite(sub[:, valid_mask]), sub[:, valid_mask], 0.0).sum(axis=0)
                excess[valid_mask] = totals / valid_counts[valid_mask]
        n_valid = int(valid_mask.sum())
        if n_valid == 0 or n_valid < min_valid:
            return None, None, None, n_valid, GroupStrengthMetrics(
                group_name=group_name,
                excess_return=0.0,
                information_ratio=0.0,
                is_valid=False,
                lookback_periods=n_valid,
            )
        ex_v = excess[valid_mask]
        b_v = bench_ret[valid_mask]
        g_v = ex_v + b_v
    else:
        if bench_ret_idx_holder[0] is None:
            bench_ret_idx_holder[0] = b_full_idx[b_trim:]
        bench_ret_idx = bench_ret_idx_holder[0]
        if row_idx > 0:
            p_sub = prices_buf[:row_idx]
            sub = scratch[:row_idx, :n_b]
            with errstate(divide="ignore", invalid="ignore"):
                np_divide(p_sub[:, 1:], p_sub[:, :-1], out=sub)
            sub -= 1.0
            if not np_isfinite(sub).all():
                sub[~np_isfinite(sub)] = np.nan
            aligned_items = [(sub[i], bench_ret_idx) for i in range(row_idx)]
        else:
            aligned_items = []
        all_items = aligned_items + fallback_items
        if len(all_items) == 1:
            g_ser = pd.Series(all_items[0][0], index=all_items[0][1], dtype=np.float64)
        else:
            g_ser = pd.DataFrame(
                {i: pd.Series(r, index=ix, dtype=np.float64) for i, (r, ix) in enumerate(all_items)}
            ).mean(axis=1)
        if lookback_periods is not None:
            g_ser = g_ser.tail(lookback_periods)
        if (lookback_periods is not None and len(g_ser) < lookback_periods) or g_ser.isna().all():
            return None, None, None, len(g_ser), GroupStrengthMetrics(
                group_name=group_name,
                excess_return=0.0,
                information_ratio=0.0,
                is_valid=False,
                lookback_periods=len(g_ser),
            )
        b_ser = pd.Series(bench_ret, index=bench_ret_idx, dtype=np.float64)
        common = g_ser.index.intersection(b_ser.index)
        if len(common) == 0:
            return None, None, None, 0, GroupStrengthMetrics(
                group_name=group_name,
                excess_return=0.0,
                information_ratio=0.0,
                is_valid=False,
                lookback_periods=0,
            )
        g_c = g_ser.loc[common].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        b_c = b_ser.loc[common].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        ex_c = g_c - b_c
        valid_mask = np_isfinite(ex_c)
        n_valid = int(valid_mask.sum())
        if n_valid == 0 or n_valid < min_valid:
            return None, None, None, n_valid, GroupStrengthMetrics(
                group_name=group_name,
                excess_return=0.0,
                information_ratio=0.0,
                is_valid=False,
                lookback_periods=n_valid,
            )
        g_v = g_c[valid_mask]
        b_v = b_c[valid_mask]
        ex_v = ex_c[valid_mask]

    ir = _compute_ir_1d(ex_v, n_valid, robust)
    g_cum = float(np.prod(1.0 + g_v) - 1.0)
    b_cum = float(np.prod(1.0 + b_v) - 1.0)
    return None, None, None, n_valid, GroupStrengthMetrics(
        group_name=group_name,
        excess_return=g_cum - b_cum,
        information_ratio=ir,
        is_valid=True,
        group_return=g_cum,
        benchmark_return=b_cum,
        lookback_periods=n_valid,
    )


# ============================================================================
# Group Return Computation
# ============================================================================

def compute_group_returns(
    prices: Dict[str, pd.Series],
    group_symbols: List[str],
    lookback_periods: Optional[int] = None,
) -> pd.Series:
    """
    Compute equal-weighted group returns

    Args:
        prices: Dict mapping symbol → price series
        group_symbols: List of symbols in this group
        lookback_periods: Optional lookback window (in return periods)

    Returns:
        Series of group returns

    Note:
        Returns are computed as simple average of constituent returns.
        When `lookback_periods` is specified, returns cover the trailing
        `lookback_periods` return intervals (requiring `lookback_periods + 1`
        price bars), matching `compute_group_returns(prices, group_symbols).tail(lookback_periods)`.
        Missing data is handled by computing returns only from available symbols.
    """
    if lookback_periods is not None and lookback_periods <= 0:
        return pd.Series(dtype=float)

    unique_symbols = group_symbols if len(group_symbols) <= 1 else list(dict.fromkeys(group_symbols))
    present = [prices[sym] for sym in unique_symbols if sym in prices]
    if not present:
        return pd.Series(dtype=float)

    # Fast path when all series share the same unique index
    first = present[0]
    ref_len = len(first)
    ref_idx = first.index
    all_same_idx = ref_len >= 2 and ref_idx.is_unique
    present_meta = [(first, ref_len, ref_idx)]

    if all_same_idx:
        ref_is_dt = isinstance(ref_idx, (pd.DatetimeIndex, pd.TimedeltaIndex))
        for s in present[1:]:
            slen = len(s)
            s_idx = s.index
            if slen != ref_len or not s_idx.is_unique:
                all_same_idx = False
                break
            if s_idx is not ref_idx:
                if not (
                    ref_is_dt
                    and type(s_idx) is type(ref_idx)
                    and s_idx.dtype == ref_idx.dtype
                    and np.array_equal(s_idx.asi8, ref_idx.asi8)
                ):
                    if not s_idx.equals(ref_idx):
                        all_same_idx = False
                        break
            present_meta.append((s, slen, s_idx))

    if all_same_idx:
        if lookback_periods is not None:
            take = lookback_periods + 1
            start = ref_len - take if ref_len > take else 0
        else:
            start = 0
        n_ret = (ref_len - start) - 1
        n_syms = len(present_meta)
        if n_ret <= 0:
            return pd.Series(dtype=float)

        p_mat = np.empty((n_syms, n_ret + 1), dtype=np.float64)
        for i, (s, _, _) in enumerate(present_meta):
            arr, _, _ = _extract_tail_float64(s, start)
            p_mat[i] = arr

        ret_mat = np.empty((n_syms, n_ret), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.divide(p_mat[:, 1:], p_mat[:, :-1], out=ret_mat)
        ret_mat -= 1.0
        if not np.isfinite(ret_mat).all():
            ret_mat[~np.isfinite(ret_mat)] = np.nan

        if np.isfinite(ret_mat).all():
            group_ret = ret_mat.mean(axis=0)
        else:
            valid_counts = np.isfinite(ret_mat).sum(axis=0)
            totals = np.where(np.isfinite(ret_mat), ret_mat, 0.0).sum(axis=0)
            group_ret = np.full(n_ret, np.nan, dtype=np.float64)
            has_valid = valid_counts > 0
            group_ret[has_valid] = totals[has_valid] / valid_counts[has_valid]

        return pd.Series(group_ret, index=ref_idx[start + 1:], dtype=np.float64)

    # General path: mixed or non-unique indices (deduplicate, compute pct_change, drop leading bar)
    returns_dict = {}
    for sym in unique_symbols:
        if sym not in prices:
            continue
        series = prices[sym]
        if not series.index.is_unique:
            series = series[~series.index.duplicated(keep="last")]
        if len(series) < 2:
            continue
        if lookback_periods is not None:
            sub = series.iloc[-(lookback_periods + 1):]
            ret = sub.pct_change(fill_method=None).iloc[1:]
        else:
            ret = series.pct_change(fill_method=None).iloc[1:]
        if len(ret) > 0:
            ret_np = ret.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            if not np.isfinite(ret_np).all():
                ret_np = np.where(np.isfinite(ret_np), ret_np, np.nan)
            returns_dict[sym] = pd.Series(ret_np, index=ret.index, dtype=np.float64)
        else:
            returns_dict[sym] = pd.Series(dtype=np.float64)

    if not returns_dict:
        return pd.Series(dtype=float)

    returns_df = pd.DataFrame(returns_dict)
    group_returns = returns_df.mean(axis=1)
    if lookback_periods is not None:
        group_returns = group_returns.tail(lookback_periods)

    return group_returns


def compute_excess_returns(
    group_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> pd.Series:
    """
    Compute excess returns vs benchmark

    Args:
        group_returns: Group return series
        benchmark_returns: Benchmark return series

    Returns:
        Series of excess returns (group - benchmark)

    Note:
        Returns are aligned by index. If dates don't match exactly,
        only common dates are used.
    """
    if len(group_returns) == 0 or len(benchmark_returns) == 0:
        return pd.Series(dtype=float)

    g_idx = group_returns.index
    b_idx = benchmark_returns.index
    if g_idx.is_unique and b_idx.is_unique:
        if g_idx.equals(b_idx):
            return group_returns - benchmark_returns
        common_dates = g_idx.intersection(b_idx)
        if len(common_dates) == 0:
            return pd.Series(dtype=float)
        return group_returns.loc[common_dates] - benchmark_returns.loc[common_dates]

    # Deduplicate safely while preserving most recent observation
    g_clean = group_returns[~g_idx.duplicated(keep="last")]
    b_clean = benchmark_returns[~b_idx.duplicated(keep="last")]
    common_dates = g_clean.index.intersection(b_clean.index)
    if len(common_dates) == 0:
        return pd.Series(dtype=float)
    return g_clean.loc[common_dates] - b_clean.loc[common_dates]


# ============================================================================
# Group Strength Computation
# ============================================================================

def compute_group_strength(
    prices: Dict[str, pd.Series],
    group_name: str,
    group_symbols: List[str],
    benchmark_symbol: str,
    lookback_periods: Optional[int],
    robust: bool = True,
) -> GroupStrengthMetrics:
    """
    Compute strength metrics for a single group

    Args:
        prices: Dict mapping symbol → price series
        group_name: Name of the group
        group_symbols: List of symbols in this group
        benchmark_symbol: Benchmark symbol (e.g., "QQQ")
        lookback_periods: Lookback window (in return periods); if None, use all available
        robust: Whether to use robust IR (MAD-based)

    Returns:
        GroupStrengthMetrics object

    Examples:
        >>> metrics = compute_group_strength(
        ...     prices, "group_a", ["AAPL", "MSFT"], "QQQ", 12
        ... )
        >>> print(f"IR: {metrics.information_ratio:.2f}")
    """
    if lookback_periods is not None and lookback_periods <= 0:
        return GroupStrengthMetrics(
            group_name=group_name,
            excess_return=0.0,
            information_ratio=0.0,
            is_valid=False,
            lookback_periods=0,
        )

    benchmark_series = prices.get(benchmark_symbol)
    if benchmark_series is None:
        return GroupStrengthMetrics(
            group_name=group_name,
            excess_return=0.0,
            information_ratio=0.0,
            is_valid=False,
            lookback_periods=0,
        )

    bench_ret, b_len, b_full_idx, b_trim, b_tail_asi8, b_tail_range = _compute_benchmark_tail(
        benchmark_series, lookback_periods
    )
    n_b = len(bench_ret)
    if n_b == 0 or (lookback_periods is not None and n_b < lookback_periods):
        return GroupStrengthMetrics(
            group_name=group_name,
            excess_return=0.0,
            information_ratio=0.0,
            is_valid=False,
            lookback_periods=n_b,
        )

    min_valid = (lookback_periods * 0.8) if lookback_periods is not None else 0.0
    unique_count = len(group_symbols)
    buf_cols = max(n_b, 1)
    prices_buf = np.empty((max(unique_count, 1), n_b + 1), dtype=np.float64)
    scratch = np.empty((max(unique_count, 1), buf_cols), dtype=np.float64)
    bench_idx_holder: List[Optional[pd.Index]] = [None]

    ex_v, g_v, b_v, n_valid, metrics = _evaluate_group_from_arrays(
        prices=prices,
        group_name=group_name,
        group_symbols=group_symbols,
        bench_ret=bench_ret,
        b_len=b_len,
        b_full_idx=b_full_idx,
        b_trim=b_trim,
        b_tail_asi8=b_tail_asi8,
        b_tail_range=b_tail_range,
        lookback_periods=lookback_periods,
        min_valid=min_valid,
        robust=robust,
        prices_buf=prices_buf,
        scratch=scratch,
        bench_ret_idx_holder=bench_idx_holder,
    )

    if metrics is not None:
        return metrics

    ir = _compute_ir_1d(ex_v, n_valid, robust)
    g_cum = float(np.prod(1.0 + g_v) - 1.0)
    b_cum = float(np.prod(1.0 + b_v) - 1.0)
    return GroupStrengthMetrics(
        group_name=group_name,
        excess_return=g_cum - b_cum,
        information_ratio=ir,
        is_valid=True,
        group_return=g_cum,
        benchmark_return=b_cum,
        lookback_periods=n_valid,
    )


def rank_groups_by_strength(
    group_metrics: Dict[str, GroupStrengthMetrics],
    ranking_metric: str = "information_ratio",
) -> List[str]:
    """
    Rank groups by strength metric

    Args:
        group_metrics: Dict mapping group_name → metrics
        ranking_metric: Metric to rank by ("information_ratio" or "excess_return")

    Returns:
        List of group names sorted by strength (strongest first)

    Examples:
        >>> ranked = rank_groups_by_strength(metrics, "information_ratio")
        >>> print(f"Strongest group: {ranked[0]}")
    """
    if ranking_metric not in ("information_ratio", "excess_return"):
        raise ValueError(f"Invalid ranking_metric: {ranking_metric}")

    # Reset stale ranks and collect valid finite entries
    rankable: List[Tuple[str, float]] = []
    for name, metrics in group_metrics.items():
        metrics.rank = None
        if not metrics.is_valid:
            continue
        metric_value = (
            metrics.information_ratio
            if ranking_metric == "information_ratio"
            else metrics.excess_return
        )
        if metric_value is not None and np.isfinite(metric_value):
            rankable.append((name, float(metric_value)))

    if not rankable:
        return []

    # Sort descending; Python Timsort preserves insertion order on exact ties
    rankable.sort(key=lambda x: x[1], reverse=True)

    ranked_names = [name for name, _ in rankable]

    # Assign ranks
    for rank, name in enumerate(ranked_names, start=1):
        group_metrics[name].rank = rank

    return ranked_names


def select_active_groups(
    ranked_groups: List[str],
    max_active_groups: int,
    group_metrics: Dict[str, GroupStrengthMetrics],
    trend_filter: bool = True,
) -> List[str]:
    """
    Select which groups to activate

    Args:
        ranked_groups: Groups sorted by strength
        max_active_groups: Maximum number of groups to activate
        group_metrics: Dict mapping group_name → metrics
        trend_filter: If True, only activate groups with positive excess return

    Returns:
        List of groups to activate

    Examples:
        >>> active = select_active_groups(ranked, max_active_groups=2, group_metrics=metrics)
    """
    if max_active_groups <= 0:
        return []

    active_groups = []

    for group_name in ranked_groups:
        metrics = group_metrics.get(group_name)
        if metrics is None or not metrics.is_valid:
            continue

        # Apply trend filter if enabled (strictly > 0 rejects <= 0, NaN, and -inf)
        if trend_filter and not (np.isfinite(metrics.excess_return) and metrics.excess_return > 0.0):
            continue

        active_groups.append(group_name)

        # Stop if we've reached max
        if len(active_groups) >= max_active_groups:
            break

    return active_groups


# ============================================================================
# High-Level API
# ============================================================================

def analyze_group_strength(
    prices: Dict[str, pd.Series],
    config: AdaptiveRotationConfig,
    as_of_date: pd.Timestamp,
) -> GroupStrengthResult:
    """
    Analyze strength of all asset groups

    Args:
        prices: Dict mapping symbol → price series (should be point-in-time)
        config: Strategy configuration
        as_of_date: Current decision date

    Returns:
        GroupStrengthResult object

    Examples:
        >>> result = analyze_group_strength(weekly_prices, config, date)
        >>>
        >>> # Get strongest groups
        >>> print(f"Active groups: {result.active_groups}")
        >>>
        >>> # Get metrics for a specific group
        >>> metrics = result.get_group_metrics("group_a_growth_tech")
        >>> print(f"IR: {metrics.information_ratio:.2f}")
    """
    # Get configuration
    benchmark_symbol = config.benchmark.excess_return_benchmark
    lookback_periods = config.group_strength.lookback_weeks
    ranking_metric = config.group_strength.metric
    trend_filter = config.group_strength.trend_filter
    max_active_groups = config.portfolio.max_active_groups
    robust = config.ranking.robust if hasattr(config, "ranking") else True

    # Compute metrics for each group (benchmark tail extracted once; cross-group stats batched)
    group_metrics: Dict[str, GroupStrengthMetrics] = {}

    benchmark_series = prices.get(benchmark_symbol)
    if benchmark_series is None or lookback_periods <= 0:
        for group_name in config.asset_groups:
            group_metrics[group_name] = GroupStrengthMetrics(
                group_name=group_name,
                excess_return=0.0,
                information_ratio=0.0,
                is_valid=False,
                lookback_periods=0,
            )
    else:
        bench_ret, b_len, b_full_idx, b_trim, b_tail_asi8, b_tail_range = _compute_benchmark_tail(
            benchmark_series, lookback_periods
        )
        n_b = len(bench_ret)
        if n_b == 0 or n_b < lookback_periods:
            for group_name in config.asset_groups:
                group_metrics[group_name] = GroupStrengthMetrics(
                    group_name=group_name,
                    excess_return=0.0,
                    information_ratio=0.0,
                    is_valid=False,
                    lookback_periods=n_b,
                )
        else:
            groups_items = list(config.asset_groups.items())
            n_groups = len(groups_items)
            max_g = max((len(gc.symbols) for _, gc in groups_items), default=0)

            buf_cols = max(n_b, 1)
            prices_buf = np.empty((max(max_g, 1), n_b + 1), dtype=np.float64)
            scratch = np.empty((max(max_g, 1), buf_cols), dtype=np.float64)
            excess_mat = np.empty((max(n_groups, 1), buf_cols), dtype=np.float64)
            g_ret_mat = np.empty((max(n_groups, 1), buf_cols), dtype=np.float64)
            b_ret_mat = np.empty((max(n_groups, 1), buf_cols), dtype=np.float64)
            min_valid = lookback_periods * 0.8
            bench_idx_holder: List[Optional[pd.Index]] = [None]

            batch_names: List[str] = []
            batch_row = 0

            for group_name, group_config in groups_items:
                ex_v, g_v, b_v, _, metrics = _evaluate_group_from_arrays(
                    prices=prices,
                    group_name=group_name,
                    group_symbols=group_config.symbols,
                    bench_ret=bench_ret,
                    b_len=b_len,
                    b_full_idx=b_full_idx,
                    b_trim=b_trim,
                    b_tail_asi8=b_tail_asi8,
                    b_tail_range=b_tail_range,
                    lookback_periods=lookback_periods,
                    min_valid=min_valid,
                    robust=robust,
                    prices_buf=prices_buf,
                    scratch=scratch,
                    bench_ret_idx_holder=bench_idx_holder,
                )
                if metrics is not None:
                    group_metrics[group_name] = metrics
                else:
                    excess_mat[batch_row] = ex_v
                    g_ret_mat[batch_row] = g_v
                    b_ret_mat[batch_row] = b_v
                    batch_names.append(group_name)
                    batch_row += 1

            if batch_row > 0:
                ex_m = excess_mat[:batch_row]
                mean_ex = ex_m.mean(axis=1)
                if robust:
                    med = _batched_median_rows(ex_m)
                    mad = _batched_median_rows(np.abs(ex_m - med[:, None]))
                    bad_mad = (mad == 0.0) | (~np.isfinite(mad))
                    if bad_mad.any():
                        variability = mad.copy()
                        variability[bad_mad] = (
                            np.std(ex_m[bad_mad], axis=1, ddof=1) if n_b > 1 else np.nan
                        )
                    else:
                        variability = mad
                else:
                    variability = (
                        np.std(ex_m, axis=1, ddof=1) if n_b > 1 else np.full(batch_row, np.nan)
                    )

                with np.errstate(divide="ignore", invalid="ignore"):
                    ir_arr = mean_ex / variability
                ir_arr = np.where(
                    np.isfinite(mean_ex) & (variability != 0.0) & np.isfinite(variability) & np.isfinite(ir_arr),
                    ir_arr,
                    0.0,
                )

                g_cum_arr = np.prod(1.0 + g_ret_mat[:batch_row], axis=1) - 1.0
                b_cum_arr = np.prod(1.0 + b_ret_mat[:batch_row], axis=1) - 1.0
                ex_cum_arr = g_cum_arr - b_cum_arr

                for k in range(batch_row):
                    gn = batch_names[k]
                    group_metrics[gn] = GroupStrengthMetrics(
                        group_name=gn,
                        excess_return=float(ex_cum_arr[k]),
                        information_ratio=float(ir_arr[k]),
                        is_valid=True,
                        group_return=float(g_cum_arr[k]),
                        benchmark_return=float(b_cum_arr[k]),
                        lookback_periods=n_b,
                    )

    # Rank groups
    # Map config metric names to internal names
    if ranking_metric == "risk_adjusted_return":
        ranking_key = "information_ratio"
    elif ranking_metric == "return":
        ranking_key = "excess_return"
    else:
        ranking_key = "information_ratio"

    ranked_groups = rank_groups_by_strength(group_metrics, ranking_key)

    # Select active groups
    active_groups = select_active_groups(
        ranked_groups,
        max_active_groups,
        group_metrics,
        trend_filter,
    )

    return GroupStrengthResult(
        groups=group_metrics,
        ranked_groups=ranked_groups,
        active_groups=active_groups,
        as_of_date=as_of_date,
        benchmark_symbol=benchmark_symbol,
    )


if __name__ == "__main__":
    """Quick test of group strength computation"""

    print("Testing Group Strength Computation")
    print("=" * 60)

    # Create sample data
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="W-FRI")

    # Simulate different group behaviors
    prices = {}

    # Strong tech stocks
    for sym in ["AAPL", "MSFT", "NVDA"]:
        prices[sym] = pd.Series(
            100 + np.arange(len(dates)) * 2 + np.random.randn(len(dates)) * 5,
            index=dates
        )

    # Weak commodities
    for sym in ["GLD", "SLV"]:
        prices[sym] = pd.Series(
            100 + np.arange(len(dates)) * 0.5 + np.random.randn(len(dates)) * 5,
            index=dates
        )

    # Benchmark
    prices["QQQ"] = pd.Series(
        100 + np.arange(len(dates)) * 1.5 + np.random.randn(len(dates)) * 5,
        index=dates
    )

    # Load config
    from config_loader import load_config
    config = load_config("src/strategies/AdaptiveRotationConf_v1.2.1.yaml")

    # Test
    test_date = pd.Timestamp("2024-06-30")

    # Get data as of date
    prices_as_of = {
        sym: series[series.index <= test_date]
        for sym, series in prices.items()
    }

    result = analyze_group_strength(prices_as_of, config, test_date)

    print(f"\n[Test Date: {test_date.date()}]")
    print(f"\nGroup Rankings:")
    for rank, group_name in enumerate(result.ranked_groups, 1):
        metrics = result.groups[group_name]
        print(f"  {rank}. {group_name}")
        print(f"     IR: {metrics.information_ratio:.3f}")
        print(f"     Excess Return: {metrics.excess_return:.2%}")
        print(f"     Valid: {metrics.is_valid}")

    print(f"\nActive Groups (max={config.portfolio.max_active_groups}):")
    for group in result.active_groups:
        print(f"  - {group}")

    print(f"\n{'='*60}")
    print("[PASS] Group strength test complete!")
