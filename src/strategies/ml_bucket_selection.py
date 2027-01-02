#!/usr/bin/env python3
"""Per-bucket ML stock selection: train on historical quarters and rank inference universe."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
import os
import sqlite3
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# Allow running as standalone script: python3 src/strategies/ml_bucket_selection.py
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if __name__ == "__main__" and _project_root not in sys.path:
    sys.path.insert(0, _project_root)
    sys.path.insert(0, os.path.join(_project_root, "src"))

# ---------------------------------------------------------------------------
# Sector -> Bucket mapping (synced with group_selection_by_gics.py v1.2.2)
# ---------------------------------------------------------------------------
SECTOR_TO_BUCKET: Dict[str, str] = {
    "information technology": "growth_tech",
    "technology": "growth_tech",
    "communication services": "growth_tech",
    "consumer discretionary": "cyclical",
    "consumer cyclical": "cyclical",
    "financials": "cyclical",
    "financial services": "cyclical",
    "industrials": "cyclical",
    "energy": "real_assets",
    "materials": "real_assets",
    "basic materials": "real_assets",
    "real estate": "real_assets",
    "health care": "defensive",
    "healthcare": "defensive",
    "consumer staples": "defensive",
    "consumer defensive": "defensive",
    "utilities": "defensive",
}

DEFAULT_BUCKETS: Tuple[str, ...] = ("growth_tech", "cyclical", "real_assets", "defensive")

FEATURE_COLS: List[str] = [
    # Valuation (5)
    "pe", "ps", "pb", "peg", "ev_multiple",
    # Profitability (4)
    "EPS", "roe", "gross_margin", "operating_margin",
    # Cash Flow (5)
    "fcf_per_share", "cash_per_share", "capex_per_share", "fcf_to_ocf", "ocf_ratio",
    # Leverage (3)
    "debt_ratio", "debt_to_equity", "debt_to_mktcap",
    # Liquidity (1)
    "cur_ratio",
    # Efficiency (3)
    "acc_rec_turnover", "asset_turnover", "payables_turnover",
    # Coverage (2)
    "interest_coverage", "debt_service_coverage",
    # Dividend (1)
    "dividend_yield",
    # Solvency (1)
    "solvency_ratio",
    # Per-Share (1)
    "BPS",
]

# Momentum features computed from sequential data (not stored in DB)
MOMENTUM_COLS: List[str] = [
    # Price momentum (from trade_price)
    "ret_1q", "ret_4q", "ret_accel",
    # Fundamental momentum (QoQ changes)
    "eps_chg", "roe_chg", "gm_chg", "om_chg",
]

_FUND_DIFF_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("EPS", "eps_chg"),
    ("roe", "roe_chg"),
    ("gross_margin", "gm_chg"),
    ("operating_margin", "om_chg"),
)

# datadate -> tradedate mapping (first day of next-next month)
DATADATE_TO_TRADEDATE_MAP: Dict[str, Tuple[str, int]] = {
    "03-31": ("06-01", 0),   # Mar 31 -> Jun 1 (same year)
    "06-30": ("09-01", 0),   # Jun 30 -> Sep 1 (same year)
    "09-30": ("12-01", 0),   # Sep 30 -> Dec 1 (same year)
    "12-31": ("03-01", 1),   # Dec 31 -> Mar 1 (next year)
}

_REAL_SCALARS = (int, float, np.floating, np.integer)
_INT_SCALARS = (int, np.integer)
_SYNTHETIC_DATES = frozenset({"latest", "mixed"})


# ---------------------------------------------------------------------------
# Scalar Validation & Normalization Helpers
# ---------------------------------------------------------------------------

def _coerce_real_scalar(value: Any, name: str) -> float:
    """Convert a finite non-bool real scalar to float, else raise ValueError."""
    t = type(value)
    if t is float:
        val = value
    elif t is int:
        val = float(value)
    elif isinstance(value, _REAL_SCALARS) and not isinstance(value, (bool, np.bool_)):
        val = float(value)
    else:
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _coerce_int(value: Any, name: str, min_value: int = 0) -> int:
    """Convert a non-bool integer scalar >= min_value to int."""
    t = type(value)
    if t is int:
        ival = value
    elif isinstance(value, _INT_SCALARS) and not isinstance(value, (bool, np.bool_)):
        ival = int(value)
    else:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}")
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return ival


def _validate_alpha(value: Any, name: str = "alpha") -> float:
    """Validate ensemble weight alpha in [0.0, 1.0]."""
    val = _coerce_real_scalar(value, name)
    if val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be within [0.0, 1.0], got {value!r}")
    return val


def _series_to_float64(series: pd.Series, name: str) -> np.ndarray:
    """Convert a Series to float64 ndarray, rejecting complex/bool and converting pd.NA -> NaN."""
    dtype = series.dtype
    if pd.api.types.is_complex_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"Column {name!r} must be real numeric, got {dtype}")
    if isinstance(dtype, pd.CategoricalDtype):
        raise ValueError(f"Column {name!r} must be real numeric, got categorical")
    try:
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Column {name!r} contains non-numeric values") from exc
    if arr.dtype == object:
        for item in arr:
            if item is None or item is pd.NA:
                continue
            if isinstance(item, (bool, np.bool_, complex, np.complexfloating)):
                raise ValueError(f"Column {name!r} contains unsupported boolean/complex value {item!r}")
        arr = np.asarray(arr, dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _extract_numeric_2d(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Extract a contiguous (N, F) float64 matrix from df[cols] with strict numeric checks."""
    n_rows = len(df)
    n_cols = len(cols)
    if n_rows == 0 or n_cols == 0:
        return np.empty((n_rows, n_cols), dtype=np.float64)
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    for j, col in enumerate(cols):
        if col not in df.columns:
            out[:, j] = np.nan
        else:
            out[:, j] = _series_to_float64(df[col], str(col))
    return out


def _safe_col_quantiles(arr: np.ndarray, lower_q: float, upper_q: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute column-wise (lower_q, upper_q) bounds in one vectorized 2D pass without warnings."""
    if arr.size == 0:
        n_cols = arr.shape[1]
        return np.full(n_cols, -np.inf, dtype=np.float64), np.full(n_cols, np.inf, dtype=np.float64)
    has_finite = np.isfinite(arr).any(axis=0)
    n_cols = arr.shape[1]
    lo = np.full(n_cols, -np.inf, dtype=np.float64)
    hi = np.full(n_cols, np.inf, dtype=np.float64)
    if has_finite.all():
        q_vals = np.quantile(arr, (lower_q, upper_q), axis=0)
        lo[:] = q_vals[0]
        hi[:] = q_vals[1]
    elif has_finite.any():
        q_vals = np.quantile(arr[:, has_finite], (lower_q, upper_q), axis=0)
        lo[has_finite] = q_vals[0]
        hi[has_finite] = q_vals[1]
    return lo, hi


def _safe_col_medians(arr: np.ndarray) -> np.ndarray:
    """Compute column-wise medians over finite values in one vectorized 2D pass without warnings."""
    if arr.size == 0:
        return np.zeros(arr.shape[1], dtype=np.float64)
    has_finite = np.isfinite(arr).any(axis=0)
    n_cols = arr.shape[1]
    meds = np.zeros(n_cols, dtype=np.float64)
    if has_finite.any():
        if np.isfinite(arr[:, has_finite]).all():
            meds[has_finite] = np.median(arr[:, has_finite], axis=0)
        else:
            meds[has_finite] = np.nanmedian(arr[:, has_finite], axis=0)
    return meds


def _dedup_panel_last(df: pd.DataFrame, key_cols: Sequence[str]) -> pd.DataFrame:
    """Deduplicate df on key_cols keeping the last occurrence in stable chronological order."""
    if df.empty or not all(c in df.columns for c in key_cols):
        return df
    key_list = list(key_cols)
    if not df.duplicated(subset=key_list).any():
        return df
    if "datadate" in key_list:
        ordered = df.sort_values("datadate", kind="mergesort")
        return ordered.drop_duplicates(subset=key_list, keep="last")
    return df.drop_duplicates(subset=key_list, keep="last")


def _normalize_ts_for_compare(ts: pd.Timestamp, target_tz: Any) -> pd.Timestamp:
    """Align a scalar Timestamp to match target_tz (exact UTC when both tz-aware)."""
    if ts.tzinfo is not None and target_tz is not None:
        return ts.tz_convert(target_tz)
    if ts.tzinfo is not None and target_tz is None:
        return ts.tz_localize(None)
    if ts.tzinfo is None and target_tz is not None:
        return ts.tz_localize(target_tz)
    return ts


# ---------------------------------------------------------------------------
# Public Mapping, Momentum, Feature Preprocessing, PIT Filter & Ensemble APIs
# ---------------------------------------------------------------------------

def datadate_to_tradedate(datadate_str: Any) -> Optional[str]:
    """Map datadate to tradedate: 03-31->06-01, 06-30->09-01, 09-30->12-01, 12-31->03-01(+1yr)."""
    if not isinstance(datadate_str, str) or len(datadate_str) < 10:
        return None
    mm_dd = datadate_str[5:10]
    try:
        year = int(datadate_str[:4])
    except ValueError:
        return None
    mapping = DATADATE_TO_TRADEDATE_MAP.get(mm_dd)
    if mapping is None:
        return None
    target_mmdd, year_add = mapping
    return f"{year + year_add}-{target_mmdd}"


def map_sectors_to_buckets(
    sectors: Union[pd.Series, Sequence[Any]],
    mapping: Optional[Dict[str, str]] = None,
) -> pd.Series:
    """Map raw GICS/sector labels cleanly to buckets, safe on None/NaN/pd.NA/whitespace."""
    sector_map = SECTOR_TO_BUCKET if mapping is None else mapping
    if isinstance(sectors, pd.Series):
        idx = sectors.index
        name = sectors.name
        normalized = sectors.astype("string").str.strip().str.lower()
        mapped = normalized.map(sector_map)
        return pd.Series(mapped, index=idx, name=name, dtype="object")
    s = pd.Series(list(sectors), dtype="object")
    normalized = s.astype("string").str.strip().str.lower()
    return normalized.map(sector_map).astype("object")


def compute_panel_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Compute vectorized quarterly price and fundamental momentum without pandas warnings.

    Deduplicates and sorts by ``(tic, datadate)`` before computing exact group-bounded
    lags (``ret_1q``, ``ret_4q``, ``eps_chg``, ``roe_chg``, ``gm_chg``, ``om_chg``),
    guarding zero/negative/non-finite prior prices so ``±inf`` never enters features.
    Never mutates ``df``.
    """
    if df is None:
        raise ValueError("df must be a pandas DataFrame, got None")
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}")

    out = df.copy(deep=False)
    n_rows = len(out)
    for col in ("ret_1q", "ret_4q", "eps_chg", "roe_chg", "gm_chg", "om_chg"):
        if col not in out.columns or n_rows == 0:
            out[col] = np.nan

    if n_rows == 0 or "tic" not in out.columns:
        return out.copy()

    # Sort ONLY the columns needed for momentum (avoid copying 30+ unrelated columns)
    needed = ["tic"]
    has_date = "datadate" in out.columns
    if has_date:
        needed.append("datadate")
    for col in ("trade_price", "EPS", "roe", "gross_margin", "operating_margin"):
        if col in out.columns:
            needed.append(col)
    slim = out[needed].reset_index(drop=True)

    if has_date:
        # Integer factorize + lexsort handles str/None/pd.NA/Timestamp uniformly without string casting
        tic_codes_all = pd.factorize(slim["tic"], sort=False)[0]
        date_codes_all = pd.factorize(slim["datadate"], sort=True)[0]
        # Sort non-null tickers ascending and null tickers last so identical null codes stay grouped
        sort_tic = np.where(tic_codes_all >= 0, tic_codes_all, len(slim) + 1)
        order = np.lexsort((date_codes_all, sort_tic))
        ordered = slim.iloc[order]
        ordered_tic_codes = tic_codes_all[order]
        dup_mask = ordered.duplicated(subset=["tic", "datadate"], keep="first").to_numpy() & (ordered_tic_codes >= 0)
        first_in_order = ~dup_mask
        canon_rel = np.flatnonzero(first_in_order)
        canon_pos = order[canon_rel]
        # Map every canonical position -> 0..n_c-1 index in ret_1q_c/diff_c in pure O(N) NumPy
        canon_id_in_order = np.cumsum(first_in_order, dtype=np.int64) - 1
        row_to_canon = np.empty(n_rows, dtype=np.int64)
        row_to_canon[order] = canon_id_in_order
    else:
        order = np.argsort(pd.factorize(slim["tic"], sort=False)[0], kind="mergesort")
        canon_pos = order
        row_to_canon = order

    canon = slim.iloc[canon_pos]
    n_c = len(canon)
    if n_c == 0:
        return out.copy()

    # Contiguous integer codes for sorted ticker runs (O(N), zero pandas groupby)
    tic_codes = pd.factorize(canon["tic"], sort=False)[0]

    # Price momentum: ret_1q (lag 1) and ret_4q (lag 4) with strictly positive prior price guard
    if "trade_price" in canon.columns:
        tp = _series_to_float64(canon["trade_price"], "trade_price")
    else:
        tp = np.full(n_c, np.nan, dtype=np.float64)

    ret_1q_c = np.full(n_c, np.nan, dtype=np.float64)
    if n_c > 1:
        same1 = (tic_codes[1:] == tic_codes[:-1]) & (tic_codes[1:] >= 0)
        prev1 = tp[:-1]
        curr1 = tp[1:]
        valid1 = same1 & np.isfinite(curr1) & np.isfinite(prev1) & (prev1 > 0.0)
        r1_vals = np.zeros(n_c - 1, dtype=np.float64)
        np.divide(curr1, prev1, out=r1_vals, where=valid1)
        r1_vals -= 1.0
        r1_vals[~valid1] = np.nan
        ret_1q_c[1:] = r1_vals

    ret_4q_c = np.full(n_c, np.nan, dtype=np.float64)
    if n_c > 4:
        same4 = (tic_codes[4:] == tic_codes[:-4]) & (tic_codes[4:] >= 0)
        prev4 = tp[:-4]
        curr4 = tp[4:]
        valid4 = same4 & np.isfinite(curr4) & np.isfinite(prev4) & (prev4 > 0.0)
        r4_vals = np.zeros(n_c - 4, dtype=np.float64)
        np.divide(curr4, prev4, out=r4_vals, where=valid4)
        r4_vals -= 1.0
        r4_vals[~valid4] = np.nan
        ret_4q_c[4:] = r4_vals

    out["ret_1q"] = ret_1q_c[row_to_canon]
    out["ret_4q"] = ret_4q_c[row_to_canon]

    for src_col, dst_col in _FUND_DIFF_PAIRS:
        diff_c = np.full(n_c, np.nan, dtype=np.float64)
        if src_col in canon.columns:
            vals = _series_to_float64(canon[src_col], src_col)
            if n_c > 1:
                same1 = (tic_codes[1:] == tic_codes[:-1]) & (tic_codes[1:] >= 0)
                d_vals = vals[1:] - vals[:-1]
                d_vals[~same1] = np.nan
                d_vals[~(np.isfinite(vals[1:]) & np.isfinite(vals[:-1]))] = np.nan
                diff_c[1:] = d_vals
        out[dst_col] = diff_c[row_to_canon]

    return out


@dataclass(frozen=True)
class FeaturePreprocessorState:
    """Train-only imputation medians and winsorization bounds (eliminates lookahead leakage)."""

    feature_cols: Tuple[str, ...]
    medians: Dict[str, float]
    lower_bounds: Dict[str, float]
    upper_bounds: Dict[str, float]
    ret_accel_median: float
    ret_accel_lower: float
    ret_accel_upper: float


def fit_feature_preprocessor(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> FeaturePreprocessorState:
    """Fit median imputation and quantile winsorization bounds strictly on training rows.

    Replaces ``±inf`` with ``NaN`` *before* computing medians/quantiles so infinite ratios
    are imputed with the finite cross-sectional median instead of zero.
    """
    lo_q = _coerce_real_scalar(lower_q, "lower_q")
    hi_q = _coerce_real_scalar(upper_q, "upper_q")
    if not (0.0 <= lo_q <= hi_q <= 1.0):
        raise ValueError(f"Quantiles must satisfy 0 <= lower_q <= upper_q <= 1, got ({lo_q}, {hi_q})")

    cols = tuple(c for c in feature_cols if c != "ret_accel")
    arr = _extract_numeric_2d(train_df, cols)
    if arr.size > 0:
        arr = np.where(np.isfinite(arr), arr, np.nan)

    meds_arr = _safe_col_medians(arr)
    # Compute quantiles on median-imputed finite values matching pipeline order
    imputed = np.where(np.isfinite(arr), arr, meds_arr)
    lo_arr, hi_arr = _safe_col_quantiles(imputed, lo_q, hi_q)

    medians = {c: float(meds_arr[j]) for j, c in enumerate(cols)}
    lower_bounds = {c: float(lo_arr[j]) for j, c in enumerate(cols)}
    upper_bounds = {c: float(hi_arr[j]) for j, c in enumerate(cols)}

    # Fit ret_accel bounds strictly on training rows using clipped ret_1q / ret_4q
    n_train = len(train_df)
    if n_train > 0 and "ret_1q" in train_df.columns and "ret_4q" in train_df.columns:
        r1 = _series_to_float64(train_df["ret_1q"], "ret_1q")
        r4 = _series_to_float64(train_df["ret_4q"], "ret_4q")
        r1 = np.clip(
            np.where(np.isfinite(r1), r1, medians.get("ret_1q", 0.0)),
            lower_bounds.get("ret_1q", -np.inf),
            upper_bounds.get("ret_1q", np.inf),
        )
        r4 = np.clip(
            np.where(np.isfinite(r4), r4, medians.get("ret_4q", 0.0)),
            lower_bounds.get("ret_4q", -np.inf),
            upper_bounds.get("ret_4q", np.inf),
        )
        accel = r1 - r4 / 4.0
        finite_acc = accel[np.isfinite(accel)]
        if finite_acc.size > 0:
            acc_med = float(np.median(finite_acc))
            acc_lo, acc_hi = np.quantile(finite_acc, (lo_q, hi_q))
            acc_lo_f, acc_hi_f = float(acc_lo), float(acc_hi)
        else:
            acc_med, acc_lo_f, acc_hi_f = 0.0, -np.inf, np.inf
    else:
        acc_med, acc_lo_f, acc_hi_f = 0.0, -np.inf, np.inf

    return FeaturePreprocessorState(
        feature_cols=tuple(feature_cols),
        medians=medians,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        ret_accel_median=acc_med,
        ret_accel_lower=acc_lo_f,
        ret_accel_upper=acc_hi_f,
    )


def transform_features(
    df: pd.DataFrame,
    state: FeaturePreprocessorState,
) -> pd.DataFrame:
    """Apply train-fitted medians and winsorization bounds in one vectorized 2D NumPy pass."""
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")

    out = df.copy()
    base_cols = [c for c in state.feature_cols if c != "ret_accel"]
    if base_cols and len(out) > 0:
        arr = _extract_numeric_2d(out, base_cols)
        med_vec = np.array([state.medians[c] for c in base_cols], dtype=np.float64)
        lo_vec = np.array([state.lower_bounds[c] for c in base_cols], dtype=np.float64)
        hi_vec = np.array([state.upper_bounds[c] for c in base_cols], dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, med_vec)
        np.clip(arr, lo_vec, hi_vec, out=arr)
        for j, col in enumerate(base_cols):
            out[col] = arr[:, j]

    if "ret_accel" in state.feature_cols:
        if len(out) == 0:
            out["ret_accel"] = np.empty(0, dtype=np.float64)
        else:
            r1 = _series_to_float64(out["ret_1q"], "ret_1q") if "ret_1q" in out.columns else np.full(len(out), np.nan)
            r4 = _series_to_float64(out["ret_4q"], "ret_4q") if "ret_4q" in out.columns else np.full(len(out), np.nan)
            r1 = np.clip(
                np.where(np.isfinite(r1), r1, state.medians.get("ret_1q", 0.0)),
                state.lower_bounds.get("ret_1q", -np.inf),
                state.upper_bounds.get("ret_1q", np.inf),
            )
            r4 = np.clip(
                np.where(np.isfinite(r4), r4, state.medians.get("ret_4q", 0.0)),
                state.lower_bounds.get("ret_4q", -np.inf),
                state.upper_bounds.get("ret_4q", np.inf),
            )
            accel = r1 - r4 / 4.0
            accel = np.where(np.isfinite(accel), accel, state.ret_accel_median)
            np.clip(accel, state.ret_accel_lower, state.ret_accel_upper, out=accel)
            out["ret_accel"] = accel

    return out


def prepare_ml_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    fit_mask: Optional[Union[pd.Series, np.ndarray]] = None,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> Tuple[pd.DataFrame, FeaturePreprocessorState]:
    """Fit preprocessing state on ``df.loc[fit_mask]`` (train-only) and transform ``df``."""
    if fit_mask is not None:
        train_slice = df.loc[fit_mask]
        if len(train_slice) == 0:
            train_slice = df
    else:
        train_slice = df
    state = fit_feature_preprocessor(train_slice, feature_cols, lower_q=lower_q, upper_q=upper_q)
    return transform_features(df, state), state


def filter_point_in_time_universe(
    df: pd.DataFrame,
    hist_df: pd.DataFrame,
    universe_name: str = "sp500",
    val_cutoff: Optional[str] = None,
    synthetic_dates: Iterable[str] = _SYNTHETIC_DATES,
    verbose: bool = True,
) -> pd.DataFrame:
    """Filter panel rows to point-in-time historical universe members at each tradedate.

    Sorts and deduplicates ``hist_df`` chronologically before binary searching with
    ``O(log H)`` ``np.searchsorted``, eliminating unsorted-history lookahead bugs and
    ``O(Q * N_rows)`` repeated DataFrame scans. Never mutates ``df`` or ``hist_df``.
    """
    if df is None or df.empty or hist_df is None or hist_df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()
    if "datadate" not in df.columns or "tic" not in df.columns:
        raise ValueError("df must contain 'tic' and 'datadate' columns")
    if "date" not in hist_df.columns or "tickers" not in hist_df.columns:
        raise ValueError("hist_df must contain 'date' and 'tickers' columns")

    synth_set = set(synthetic_dates)

    # Sort & deduplicate historical constituent snapshots chronologically (keep latest entry per date)
    hist = hist_df[["date", "tickers"]].copy()
    hist_dt = pd.DatetimeIndex(pd.to_datetime(hist["date"], errors="coerce"))
    if hist_dt.tz is not None:
        hist_dt = hist_dt.tz_convert("UTC")
    elif hist["date"].dtype == object:
        hist_dt = pd.DatetimeIndex(pd.to_datetime(hist["date"], errors="coerce", utc=True))
    valid_hist = ~hist_dt.isna()
    hist = hist.loc[valid_hist].copy()
    hist["date"] = hist_dt[valid_hist]
    hist = hist.drop_duplicates(subset=["date"], keep="last").sort_values("date", kind="mergesort")

    if hist.empty:
        real_keep = df["datadate"].isin(synth_set).to_numpy()
        return df.loc[real_keep].copy()

    # Normalize to int64 epoch nanoseconds for O(log H) searchsorted across any datetime64 unit
    hist_idx = pd.DatetimeIndex(hist["date"])
    hist_ns = hist_idx.as_unit("ns").asi8
    hist_tz = hist_idx.tz
    # Parse each historical snapshot's ticker set ONCE (not once per tradedate)
    hist_members: List[Set[str]] = [
        {t.strip() for t in str(raw).split(",") if t.strip()}
        for raw in hist["tickers"].tolist()
    ]

    datadates = df["datadate"].to_numpy()
    tics = df["tic"].to_numpy()
    n_rows = len(df)
    pit_keep = np.zeros(n_rows, dtype=bool)
    tradedate_cache: Dict[str, Optional[str]] = {}

    # Group row indices by mapped tradedate in a single O(N_rows) pass
    td_to_rows: Dict[str, List[int]] = {}
    unmappable_count = 0
    for idx in range(n_rows):
        d_raw = datadates[idx]
        d_str = str(d_raw)
        if d_str in synth_set:
            pit_keep[idx] = True
            continue
        td = tradedate_cache.get(d_str)
        if td is None and d_str not in tradedate_cache:
            td = datadate_to_tradedate(d_str)
            tradedate_cache[d_str] = td
        if td is None:
            unmappable_count += 1
            continue
        bucket = td_to_rows.get(td)
        if bucket is None:
            td_to_rows[td] = [idx]
        else:
            bucket.append(idx)

    # O(Q log H) point-in-time lookup + vectorized Cython isin on grouped row slices
    tic_series = df["tic"]
    for td, row_indices in td_to_rows.items():
        td_ts = _normalize_ts_for_compare(pd.Timestamp(td), hist_tz)
        td_ns = int(td_ts.as_unit("ns")._value)
        pos = int(np.searchsorted(hist_ns, td_ns, side="right")) - 1
        if pos < 0:
            continue
        members = hist_members[pos]
        if not members:
            continue
        pit_keep[row_indices] = tic_series.iloc[row_indices].isin(members).to_numpy()

    filtered = df.loc[pit_keep].copy()
    if verbose:
        if unmappable_count > 0:
            print(f"  Dropped {unmappable_count} rows with non-standard datadates")
        train_count = (
            int((filtered["datadate"] <= val_cutoff).sum())
            if (val_cutoff is not None and not filtered.empty)
            else 0
        )
        infer_count = len(filtered) - train_count
        print(f"  {len(df)} -> {len(filtered)} records ({filtered['tic'].nunique()} tickers)")
        print(f"  Train+Val: {train_count} | Inference: {infer_count}")
    return filtered


def compute_inverse_mse_weights(mse_map: Dict[str, float]) -> Dict[str, float]:
    """Compute normalized inverse-MSE ensemble weights safely for zero/empty-val MSEs."""
    if not mse_map:
        return {}
    finite_nonneg: Dict[str, float] = {}
    for name, mse in mse_map.items():
        if isinstance(mse, (int, float, np.floating, np.integer)) and not isinstance(mse, (bool, np.bool_)):
            fv = float(mse)
            if math.isfinite(fv) and fv >= 0.0:
                finite_nonneg[name] = fv

    if not finite_nonneg:
        # All validation MSEs missing/inf (e.g. empty validation split): equal weights
        eq = 1.0 / len(mse_map)
        return {name: eq for name in mse_map}

    zero_models = [name for name, mse in finite_nonneg.items() if mse == 0.0]
    if zero_models:
        w = 1.0 / len(zero_models)
        return {name: (w if name in zero_models else 0.0) for name in mse_map}

    raw = {name: 1.0 / mse for name, mse in finite_nonneg.items()}
    total = sum(raw.values())
    if total <= 0.0 or not math.isfinite(total):
        eq = 1.0 / len(mse_map)
        return {name: eq for name in mse_map}
    return {name: (raw[name] / total if name in raw else 0.0) for name in mse_map}


def combine_dual_scores(
    bucket_preds: pd.DataFrame,
    unified_preds: pd.DataFrame,
    alpha: float = 0.5,
    alphas: Sequence[float] = (0.0, 0.3, 0.5, 0.7, 1.0),
) -> pd.DataFrame:
    """Combine bucket-split and unified predictions via rank percentiles for any alpha in [0, 1].

    Fixes:
    - Arbitrary ``alpha`` no longer raises ``KeyError`` (computes exact requested ``alpha``).
    - Deduplicates ``(tic, datadate)`` on both sides before merging to prevent Cartesian blowup.
    - Falls back to the available score when one side is missing (``NaN``) instead of propagating ``NaN``.
    - Uses nullable ``Int64`` ranks so all-NaN groups never raise ``IntCastingNaNError``.
    """
    alpha_val = _validate_alpha(alpha, "alpha")
    alpha_grid = [_validate_alpha(a, "alphas") for a in alphas]
    if alpha_val not in alpha_grid:
        alpha_grid.append(alpha_val)

    if bucket_preds is None or bucket_preds.empty:
        return pd.DataFrame()

    bp = _dedup_panel_last(bucket_preds, ("tic", "datadate")).copy()
    bp = bp.rename(columns={"predicted_return": "bucket_pred"})

    if unified_preds is not None and not unified_preds.empty:
        u_slim = _dedup_panel_last(unified_preds, ("tic", "datadate"))[
            ["tic", "datadate", "predicted_return"]
        ].rename(columns={"predicted_return": "unified_pred"})
        dual = bp.merge(u_slim, on=["tic", "datadate"], how="left")
    else:
        dual = bp.copy()
        dual["unified_pred"] = np.nan

    group_keys = ["bucket", "datadate"]
    dual["bucket_pctile"] = dual.groupby(group_keys)["bucket_pred"].rank(pct=True)
    dual["unified_pctile"] = dual.groupby(group_keys)["unified_pred"].rank(pct=True)

    b_arr = _series_to_float64(dual["bucket_pctile"], "bucket_pctile")
    u_arr = _series_to_float64(dual["unified_pctile"], "unified_pctile")
    # Graceful fallback when only one side is finite
    both_ok = np.isfinite(b_arr) & np.isfinite(u_arr)
    b_only = np.isfinite(b_arr) & (~np.isfinite(u_arr))
    u_only = (~np.isfinite(b_arr)) & np.isfinite(u_arr)
    u_filled = np.where(both_ok | u_only, u_arr, b_arr)
    b_filled = np.where(both_ok | b_only, b_arr, u_arr)

    def _blend(a_weight: float) -> np.ndarray:
        if a_weight == 0.0:
            return np.asarray(np.where(both_ok | b_only, b_arr, np.where(u_only, u_arr, np.nan)), dtype=np.float64)
        if a_weight == 1.0:
            return np.asarray(np.where(both_ok | u_only, u_arr, np.where(b_only, b_arr, np.nan)), dtype=np.float64)
        return np.asarray(
            np.where(both_ok, a_weight * u_filled + (1.0 - a_weight) * b_filled, np.where(b_only, b_arr, np.where(u_only, u_arr, np.nan))),
            dtype=np.float64,
        )

    for a in alpha_grid:
        tag = f"a{int(round(a * 100)):02d}"
        dual[f"score_{tag}"] = _blend(a)
        dual[f"rank_{tag}"] = dual.groupby(group_keys)[f"score_{tag}"].rank(ascending=False).round().astype("Int64")

    # Primary requested alpha (supports arbitrary values such as 0.25, 0.4, 0.6 without KeyError)
    dual["dual_score"] = _blend(alpha_val)
    dual["rank_dual"] = dual.groupby(group_keys)["dual_score"].rank(ascending=False).round().astype("Int64")
    return dual


def compute_top_k_summary(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    rank_cols: Sequence[str],
    top_k: int = 5,
    y_col: str = "y_return",
) -> Dict[str, pd.DataFrame]:
    """Single-pass grouped top-k mean return evaluation across multiple rank columns.

    Replaces ``O(Q * B * A)`` repeated DataFrame filtering + ``nsmallest`` calls with
    one pass over pre-indexed NumPy group slices using ``O(G * N_g log N_g)`` vectorized
    ordering (placing NaN ranks last cleanly).
    """
    k = _coerce_int(top_k, "top_k", min_value=1)
    group_list = list(group_cols)
    rank_list = list(rank_cols)
    if df is None or df.empty or not rank_list:
        empty_cols = list(group_list) + list(rank_list)
        return {rc: pd.DataFrame(columns=empty_cols) for rc in rank_list}

    n_rows = len(df)
    # Encode group keys into contiguous integer group IDs in one pass
    if group_list:
        if len(group_list) == 1:
            grouper: Any = df[group_list[0]]
        elif all(c in df.columns for c in group_list):
            grouper = pd.MultiIndex.from_frame(df[group_list])
        else:
            grouper = pd.MultiIndex.from_arrays([df[c].to_numpy() for c in group_list], names=group_list)
        codes, uniques = pd.factorize(grouper, sort=True)
    else:
        codes = np.zeros(n_rows, dtype=np.int64)
        uniques = ["all"]

    n_groups = len(uniques)
    if n_groups == 0:
        empty_cols = list(group_list) + list(rank_list)
        return {rc: pd.DataFrame(columns=empty_cols) for rc in rank_list}

    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]
    boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_rows]))
    present_groups = sorted_codes[starts]

    has_y = y_col in df.columns
    y_vals = _series_to_float64(df[y_col], y_col) if has_y else np.full(n_rows, np.nan, dtype=np.float64)

    # Build group key metadata rows once
    if group_list:
        if len(group_list) == 1:
            key_records = pd.DataFrame({group_list[0]: uniques.tolist()})
        else:
            key_records = pd.DataFrame(uniques.tolist(), columns=group_list)
    else:
        key_records = pd.DataFrame(index=pd.RangeIndex(n_groups))

    results: Dict[str, pd.DataFrame] = {}
    for rcol in rank_list:
        if rcol not in df.columns:
            results[rcol] = pd.DataFrame(columns=list(group_list) + [rcol])
            continue
        r_arr = _series_to_float64(df[rcol], rcol)
        means = np.full(n_groups, np.nan, dtype=np.float64)
        for idx_pos in range(n_groups):
            g_id = present_groups[idx_pos]
            s_i = starts[idx_pos]
            e_i = ends[idx_pos]
            g_rows = order[s_i:e_i]
            r_slice = r_arr[g_rows]
            y_slice = y_vals[g_rows]
            valid_y = np.isfinite(y_slice)
            valid_r = np.isfinite(r_slice)
            # Match pandas nsmallest(k): valid ranks first, NaNs last; mean over finite y_return in top k
            # Match pandas nsmallest(k, keep='first'): strictly k rows, breaking ties by original order
            if valid_r.all():
                if r_slice.size > k:
                    top_local = np.argsort(r_slice, kind="stable")[:k]
                else:
                    top_local = np.arange(r_slice.size)
            else:
                sort_key = np.where(valid_r, r_slice, np.inf)
                top_local = np.argsort(sort_key, kind="stable")[:k]
            top_y = y_slice[top_local]
            top_valid = valid_y[top_local]
            if top_valid.any():
                means[g_id] = float(top_y[top_valid].mean()) * 100.0
        out_df = key_records.copy()
        out_df[rcol] = means
        results[rcol] = out_df

    return results


# ---------------------------------------------------------------------------
# Model Training & Inference
# ---------------------------------------------------------------------------

def build_models(n_jobs: int = -1) -> Dict[str, Any]:
    models: Dict[str, Any] = {
        "RF": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=n_jobs),
        "XGB": None,
        "LGBM": None,
        "HistGBM": HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=n_jobs),
        "Ridge": Ridge(alpha=1.0),
    }
    try:
        from xgboost import XGBRegressor

        models["XGB"] = XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, verbosity=0, n_jobs=n_jobs
        )
    except ImportError:
        del models["XGB"]

    try:
        from lightgbm import LGBMRegressor

        models["LGBM"] = LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=n_jobs
        )
    except ImportError:
        del models["LGBM"]

    return models


def _sanitize_feature_matrix(X: np.ndarray, meds: np.ndarray) -> np.ndarray:
    """Replace non-finite entries with training medians so sklearn estimators never crash."""
    if np.isfinite(X).all():
        return X
    return np.where(np.isfinite(X), X, meds)


def run_bucket(
    bucket: str,
    bdf: pd.DataFrame,
    feature_cols: Sequence[str],
    val_cutoff: str = "2025-12-31",
    val_quarters: int = 3,
    verbose: bool = True,
    models: Optional[Dict[str, Any]] = None,
    n_jobs: int = -1,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Train models for one bucket, return (predictions_df, model_results_list, importance_records)."""
    n_val_q = _coerce_int(val_quarters, "val_quarters", min_value=0)
    if bdf is None or bdf.empty or not feature_cols:
        if verbose:
            print(f"\n{'=' * 60}\n  Bucket: {str(bucket).upper()}\n  SKIP: empty input\n{'=' * 60}")
        return pd.DataFrame(), [], []

    # Deduplicate (tic, datadate) keeping last so duplicate rows cannot leak or double-count
    clean_bdf = _dedup_panel_last(bdf, ("tic", "datadate"))

    y_series = _series_to_float64(clean_bdf["y_return"], "y_return")
    valid_y_mask = np.isfinite(y_series)
    datadate_arr = clean_bdf["datadate"].astype(str).to_numpy()

    all_dates = sorted(set(datadate_arr[valid_y_mask].tolist()))
    val_end_idx: Optional[int] = None
    for i, d in enumerate(all_dates):
        if d <= val_cutoff:
            val_end_idx = i
    if val_end_idx is not None and n_val_q > 0:
        val_start_idx = max(0, val_end_idx - n_val_q + 1)
        val_dates = set(all_dates[val_start_idx : val_end_idx + 1])
    else:
        val_dates = set()

    is_val = np.array([d in val_dates for d in datadate_arr], dtype=bool)
    is_train = (~is_val) & (datadate_arr <= val_cutoff) & valid_y_mask
    is_val = is_val & valid_y_mask
    is_infer = datadate_arr > val_cutoff
    infer_dates = sorted(set(datadate_arr[is_infer].tolist()))

    train_b = clean_bdf.loc[is_train]
    val_b = clean_bdf.loc[is_val]
    infer_b = clean_bdf.loc[is_infer]

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  Bucket: {str(bucket).upper()}")
        val_date_range = f"{min(val_dates)} ~ {max(val_dates)}" if val_dates else "none"
        print(
            f"  Train: {len(train_b)} | Val: {len(val_b)} ({len(val_dates)}Q: {val_date_range}) | Infer: {len(infer_b)}"
        )
        if len(infer_b) > 0:
            print(f"  Infer dates: {infer_dates} ({len(infer_dates)}Q)")
        print(f"{'=' * 60}")

    if len(train_b) < 2 or len(infer_b) == 0:
        if verbose:
            print("  SKIP: insufficient data")
        return pd.DataFrame(), [], []

    X_train = _extract_numeric_2d(train_b, feature_cols)
    y_train = _series_to_float64(train_b["y_return"], "y_return")
    train_meds = _safe_col_medians(X_train)
    X_train = _sanitize_feature_matrix(X_train, train_meds)

    has_val = len(val_b) > 0
    if has_val:
        X_val = _sanitize_feature_matrix(_extract_numeric_2d(val_b, feature_cols), train_meds)
        y_val = _series_to_float64(val_b["y_return"], "y_return")
    else:
        X_val = None
        y_val = None

    X_infer = _sanitize_feature_matrix(_extract_numeric_2d(infer_b, feature_cols), train_meds)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val) if X_val is not None else None
    X_infer_s = scaler.transform(X_infer)

    model_pool = build_models(n_jobs=n_jobs) if models is None else dict(models)
    fitted: Dict[str, Any] = {}
    model_results: List[Dict[str, Any]] = []
    exact_mse_map: Dict[str, float] = {}
    best_name: Optional[str] = None
    best_mse = float("inf")
    best_model: Any = None

    # Single validation inference pass per model (reused for top-3 stacking selection)
    for name, model in model_pool.items():
        model.fit(X_train_s, y_train)
        fitted[name] = model
        if X_val_s is not None and y_val is not None and len(X_val_s) > 0:
            val_preds = model.predict(X_val_s)
            mse = float(mean_squared_error(y_val, val_preds))
        else:
            mse = float("inf")
        exact_mse_map[name] = mse
        model_results.append(
            {
                "bucket": bucket,
                "model": name,
                "val_mse": round(mse, 6) if math.isfinite(mse) else mse,
                "train_size": len(train_b),
                "val_size": len(val_b),
                "infer_size": len(infer_b),
            }
        )
        if verbose:
            print(f"  {name:12s}: MSE = {mse:.6f}")
        if math.isfinite(mse) and mse < best_mse:
            best_name, best_mse, best_model = name, mse, model

    # Stacking top 3 using cached exact_mse_map (zero redundant validation predictions)
    if len(fitted) >= 1 and X_val_s is not None and y_val is not None and len(X_val_s) > 0:
        sorted_m = sorted(
            [(n, exact_mse_map[n]) for n in fitted],
            key=lambda x: (x[1] if math.isfinite(x[1]) else float("inf"), x[0]),
        )
        top3 = [n for n, _ in sorted_m[:3]]
    else:
        top3 = list(fitted.keys())[:3]

    stacking: Optional[StackingRegressor] = None
    if len(train_b) >= 2 and len(top3) >= 1:
        cv_folds = min(3, len(train_b))
        stacking = StackingRegressor(
            estimators=[(n, fitted[n]) for n in top3],
            final_estimator=Ridge(alpha=1.0),
            cv=cv_folds,
            n_jobs=n_jobs,
        )
        stacking.fit(X_train_s, y_train)
        fitted["Stacking"] = stacking
        if X_val_s is not None and y_val is not None and len(X_val_s) > 0:
            stack_mse = float(mean_squared_error(y_val, stacking.predict(X_val_s)))
        else:
            stack_mse = float("inf")
        exact_mse_map["Stacking"] = stack_mse
        model_results.append(
            {
                "bucket": bucket,
                "model": "Stacking",
                "val_mse": round(stack_mse, 6) if math.isfinite(stack_mse) else stack_mse,
                "train_size": len(train_b),
                "val_size": len(val_b),
                "infer_size": len(infer_b),
            }
        )
        if verbose:
            print(f"  {'Stacking':12s}: MSE = {stack_mse:.6f}  (base: {top3})")
        if math.isfinite(stack_mse) and stack_mse < best_mse:
            best_name, best_mse, best_model = "Stacking", stack_mse, stacking

    # Fallback if validation split was empty or all validation MSEs were non-finite
    if best_model is None:
        fallback_name = "Ridge" if "Ridge" in fitted else next(iter(fitted))
        best_name = fallback_name
        best_model = fitted[fallback_name]

    if verbose:
        print(f"  >> Best: {best_name} (MSE={best_mse:.6f})")

    # Retrain base models on train + val before inference (skip redundant refit if val_b is empty)
    if has_val:
        X_full = np.vstack([X_train, X_val])
        y_full = np.concatenate([y_train, y_val])
        scaler_full = StandardScaler()
        X_full_s = scaler_full.fit_transform(X_full)
        X_infer_s = scaler_full.transform(X_infer)
        if verbose:
            print(f"  Retrained on train+val: {len(y_full)} samples")

        for name, model in fitted.items():
            if name == "Stacking":
                continue
            model.fit(X_full_s, y_full)
        if stacking is not None:
            stacking = StackingRegressor(
                estimators=[(n, fitted[n]) for n in top3],
                final_estimator=Ridge(alpha=1.0),
                cv=min(3, len(y_full)),
                n_jobs=n_jobs,
            )
            stacking.fit(X_full_s, y_full)
            fitted["Stacking"] = stacking
            if best_name == "Stacking":
                best_model = stacking

    # Predict
    infer_b = infer_b.copy()
    infer_b["tradedate"] = infer_b["datadate"].map(datadate_to_tradedate)
    infer_b["predicted_return"] = best_model.predict(X_infer_s)
    infer_b["best_model"] = best_name
    for n, m in fitted.items():
        infer_b[f"pred_{n}"] = m.predict(X_infer_s)

    # Inverse-MSE weighted ensemble using exact unrounded validation MSEs
    weights_by_model = compute_inverse_mse_weights(exact_mse_map)
    pred_cols = [f"pred_{n}" for n in fitted]
    w_arr = np.array([weights_by_model.get(n, 0.0) for n in fitted], dtype=np.float64)
    pred_mat = np.column_stack([infer_b[col].to_numpy(dtype=np.float64, copy=False) for col in pred_cols])
    infer_b["pred_ensemble_avg"] = pred_mat @ w_arr

    infer_b = infer_b.sort_values(["datadate", "predicted_return"], ascending=[True, False], kind="mergesort")

    if verbose:
        for idate in infer_dates:
            qdf = infer_b[infer_b["datadate"] == idate]
            actual_col = "y_return" in qdf.columns and qdf["y_return"].notna().any()
            print(f"\n  Ranking ({idate}, {len(qdf)} stocks):")
            for i, (_, r) in enumerate(qdf.head(10).iterrows()):
                marker = " ***" if i < 3 else ""
                actual = f"  actual={r['y_return'] * 100:+.1f}%" if actual_col and pd.notna(r.get("y_return")) else ""
                print(f"    {i + 1:2d}. {r['tic']:6s}  pred={r['predicted_return'] * 100:+6.1f}%{actual}{marker}")

    # Feature importance collection
    importance_records: List[Dict[str, Any]] = []
    feat_list = list(feature_cols)
    for name, model in fitted.items():
        if hasattr(model, "feature_importances_"):
            imp_vals = np.asarray(model.feature_importances_, dtype=np.float64)
            order_imp = np.argsort(-imp_vals, kind="mergesort")
            for rank_idx, feat_i in enumerate(order_imp, 1):
                importance_records.append(
                    {
                        "bucket": bucket,
                        "model": name,
                        "is_best": name == best_name,
                        "feature": feat_list[feat_i],
                        "importance": round(float(imp_vals[feat_i]), 6),
                        "rank": rank_idx,
                    }
                )
        elif hasattr(model, "coef_"):
            coefs = np.abs(np.ravel(model.coef_))
            total = float(coefs.sum())
            norm_coefs = coefs / total if total > 0.0 else np.zeros_like(coefs)
            order_imp = np.argsort(-norm_coefs, kind="mergesort")
            for rank_idx, feat_i in enumerate(order_imp, 1):
                importance_records.append(
                    {
                        "bucket": bucket,
                        "model": name,
                        "is_best": name == best_name,
                        "feature": feat_list[feat_i],
                        "importance": round(float(norm_coefs[feat_i]), 6),
                        "rank": rank_idx,
                    }
                )

    if best_name == "Stacking" and "Stacking" in fitted and hasattr(fitted["Stacking"], "estimators_"):
        for est in fitted["Stacking"].estimators_:
            if hasattr(est, "feature_importances_"):
                imp_vals = np.asarray(est.feature_importances_, dtype=np.float64)
                order_imp = np.argsort(-imp_vals, kind="mergesort")
                for rank_idx, feat_i in enumerate(order_imp, 1):
                    importance_records.append(
                        {
                            "bucket": bucket,
                            "model": "Stacking",
                            "is_best": True,
                            "feature": feat_list[feat_i],
                            "importance": round(float(imp_vals[feat_i]), 6),
                            "rank": rank_idx,
                        }
                    )
                break

    if verbose:
        best_imp = [r for r in importance_records if r["model"] == best_name]
        if best_imp:
            best_imp_sorted = sorted(best_imp, key=lambda x: x["importance"], reverse=True)
            print(f"\n  Top 5 Features ({best_name}):")
            for r in best_imp_sorted[:5]:
                print(f"    {r['feature']:20s} {r['importance']:.3f}")

    return infer_b, model_results, importance_records


def run_dual_ensemble(
    df: pd.DataFrame,
    bucket_preds: pd.DataFrame,
    bucket_importances: List[Dict[str, Any]],
    val_cutoff: str,
    val_quarters: int,
    alpha: float = 0.5,
    verbose: bool = True,
) -> Tuple[Optional[pd.DataFrame], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Dual model ensemble: unified global model + bucket-split models combined via rank percentiles."""
    alpha_val = _validate_alpha(alpha, "alpha")

    if verbose:
        print(f"\n{'=' * 70}")
        print("  DUAL ENSEMBLE — Stage 1: Unified Model (all stocks)")
        print(f"{'=' * 70}")

    all_sector_cols = sorted(c for c in df.columns if c.startswith("sector_") and df[c].sum() > 0)
    unified_features = FEATURE_COLS + MOMENTUM_COLS + all_sector_cols
    if verbose:
        print(
            f"  Features: {len(FEATURE_COLS)} fund + {len(MOMENTUM_COLS)} mom + {len(all_sector_cols)} sector = {len(unified_features)}"
        )

    unified_preds, unified_results, unified_importances = run_bucket(
        "unified_all", df, unified_features, val_cutoff=val_cutoff, val_quarters=val_quarters, verbose=verbose
    )

    if len(unified_preds) == 0:
        if verbose:
            print("  No unified predictions — skipping ensemble")
        return None, [], []

    dual = combine_dual_scores(bucket_preds, unified_preds, alpha=alpha_val)
    if dual.empty:
        return None, [], []

    has_actual = "y_return" in dual.columns and dual["y_return"].notna().any()

    if verbose:
        print(f"\n{'=' * 70}")
        print("  STAGE 3: Per-Bucket Top 5 Comparison")
        print("  dual_score = alpha * unified_rank_pctile + (1 - alpha) * bucket_rank_pctile")
        print(f"{'=' * 70}")

        methods = [
            ("Bucket-Split(alpha=0)", "rank_a00"),
            ("Dual alpha=0.3", "rank_a30"),
            ("Dual alpha=0.5", "rank_a50"),
            ("Dual alpha=0.7", "rank_a70"),
            ("Unified(alpha=1)", "rank_a100"),
        ]
        # Single-pass grouped top-5 report (replaces O(Q * B * M) repeated DataFrame filtering)
        grouped_pairs = dual.groupby(["datadate", "bucket"], sort=True)
        for (idate, bucket), grp in grouped_pairs:
            print(f"\n  [{str(bucket).upper()}] ({idate}, {len(grp)} stocks)")
            for method_name, rank_col in methods:
                if rank_col not in grp.columns:
                    continue
                top5 = grp.nsmallest(5, rank_col)
                if has_actual and top5["y_return"].notna().any():
                    parts = [
                        f"{r['tic']}{r['y_return'] * 100:+.0f}%" if pd.notna(r.get("y_return")) else str(r["tic"])
                        for _, r in top5.iterrows()
                    ]
                    avg_val = float(top5["y_return"].mean()) * 100.0
                    avg_s = f"avg={avg_val:+.1f}%" if math.isfinite(avg_val) else ""
                else:
                    parts = [str(t) for t in top5["tic"].tolist()]
                    avg_s = ""
                print(f"    {method_name:<22} {', '.join(parts):<50} {avg_s}")

        if has_actual:
            print(f"\n{'=' * 70}")
            print("  ALPHA SENSITIVITY (per-bucket Top 5 avg actual return)")
            print(f"{'=' * 70}")
            spy_proxy = float(dual["y_return"].dropna().mean()) * 100.0
            print(f"  {'alpha':<8} {'Label':<18} {'Top5 Avg':>10} {'SPY~':>8} {'Alpha':>8}")
            print(f"  {'-' * 54}")
            rank_cols_all = [f"rank_a{int(round(a * 100)):02d}" for a in (0.0, 0.3, 0.5, 0.7, 1.0)]
            top_k_summaries = compute_top_k_summary(dual, ("bucket", "datadate"), rank_cols_all, top_k=5)
            best_a: Optional[float] = None
            best_ret = -float("inf")
            for a in (0.0, 0.3, 0.5, 0.7, 1.0):
                rcol = f"rank_a{int(round(a * 100)):02d}"
                vals = top_k_summaries[rcol][rcol].to_numpy(dtype=np.float64)
                finite_vals = vals[np.isfinite(vals)]
                if finite_vals.size > 0:
                    overall = float(finite_vals.mean())
                    alpha_pp = overall - spy_proxy
                    label = {0.0: "Pure Bucket", 1.0: "Pure Unified"}.get(a, f"Blend {int(a * 100)}/{int((1 - a) * 100)}")
                    marker = ""
                    if overall > best_ret:
                        best_a, best_ret = a, overall
                        marker = " *"
                    print(f"  {a:<8.1f} {label:<18} {overall:>+9.1f}% {spy_proxy:>+7.1f}% {alpha_pp:>+7.1f}pp{marker}")
            if best_a is not None:
                print(f"\n  * Best alpha={best_a} on this period (in-sample, not predictive)")

        print(f"\n{'=' * 70}")
        print("  FEATURE IMPORTANCE: Unified vs Bucket Models")
        print(f"{'=' * 70}")

        u_best = sorted(
            [r for r in unified_importances if r.get("is_best")],
            key=lambda x: x["importance"],
            reverse=True,
        )
        if u_best:
            print(f"\n  {'Unified Top 10':<30} {'Importance':>10}")
            print(f"  {'-' * 42}")
            for r in u_best[:10]:
                print(f"  {r['feature']:<30} {r['importance']:.4f}")

        for bucket in DEFAULT_BUCKETS:
            b_best = sorted(
                [r for r in bucket_importances if r["bucket"] == bucket and r.get("is_best")],
                key=lambda x: x["importance"],
                reverse=True,
            )
            if b_best:
                print(f"\n  {bucket} Top 5:")
                for r in b_best[:5]:
                    print(f"    {r['feature']:<28} {r['importance']:.4f}")

    return dual, unified_results, unified_importances


def _derive_trade_tag(pred_all: pd.DataFrame) -> str:
    """Derive a filesystem-safe trade period tag from predictions without None.replace crashes."""
    if "tradedate" in pred_all.columns:
        non_null_td = pred_all["tradedate"].dropna()
        if not non_null_td.empty:
            return str(non_null_td.max()).replace("-", "")
    if "datadate" in pred_all.columns:
        real_dates = pred_all["datadate"][~pred_all["datadate"].isin(_SYNTHETIC_DATES)].dropna()
        if not real_dates.empty:
            mapped = datadate_to_tradedate(str(real_dates.max()))
            if mapped:
                return mapped.replace("-", "")
    return pd.Timestamp.now().strftime("%Y%m%d")


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-bucket ML stock selection")
    parser.add_argument("--db", default=os.path.join(_project_root, "data", "finrl_trading.db"))
    parser.add_argument(
        "--universe",
        default=None,
        help="Filter to a stock universe: sp500, nasdaq100, or path to CSV with 'tickers' column",
    )
    parser.add_argument("--val-cutoff", default="2025-12-31", help="Validation end date (last val quarter)")
    parser.add_argument("--val-quarters", type=int, default=3, help="Number of validation quarters (default: 3)")
    parser.add_argument("--output-dir", default=os.path.join(_project_root, "data"))
    parser.add_argument(
        "--latest-snapshot",
        action="store_true",
        help="Inference using latest available filing per ticker (fill missing with previous quarter)",
    )
    parser.add_argument(
        "--mixed-vintage",
        action="store_true",
        help="Inference: use latest available datadate per current universe members (mix Q4/Q1)",
    )
    parser.add_argument(
        "--ref-date",
        default=None,
        help="Reference date for actual return calculation in latest-snapshot mode (default: last quarter end)",
    )
    parser.add_argument("--end-date", default=None, help="End date for return calculation (default: today)")
    parser.add_argument(
        "--infer-date",
        default=None,
        help="Only infer on this specific datadate (e.g. 2025-12-31). Default: all quarters after val-cutoff",
    )
    parser.add_argument(
        "--dual-ensemble",
        action="store_true",
        help="Run dual model ensemble: unified + bucket-split combined via rank percentiles",
    )
    parser.add_argument(
        "--ensemble-alpha",
        type=float,
        default=0.5,
        help="Ensemble weight: alpha*unified + (1-alpha)*bucket (default: 0.5)",
    )
    parser.add_argument(
        "--mixed-alpha",
        action="store_true",
        help="Per-bucket optimal alpha: growth_tech=0, cyclical=0.7, real_assets=1.0, defensive=1.0",
    )
    parser.add_argument(
        "--unified-only",
        action="store_true",
        help="Skip per-bucket split; train single unified model and rank all stocks together",
    )
    args = parser.parse_args()
    ensemble_alpha = _validate_alpha(args.ensemble_alpha, "ensemble_alpha")

    universe_name = (args.universe or "sp500").lower()

    conn = sqlite3.connect(args.db)
    _feat_sql = ", ".join(FEATURE_COLS)
    try:
        df = pd.read_sql(
            f"""SELECT ticker as tic, datadate, gsector, adj_close_q, trade_price,
               filing_date, accepted_date,
               {_feat_sql}, y_return
               FROM fundamental_data ORDER BY ticker, datadate""",
            conn,
        )
    finally:
        conn.close()

    if args.universe:
        if args.universe.lower() == "nasdaq100":
            from data.data_fetcher import fetch_nasdaq100_tickers

            univ = fetch_nasdaq100_tickers()
            univ_tickers = set(univ["tickers"].tolist())
        elif args.universe.lower() == "sp500":
            from data.data_fetcher import fetch_sp500_tickers

            univ = fetch_sp500_tickers()
            univ_tickers = set(univ["tickers"].tolist())
        elif os.path.exists(args.universe):
            univ_tickers = set(pd.read_csv(args.universe)["tickers"].tolist())
        else:
            raise ValueError(f"Unknown universe: {args.universe}")
        before = len(df)
        df = df[df["tic"].isin(univ_tickers)].copy()
        print(f"Universe filter ({args.universe}): {before} -> {len(df)} records ({df['tic'].nunique()} tickers)")

    print(f"Loaded {len(df)} records, {df['tic'].nunique()} tickers")
    print(f"Date range: {df['datadate'].min()} ~ {df['datadate'].max()}")
    print(f"Val cutoff: {args.val_cutoff}")

    hist_csv = os.path.join(_project_root, "data", f"{universe_name}_historical_constituents.csv")
    _hist_df: Optional[pd.DataFrame] = None
    if os.path.exists(hist_csv):
        _hist_df = pd.read_csv(hist_csv)
    else:
        print(f"WARNING: {hist_csv} not found — point-in-time filtering will be skipped for {universe_name.upper()}")

    df = df.sort_values(["tic", "datadate"], kind="mergesort").copy()
    df["adj_close_q"] = pd.to_numeric(df["adj_close_q"], errors="coerce")
    df["trade_price"] = pd.to_numeric(df["trade_price"], errors="coerce")

    today = date.today()
    null_tp_mask = df["trade_price"].isna()
    if null_tp_mask.any():
        import yfinance as yf

        null_tickers = df.loc[null_tp_mask, "tic"].unique().tolist()
        print(f"Filling {int(null_tp_mask.sum())} NULL trade_price ({len(null_tickers)} tickers) with today's price ...")
        yf_tickers = [t.replace(".", "-") for t in null_tickers]
        try:
            px = yf.download(
                yf_tickers,
                start=(today - timedelta(days=5)).isoformat(),
                end=(today + timedelta(days=1)).isoformat(),
                auto_adjust=True,
                progress=False,
            )
            close = px["Close"] if isinstance(px.columns, pd.MultiIndex) else px[["Close"]]
            price_map: Dict[str, float] = {}
            for tic in null_tickers:
                yf_t = tic.replace(".", "-")
                if yf_t in close.columns:
                    s = close[yf_t].dropna()
                    if len(s) > 0:
                        price_map[tic] = float(s.iloc[-1])
            if price_map:
                mapped_px = df.loc[null_tp_mask, "tic"].map(price_map)
                fill_mask = null_tp_mask & mapped_px.notna()
                df.loc[fill_mask, "trade_price"] = mapped_px.loc[fill_mask]
            print(f"  Filled {len(price_map)}/{len(null_tickers)} tickers with today's price")
        except Exception as e:
            print(f"  WARNING: yfinance download failed: {e}")

    if args.mixed_vintage:
        import yfinance as yf

        infer_rows = df[df["datadate"] > args.val_cutoff]
        latest_infer = infer_rows.sort_values(["tic", "datadate"], kind="mergesort").drop_duplicates(
            subset="tic", keep="last"
        )
        stale_latest = latest_infer.loc[latest_infer["trade_price"].notna()]
        if not stale_latest.empty:
            print(f"Mixed-vintage: aligning {len(stale_latest)} tickers' trade_price to today's price ...")
            yf_mv = [t.replace(".", "-") for t in stale_latest["tic"].tolist()]
            try:
                px_mv = yf.download(
                    yf_mv,
                    start=(today - timedelta(days=5)).isoformat(),
                    end=(today + timedelta(days=1)).isoformat(),
                    auto_adjust=True,
                    progress=False,
                )
                close_mv = px_mv["Close"] if isinstance(px_mv.columns, pd.MultiIndex) else px_mv[["Close"]]
                mv_price_map: Dict[str, float] = {}
                for tic in stale_latest["tic"].tolist():
                    yf_t = tic.replace(".", "-")
                    if yf_t in close_mv.columns:
                        s = close_mv[yf_t].dropna()
                        if len(s) > 0:
                            mv_price_map[tic] = float(s.iloc[-1])
                if mv_price_map:
                    target_vals = stale_latest["tic"].map(mv_price_map)
                    valid_target = target_vals.notna()
                    df.loc[stale_latest.index[valid_target], "trade_price"] = target_vals.loc[valid_target]
                print(f"  Aligned {len(mv_price_map)}/{len(stale_latest)} tickers")
            except Exception as e:
                print(f"  WARNING: yfinance download failed: {e}")

    # Vectorized panel momentum (warning-free, inf-safe)
    df = compute_panel_momentum(df)

    pre_accel_feats = [c for c in FEATURE_COLS + MOMENTUM_COLS if c != "ret_accel"]
    # Fit imputation & winsorization strictly on training rows (datadate <= val_cutoff) to prevent leakage
    train_fit_mask = (df["datadate"] <= args.val_cutoff) & df["y_return"].notna()
    df, _ = prepare_ml_features(df, pre_accel_feats + ["ret_accel"], fit_mask=train_fit_mask)
    print(f"Added {len(MOMENTUM_COLS)} momentum features: {MOMENTUM_COLS}")

    # Safe sector-to-bucket mapping (handles NaN/pd.NA/whitespace without crashing)
    df["bucket"] = map_sectors_to_buckets(df["gsector"])
    unmapped = df[df["bucket"].isna()]["gsector"].unique()
    if len(unmapped) > 0:
        print(f"WARNING: unmapped sectors: {unmapped}")
    df = df[df["bucket"].notna()].copy()

    if args.latest_snapshot:
        import requests
        from data.data_fetcher import FMPFetcher

        if universe_name == "nasdaq100":
            from data.data_fetcher import fetch_nasdaq100_tickers

            univ_snap = fetch_nasdaq100_tickers()
        else:
            from data.data_fetcher import fetch_sp500_tickers

            univ_snap = fetch_sp500_tickers()
        univ_tickers = set(univ_snap["tickers"].tolist()) if univ_snap is not None else set()
        print(f"\nLatest-snapshot mode: {len(univ_tickers)} current {universe_name.upper()} tickers")

        ref_date = pd.Timestamp(args.ref_date) if args.ref_date else pd.Timestamp("2026-03-31")
        end_date = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(date.today())

        train_part = df[df["datadate"] <= args.val_cutoff].copy()
        eligible = df[(df["tic"].isin(univ_tickers)) & (df["datadate"] <= ref_date.strftime("%Y-%m-%d"))]
        latest_snap = eligible.sort_values(["tic", "datadate"], kind="mergesort").drop_duplicates(
            subset="tic", keep="last"
        ).copy()
        latest_snap["datadate"] = "latest"

        if not latest_snap.empty:
            snapshot_df = latest_snap.reset_index(drop=True)
            fmp = FMPFetcher()
            all_tickers_list = snapshot_df["tic"].unique().tolist()
            dl_start = (ref_date - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
            dl_end = (end_date + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            print(f"  Ref: {ref_date.strftime('%Y-%m-%d')} -> End: {end_date.strftime('%Y-%m-%d')}")
            print(f"  Downloading prices via FMP for {len(all_tickers_list)} tickers ...")

            all_close: Dict[str, pd.Series] = {}
            for i, tic in enumerate(all_tickers_list):
                try:
                    url = f"{fmp.base_url}/historical-price-eod/full?symbol={tic}&from={dl_start}&to={dl_end}&apikey={fmp.api_key}"
                    resp = requests.get(url, timeout=10)
                    resp.raise_for_status()
                    data = resp.json()
                    rows = data.get("historical", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                    if rows:
                        s = pd.Series(
                            {pd.Timestamp(r["date"]): r["adjClose"] if "adjClose" in r else r["close"] for r in rows}
                        ).sort_index()
                        if len(s) > 0:
                            all_close[tic] = s
                except Exception:
                    pass
                if (i + 1) % 100 == 0:
                    print(f"    {i + 1}/{len(all_tickers_list)} done ...")

            print(f"  Got prices for {len(all_close)} / {len(all_tickers_list)} tickers")

            y_returns: Dict[str, float] = {}
            for tic in snapshot_df["tic"].unique():
                if tic not in all_close:
                    continue
                series = all_close[tic]
                mask_ref = series.index >= ref_date
                if not mask_ref.any():
                    continue
                p_ref = float(series[mask_ref].iloc[0])
                mask_end = series.index >= end_date
                p_end = float(series[mask_end].iloc[0]) if mask_end.any() else float(series.iloc[-1])
                if p_ref > 0.0 and p_end > 0.0 and math.isfinite(p_ref) and math.isfinite(p_end):
                    y_returns[tic] = float(math.log(p_end / p_ref))

            snapshot_df["y_return"] = snapshot_df["tic"].map(y_returns)
            filled = int(snapshot_df["y_return"].notna().sum())
            print(f"  Snapshot: {len(snapshot_df)} tickers, y_return filled: {filled}")
            df = pd.concat([train_part, snapshot_df], ignore_index=True)

    if args.mixed_vintage:
        if _hist_df is not None:
            hist_sorted = _hist_df.copy()
            hist_sorted["_dt"] = pd.to_datetime(hist_sorted["date"], errors="coerce")
            hist_sorted = hist_sorted.dropna(subset=["_dt"]).sort_values("_dt", kind="mergesort")
            latest_members = (
                {t.strip() for t in str(hist_sorted.iloc[-1]["tickers"]).split(",") if t.strip()}
                if not hist_sorted.empty
                else set()
            )
        else:
            print(f"  No historical CSV for {universe_name.upper()}, fetching current members from API...")
            if universe_name == "nasdaq100":
                from data.data_fetcher import fetch_nasdaq100_tickers

                _mv_snap = fetch_nasdaq100_tickers()
            else:
                from data.data_fetcher import fetch_sp500_tickers

                _mv_snap = fetch_sp500_tickers()
            latest_members = set(_mv_snap["tickers"].tolist()) if _mv_snap is not None else set()

        train_val_part = df[df["datadate"] <= args.val_cutoff].copy()
        infer_part = df[(df["datadate"] > args.val_cutoff) & (df["tic"].isin(latest_members))].copy()
        infer_part = infer_part.sort_values(["tic", "datadate"], kind="mergesort").drop_duplicates(
            subset="tic", keep="last"
        )
        infer_part["data_vintage"] = infer_part["datadate"].map(
            lambda d: "Q1_2026" if d >= "2026-03-01" else "Q4_2025"
        )
        n_q1 = int((infer_part["data_vintage"] == "Q1_2026").sum())
        n_q4 = int((infer_part["data_vintage"] == "Q4_2025").sum())
        print(f"\nMixed-vintage mode: {len(infer_part)} current {universe_name.upper()} tickers for inference")
        print(f"  Q1 2026 (early reporters): {n_q1}")
        print(f"  Q4 2025 (not yet reported): {n_q4}")
        infer_part["original_datadate"] = infer_part["datadate"]
        infer_part["datadate"] = "mixed"
        df = pd.concat([train_val_part, infer_part], ignore_index=True)

    if args.infer_date and not args.mixed_vintage:
        before = len(df)
        df = df[(df["datadate"] <= args.val_cutoff) | (df["datadate"] == args.infer_date)].copy()
        print(f"Infer-date filter: keep only {args.infer_date} for inference ({before} -> {len(df)} records)")

    if _hist_df is not None:
        print(f"\nPoint-in-time {universe_name.upper()} filter:")
        df = filter_point_in_time_universe(
            df,
            _hist_df,
            universe_name=universe_name,
            val_cutoff=args.val_cutoff,
            verbose=True,
        )
    else:
        print(f"\nSkipping point-in-time filter (no historical constituents for {universe_name.upper()})")

    # Sub-sector indicator features
    sector_dummies = pd.get_dummies(df["gsector"].astype("string").fillna("UNKNOWN"), prefix="sector", dtype=float)
    df = pd.concat([df, sector_dummies], axis=1)

    # ---- Unified-only mode ----
    if args.unified_only:
        all_sector_cols = sorted(c for c in df.columns if c.startswith("sector_") and df[c].sum() > 0)
        unified_features = FEATURE_COLS + MOMENTUM_COLS + all_sector_cols
        print(
            f"\n  [Unified-only mode]: {len(FEATURE_COLS)} fundamental + {len(MOMENTUM_COLS)} momentum + {len(all_sector_cols)} sector = {len(unified_features)} features"
        )
        pred_all, all_model_results, all_importances = run_bucket(
            "unified_all", df, unified_features, val_cutoff=args.val_cutoff, val_quarters=args.val_quarters
        )
        if len(pred_all) == 0:
            print("\nNo predictions generated.")
            return

        pred_all["rank_best"] = pred_all.groupby("datadate")["predicted_return"].rank(ascending=False).round().astype("Int64")
        pred_all["rank_ensemble"] = pred_all.groupby("datadate")["pred_ensemble_avg"].rank(ascending=False).round().astype("Int64")

        os.makedirs(args.output_dir, exist_ok=True)
        prefix = f"{args.universe}_" if args.universe else "sp500_"
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        trade_tag = _derive_trade_tag(pred_all)

        pred_path = os.path.join(args.output_dir, f"{prefix}ml_unified_predictions_{trade_tag}_{timestamp}.csv")
        pred_all.to_csv(pred_path, index=False)
        print(f"\nSaved: {pred_path} ({len(pred_all)} stocks)")

        excel_path = os.path.join(args.output_dir, f"{prefix}ml_dashboard_{trade_tag}_{timestamp}.xlsx")
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            pred_all.sort_values("rank_best").to_excel(writer, sheet_name="Rankings", index=False)
            pd.DataFrame(all_model_results).to_excel(writer, sheet_name="Models", index=False)
            if all_importances:
                pd.DataFrame(all_importances).to_excel(writer, sheet_name="Features", index=False)
        print(f"Saved: {excel_path}")
        return

    # ---- Per-bucket pipeline ----
    all_preds: List[pd.DataFrame] = []
    all_model_results: List[Dict[str, Any]] = []
    all_importances: List[Dict[str, Any]] = []

    for bucket in DEFAULT_BUCKETS:
        bdf = df[df["bucket"] == bucket].copy()
        sector_cols = [c for c in bdf.columns if c.startswith("sector_") and bdf[c].sum() > 0]
        bucket_features = FEATURE_COLS + MOMENTUM_COLS + sector_cols
        print(
            f"\n  [Features for {bucket}]: {len(FEATURE_COLS)} fundamental + {len(MOMENTUM_COLS)} momentum + {len(sector_cols)} sector = {len(bucket_features)} features"
        )
        preds, results, importances = run_bucket(
            bucket, bdf, bucket_features, val_cutoff=args.val_cutoff, val_quarters=args.val_quarters
        )
        if len(preds) > 0:
            all_preds.append(preds)
        all_model_results.extend(results)
        all_importances.extend(importances)

    if not all_preds:
        print("\nNo predictions generated.")
        return

    pred_all = pd.concat(all_preds, ignore_index=True)
    pred_all["rank_best"] = pred_all.groupby(["bucket", "datadate"])["predicted_return"].rank(ascending=False).round().astype("Int64")
    pred_all["rank_ensemble"] = pred_all.groupby(["bucket", "datadate"])["pred_ensemble_avg"].rank(ascending=False).round().astype("Int64")

    if args.ref_date and not args.latest_snapshot:
        import yfinance as yf

        ref_dt = pd.Timestamp(args.ref_date)
        end_dt = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(date.today())
        infer_mask = pred_all["datadate"].map(
            lambda d: d in _SYNTHETIC_DATES or (isinstance(d, str) and d > args.val_cutoff)
        )
        infer_tickers = pred_all.loc[infer_mask, "tic"].unique().tolist()
        if infer_tickers:
            print(
                f"\n  Calculating actual returns: {ref_dt.date()} -> {end_dt.date()} for {len(infer_tickers)} tickers ..."
            )
            yf_tickers = [t.replace(".", "-") for t in infer_tickers] + ["SPY"]
            dl_start = (ref_dt - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            dl_end = (end_dt + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            try:
                px = yf.download(yf_tickers, start=dl_start, end=dl_end, auto_adjust=True, progress=False)
                close = px["Close"] if isinstance(px.columns, pd.MultiIndex) else px[["Close"]]
                buy_dates = close.loc[ref_dt.strftime("%Y-%m-%d") :].index
                sell_dates = close.loc[: end_dt.strftime("%Y-%m-%d")].index
                if len(buy_dates) > 0 and len(sell_dates) > 0:
                    buy_d = buy_dates[0]
                    sell_d = sell_dates[-1]
                    y_rets: Dict[str, float] = {}
                    for tic in infer_tickers:
                        yf_t = tic.replace(".", "-")
                        if yf_t in close.columns:
                            try:
                                p_buy = float(close.loc[buy_d, yf_t])
                                p_sell = float(close.loc[sell_d, yf_t])
                                if math.isfinite(p_buy) and math.isfinite(p_sell) and p_buy > 0.0:
                                    y_rets[tic] = (p_sell / p_buy) - 1.0
                            except Exception:
                                pass
                    pred_all.loc[infer_mask, "y_return"] = pred_all.loc[infer_mask, "tic"].map(y_rets)
                    filled = int(pred_all.loc[infer_mask, "y_return"].notna().sum())
                    spy_ret = ""
                    if "SPY" in close.columns:
                        try:
                            pb_s = float(close.loc[buy_d, "SPY"])
                            ps_s = float(close.loc[sell_d, "SPY"])
                            if pb_s > 0.0 and math.isfinite(ps_s):
                                spy_ret = f" (SPY: {(ps_s / pb_s - 1.0) * 100:+.1f}%)"
                        except Exception:
                            pass
                    print(f"  Actual returns filled: {filled}/{len(infer_tickers)}{spy_ret}")
            except Exception as e:
                print(f"  WARNING: yfinance download failed: {e}")

    os.makedirs(args.output_dir, exist_ok=True)
    prefix = f"{args.universe}_" if args.universe else "sp500_"
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    trade_tag = _derive_trade_tag(pred_all)

    pred_path = os.path.join(args.output_dir, f"{prefix}ml_bucket_predictions_{trade_tag}_{timestamp}.csv")
    pred_all.to_csv(pred_path, index=False)
    print(f"\nSaved: {pred_path} ({len(pred_all)} stocks)")

    model_path = os.path.join(args.output_dir, f"{prefix}ml_bucket_model_results_{trade_tag}_{timestamp}.csv")
    pd.DataFrame(all_model_results).to_csv(model_path, index=False)

    if all_importances:
        imp_df = pd.DataFrame(all_importances).sort_values(["bucket", "model", "rank"])
        imp_path = os.path.join(args.output_dir, f"{prefix}ml_feature_importance_{trade_tag}_{timestamp}.csv")
        imp_df.to_csv(imp_path, index=False)
        print(f"Saved: {imp_path} ({len(imp_df)} rows)")
    print(f"Saved: {model_path} ({len(all_model_results)} rows)")

    excel_path = os.path.join(args.output_dir, f"{prefix}ml_dashboard_{trade_tag}_{timestamp}.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        pred_all.sort_values("rank_best").to_excel(writer, sheet_name="Rankings", index=False)
        pd.DataFrame(all_model_results).to_excel(writer, sheet_name="Models", index=False)
        if all_importances:
            pd.DataFrame(all_importances).to_excel(writer, sheet_name="Features", index=False)
    print(f"Saved: {excel_path}")

    if args.dual_ensemble:
        dual_result, _, _ = run_dual_ensemble(
            df, pred_all, all_importances, args.val_cutoff, args.val_quarters, ensemble_alpha
        )
        if dual_result is not None:
            dual_path = os.path.join(args.output_dir, f"{prefix}ml_dual_ensemble_{trade_tag}_{timestamp}.csv")
            dual_result.to_csv(dual_path, index=False)
            print(f"\nSaved dual ensemble: {dual_path} ({len(dual_result)} stocks)")

    if args.mixed_alpha:
        bucket_alpha = {
            "growth_tech": 0.0,
            "cyclical": 0.7,
            "real_assets": 1.0,
            "defensive": 1.0,
        }
        needs_unified = any(a > 0 for a in bucket_alpha.values())
        unified_preds_df = pd.DataFrame()
        if needs_unified:
            all_sector_cols = sorted(c for c in df.columns if c.startswith("sector_") and df[c].sum() > 0)
            unified_features = FEATURE_COLS + MOMENTUM_COLS + all_sector_cols
            unified_preds_df, _, _ = run_bucket(
                "unified_all", df, unified_features, val_cutoff=args.val_cutoff, val_quarters=args.val_quarters
            )
        if len(unified_preds_df) == 0 and needs_unified:
            bucket_alpha = {b: 0.0 for b in bucket_alpha}

        u_slim = (
            unified_preds_df[["tic", "datadate", "predicted_return"]].rename(
                columns={"predicted_return": "unified_pred"}
            )
            if len(unified_preds_df) > 0
            else pd.DataFrame()
        )
        mixed = pred_all.copy().rename(columns={"predicted_return": "bucket_pred"})
        if not u_slim.empty:
            mixed = mixed.merge(u_slim, on=["tic", "datadate"], how="left")
        else:
            mixed["unified_pred"] = mixed["bucket_pred"]

        mixed["bucket_pctile"] = mixed.groupby(["bucket", "datadate"])["bucket_pred"].rank(pct=True)
        mixed["unified_pctile"] = mixed.groupby(["bucket", "datadate"])["unified_pred"].rank(pct=True)

        b_p = _series_to_float64(mixed["bucket_pctile"], "bucket_pctile")
        u_p = _series_to_float64(mixed["unified_pctile"], "unified_pctile")
        u_fill = np.where(np.isfinite(u_p), u_p, b_p)
        mixed_score = np.zeros(len(mixed), dtype=np.float64)
        applied_alpha = np.zeros(len(mixed), dtype=np.float64)
        for bucket, a_w in bucket_alpha.items():
            mask = (mixed["bucket"] == bucket).to_numpy()
            mixed_score[mask] = a_w * u_fill[mask] + (1.0 - a_w) * b_p[mask]
            applied_alpha[mask] = a_w

        mixed["mixed_score"] = mixed_score
        mixed["applied_alpha"] = applied_alpha
        mixed["rank_mixed"] = mixed.groupby(["bucket", "datadate"])["mixed_score"].rank(ascending=False).round().astype("Int64")
        mixed["score_uniform"] = 0.5 * u_fill + 0.5 * b_p
        mixed["rank_uniform"] = mixed.groupby(["bucket", "datadate"])["score_uniform"].rank(ascending=False).round().astype("Int64")

        mixed_path = os.path.join(args.output_dir, f"{prefix}ml_mixed_alpha_{trade_tag}_{timestamp}.csv")
        mixed.to_csv(mixed_path, index=False)
        print(f"\nSaved: {mixed_path} ({len(mixed)} stocks)")


if __name__ == "__main__":
    main()
