"""
Data Processor Module
====================

Handles data preprocessing and feature engineering:
- Fundamental data processing
- Price data processing
- Feature engineering for ML models
- Data quality checks and cleaning
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def _contiguous_group_bounds(
    df: pd.DataFrame,
    col: str = "gvkey",
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """
    Detect whether ``df[col]`` is grouped in contiguous runs and return
    ``(is_contiguous, starts, ends)`` in O(N) without building a groupby index.
    """
    n = len(df)
    if n == 0:
        return True, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    codes, uniques = pd.factorize(df[col], sort=False)
    if len(uniques) == 0 or not bool((codes >= 0).all()):
        return False, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    if len(uniques) == 1:
        return True, np.array([0], dtype=np.int64), np.array([n], dtype=np.int64)

    if not bool(np.all(codes[:-1] <= codes[1:])):
        return False, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    changes = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    n_groups = changes.size + 1
    starts = np.empty(n_groups, dtype=np.int64)
    ends = np.empty(n_groups, dtype=np.int64)
    starts[0] = 0
    starts[1:] = changes
    ends[:-1] = changes
    ends[-1] = n
    return True, starts, ends


def _grouped_pct_change_contiguous(
    vals: np.ndarray,
    starts: np.ndarray,
) -> np.ndarray:
    """Compute per-group simple percentage change on a contiguous 1D float64 array."""
    n = vals.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return out

    prev = vals[:-1]
    curr = vals[1:]
    valid = np.isfinite(curr) & np.isfinite(prev) & (prev > 0.0)
    if starts.size > 0:
        valid[starts[1:] - 1] = False
    safe_prev = np.where(valid, prev, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.where(valid, (curr - prev) / safe_prev, np.nan)
    out[1:] = np.where(np.isfinite(ret), ret, np.nan)
    return out


def _grouped_rolling_mean_contiguous(
    vals: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    period: int,
) -> np.ndarray:
    """Exact per-group rolling mean via one flat Cython pass + group-boundary masking."""
    n = vals.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = pd.Series(vals, copy=False).rolling(window=period, min_periods=period).mean().to_numpy(copy=True)
    pm1 = period - 1
    if pm1 > 0:
        for s, e in zip(starts.tolist(), ends.tolist()):
            hi = s + pm1
            if hi > e:
                hi = e
            if hi > s:
                out[s:hi] = np.nan
    return out


def _grouped_rolling_std_contiguous(
    vals: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    period: int,
) -> np.ndarray:
    """Exact per-group rolling std (ddof=1) via one flat Cython pass + group-boundary masking."""
    n = vals.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = pd.Series(vals, copy=False).rolling(window=period, min_periods=period).std().to_numpy(copy=True)
    pm1 = period - 1
    if pm1 > 0:
        for s, e in zip(starts.tolist(), ends.tolist()):
            hi = s + pm1
            if hi > e:
                hi = e
            if hi > s:
                out[s:hi] = np.nan
    return out


def _is_sorted_by_group_and_date(df: pd.DataFrame) -> bool:
    """Fast O(N) check whether ``df`` is already sorted by ``(gvkey, datadate)``."""
    n = len(df)
    if n <= 1:
        return True
    is_contig, starts, _ = _contiguous_group_bounds(df, "gvkey")
    if not is_contig:
        return False
    dt = df["datadate"]
    if not pd.api.types.is_datetime64_any_dtype(dt.dtype):
        return False
    dt_i8 = dt.to_numpy(dtype="int64", copy=False)
    if dt_i8.size <= 1:
        return True
    if starts.size > 1:
        same_g = np.ones(n - 1, dtype=bool)
        same_g[starts[1:] - 1] = False
        return bool(np.all(dt_i8[1:][same_g] >= dt_i8[:-1][same_g]))
    return bool(np.all(dt_i8[1:] >= dt_i8[:-1]))


def _grouped_ewm_mean_contiguous(
    vals: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    span: int,
    *,
    _pows_cache: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
) -> np.ndarray:
    """
    Exact per-group EWM mean (``adjust=True``, pandas default) on a contiguous 1D
    float64 array using one flat Cython pass + exact closed-form boundary reset
    when NaN-free and well-conditioned, falling back to per-slice Cython EWM otherwise.
    """
    n = vals.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    has_nan = bool(np.isnan(vals).any())
    if not has_nan:
        abs_v = np.abs(vals)
        max_v = float(abs_v.max())
        min_v = float(abs_v.min())
        well_conditioned = (max_v == 0.0) or (min_v > 0.0 and max_v / min_v <= 1e6)
    else:
        well_conditioned = False

    if not well_conditioned:
        out = np.empty(n, dtype=np.float64)
        for s, e in zip(starts.tolist(), ends.tolist()):
            if e > s:
                out[s:e] = pd.Series(vals[s:e], copy=False).ewm(span=span).mean().to_numpy(copy=False)
        return out

    alpha = 2.0 / (span + 1.0)
    beta = 1.0 - alpha
    flat = pd.Series(vals, copy=False).ewm(span=span).mean().to_numpy(copy=False)
    out = flat.copy()

    s_list = starts.tolist()
    e_list = ends.tolist()
    if len(s_list) <= 1:
        return out

    local_cache = _pows_cache if _pows_cache is not None else {}
    for idx in range(1, len(s_list)):
        s = s_list[idx]
        e = e_list[idx]
        length = e - s
        if length <= 0:
            continue
        one_minus_bs = 1.0 - (beta ** s)
        cache_key = (span, length)
        base_r = local_cache.get(cache_key)
        if base_r is None:
            k = np.arange(1, length + 1, dtype=np.float64)
            bk1 = beta ** k
            base_r = bk1 / (1.0 - bk1)
            if len(local_cache) < 64:
                local_cache[cache_key] = base_r
        prev_e = flat[s - 1]
        seg = out[s:e]
        seg += (base_r * one_minus_bs) * (seg - prev_e)

    return out


class DataProcessor:
    """Data processor for fundamental and price data."""

    def __init__(self, data_dir: str = "./data"):
        """
        Initialize data processor.

        Args:
            data_dir: Base directory for data files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def process_fundamental_data(
        self,
        raw_fundamentals_path: str,
        processed_path: str = None,
    ) -> pd.DataFrame:
        """
        Process raw fundamental data into ML-ready format.

        Args:
            raw_fundamentals_path: Path to raw fundamental data
            processed_path: Path to save processed data (optional)

        Returns:
            Processed fundamental data DataFrame
        """
        logger.info(f"Processing fundamental data from {raw_fundamentals_path}")

        df = pd.read_csv(raw_fundamentals_path)
        logger.info(f"Loaded {len(df)} raw fundamental records")

        df = self._clean_fundamental_data(df)
        df = self._engineer_fundamental_features(df)
        df = self._handle_missing_values(df)

        if processed_path:
            processed_path = Path(processed_path)
            processed_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(processed_path, index=False)
            logger.info(f"Saved processed data to {processed_path}")

        logger.info(f"Processed {len(df)} fundamental records")
        return df

    def _clean_fundamental_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean fundamental data."""
        df = df.copy()

        # Convert date column before deduplicating so mixed string formats collapse cleanly
        df["datadate"] = pd.to_datetime(df["datadate"])
        df = df.drop_duplicates(subset=["gvkey", "datadate"])

        # Filter finite strictly-positive prices and adjustment factors
        prccd = df["prccd"].to_numpy(dtype=np.float64, copy=False)
        ajexdi = df["ajexdi"].to_numpy(dtype=np.float64, copy=False)
        valid = np.isfinite(prccd) & (prccd > 0.0) & np.isfinite(ajexdi) & (ajexdi > 0.0)
        df = df.loc[valid].copy()

        df["adj_price"] = df["prccd"] / df["ajexdi"]
        return df

    def _engineer_fundamental_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer fundamental features for ML models."""
        df = df.copy()

        # Profitability ratio guarded against zero / non-finite revenue
        if "revenue" in df.columns and "net_income" in df.columns:
            rev = df["revenue"].to_numpy(dtype=np.float64, copy=False)
            ni = df["net_income"].to_numpy(dtype=np.float64, copy=False)
            valid_rev = np.isfinite(rev) & (rev != 0.0) & np.isfinite(ni)
            safe_rev = np.where(valid_rev, rev, 1.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                pm = np.where(valid_rev, ni / safe_rev, np.nan)
            df["profit_margin"] = np.where(np.isfinite(pm), pm, np.nan)

        # Sort once by (gvkey, datadate) only if not already in contiguous sorted order
        if not _is_sorted_by_group_and_date(df):
            df = df.sort_values(["gvkey", "datadate"], kind="mergesort")
        adj_vals = df["adj_price"].to_numpy(dtype=np.float64, copy=False)
        is_contig, starts, ends = _contiguous_group_bounds(df, "gvkey")

        if is_contig:
            df["price_growth_qtr"] = _grouped_pct_change_contiguous(adj_vals, starts)
            df["price_volatility_4q"] = _grouped_rolling_std_contiguous(adj_vals, starts, ends, 4)
        else:
            growth = np.full(len(df), np.nan, dtype=np.float64)
            vol4 = np.full(len(df), np.nan, dtype=np.float64)
            codes, _ = pd.factorize(df["gvkey"], sort=False)
            for g_idx in range(int(codes.max()) + 1 if codes.size > 0 else 0):
                pos = np.flatnonzero(codes == g_idx)
                if pos.size == 0:
                    continue
                g_vals = adj_vals[pos]
                s_g = pd.Series(g_vals, copy=False)
                growth[pos[1:]] = s_g.pct_change(fill_method=None).to_numpy(copy=False)[1:]
                vol4[pos] = s_g.rolling(4).std().to_numpy(copy=False)
            df["price_growth_qtr"] = growth
            df["price_volatility_4q"] = vol4

        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in fundamental data using vectorized median imputation."""
        df = df.copy()

        missing_threshold = 0.5
        missing_ratios = df.isnull().mean()
        columns_to_drop = missing_ratios[missing_ratios > missing_threshold].index
        if len(columns_to_drop) > 0:
            df = df.drop(columns=columns_to_drop)

        logger.info(f"Dropped {len(columns_to_drop)} columns with >{missing_threshold*100}% missing values")

        numeric_columns = df.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) == 0:
            return df

        if "sector" in df.columns:
            # Vectorized Cython median transform (zero Python lambda callbacks)
            sector_medians = df.groupby("sector", observed=True)[numeric_columns].transform("median")
            filled = df[numeric_columns].fillna(sector_medians)
            # Fallback to global column median when an entire sector or sector label is NaN
            if filled.isnull().any().any():
                filled = filled.fillna(filled.median())
            df[numeric_columns] = filled
        else:
            df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())

        return df

    def process_price_data(
        self,
        raw_prices_path: str,
        processed_path: str = None,
    ) -> pd.DataFrame:
        """
        Process raw price data into ML-ready format.

        Args:
            raw_prices_path: Path to raw price data
            processed_path: Path to save processed data (optional)

        Returns:
            Processed price data DataFrame
        """
        logger.info(f"Processing price data from {raw_prices_path}")

        df = pd.read_csv(raw_prices_path)
        logger.info(f"Loaded {len(df)} raw price records")

        df = self._clean_price_data(df)
        df = self._engineer_price_features(df)

        if processed_path:
            processed_path = Path(processed_path)
            processed_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(processed_path, index=False)
            logger.info(f"Saved processed data to {processed_path}")

        logger.info(f"Processed {len(df)} price records")
        return df

    def _clean_price_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean price data."""
        df = df.copy()

        df["datadate"] = pd.to_datetime(df["datadate"])
        df = df.drop_duplicates(subset=["gvkey", "datadate"])

        prccd = df["prccd"].to_numpy(dtype=np.float64, copy=False)
        ajexdi = df["ajexdi"].to_numpy(dtype=np.float64, copy=False)
        valid = np.isfinite(prccd) & (prccd > 0.0) & np.isfinite(ajexdi) & (ajexdi > 0.0)
        df = df.loc[valid].copy()

        df["adj_close"] = df["prccd"] / df["ajexdi"]
        df["adj_open"] = df["prcod"] / df["ajexdi"] if "prcod" in df.columns else df["adj_close"]
        df["adj_high"] = df["prchd"] / df["ajexdi"] if "prchd" in df.columns else df["adj_close"]
        df["adj_low"] = df["prcld"] / df["ajexdi"] if "prcld" in df.columns else df["adj_close"]

        return df

    def _engineer_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer price-based features using single-factorization contiguous array kernels."""
        if not _is_sorted_by_group_and_date(df):
            df = df.sort_values(["gvkey", "datadate"], kind="mergesort")

        is_contig, starts, ends = _contiguous_group_bounds(df, "gvkey")
        adj_vals = df["adj_close"].to_numpy(dtype=np.float64, copy=False)

        if is_contig:
            daily_ret = _grouped_pct_change_contiguous(adj_vals, starts)
            vol_20 = _grouped_rolling_std_contiguous(daily_ret, starts, ends, 20)
            vol_60 = _grouped_rolling_std_contiguous(daily_ret, starts, ends, 60)

            adj_series = pd.Series(adj_vals, copy=False)
            new_cols: Dict[str, np.ndarray] = {"daily_return": daily_ret}
            for period in (5, 10, 20, 50, 200):
                sma = adj_series.rolling(window=period, min_periods=period).mean().to_numpy(copy=True)
                pm1 = period - 1
                for s, e in zip(starts.tolist(), ends.tolist()):
                    hi = s + pm1
                    if hi > e:
                        hi = e
                    if hi > s:
                        sma[s:hi] = np.nan
                new_cols[f"sma_{period}"] = sma

            # RSI (14)
            new_cols["rsi_14"] = self._compute_rsi_array(adj_vals, starts, ends, 14)

            # MACD (12, 26, 9) with shared call-local decay power table
            pows_cache: Dict[Tuple[int, int], np.ndarray] = {}
            ema_12 = _grouped_ewm_mean_contiguous(adj_vals, starts, ends, 12, _pows_cache=pows_cache)
            ema_26 = _grouped_ewm_mean_contiguous(adj_vals, starts, ends, 26, _pows_cache=pows_cache)
            macd = ema_12 - ema_26
            del ema_12, ema_26
            new_cols["macd"] = macd
            new_cols["macd_signal"] = _grouped_ewm_mean_contiguous(macd, starts, ends, 9, _pows_cache=pows_cache)
            del macd, pows_cache
            new_cols["volatility_20d"] = vol_20
            new_cols["volatility_60d"] = vol_60
            del vol_20, vol_60, daily_ret

            for col_name in list(new_cols.keys()):
                df[col_name] = new_cols.pop(col_name)
            return df

        df["daily_return"] = df.groupby("gvkey")["adj_close"].pct_change(fill_method=None)
        df = self._add_technical_indicators(df)
        df["volatility_20d"] = df.groupby("gvkey")["daily_return"].rolling(20).std().to_numpy(copy=False)
        df["volatility_60d"] = df.groupby("gvkey")["daily_return"].rolling(60).std().to_numpy(copy=False)
        return df

    def _add_technical_indicators(
        self,
        df: pd.DataFrame,
        *,
        _contiguous_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> pd.DataFrame:
        """Add technical indicators to price data."""
        if _contiguous_bounds is not None:
            starts, ends = _contiguous_bounds
            is_contig = True
        else:
            is_contig, starts, ends = _contiguous_group_bounds(df, "gvkey")

        adj_vals = df["adj_close"].to_numpy(dtype=np.float64, copy=False)
        new_cols: Dict[str, np.ndarray] = {}

        if is_contig:
            adj_series = pd.Series(adj_vals, copy=False)
            for period in (5, 10, 20, 50, 200):
                sma = adj_series.rolling(window=period, min_periods=period).mean().to_numpy(copy=True)
                pm1 = period - 1
                for s, e in zip(starts.tolist(), ends.tolist()):
                    hi = s + pm1
                    if hi > e:
                        hi = e
                    if hi > s:
                        sma[s:hi] = np.nan
                new_cols[f"sma_{period}"] = sma
            pows_cache: Dict[Tuple[int, int], np.ndarray] = {}
            new_cols["rsi_14"] = self._compute_rsi_array(adj_vals, starts, ends, 14)
            ema_12 = _grouped_ewm_mean_contiguous(adj_vals, starts, ends, 12, _pows_cache=pows_cache)
            ema_26 = _grouped_ewm_mean_contiguous(adj_vals, starts, ends, 26, _pows_cache=pows_cache)
            macd = ema_12 - ema_26
            new_cols["macd"] = macd
            new_cols["macd_signal"] = _grouped_ewm_mean_contiguous(macd, starts, ends, 9, _pows_cache=pows_cache)
            for col_name, arr in new_cols.items():
                df[col_name] = arr
            return df

        codes, _ = pd.factorize(df["gvkey"], sort=False)
        n_groups = int(codes.max()) + 1 if (codes.size > 0 and (codes >= 0).all()) else 0
        for period in (5, 10, 20, 50, 200):
            out = np.full(len(df), np.nan, dtype=np.float64)
            for g_idx in range(n_groups):
                pos = np.flatnonzero(codes == g_idx)
                if pos.size > 0:
                    out[pos] = pd.Series(adj_vals[pos], copy=False).rolling(period).mean().to_numpy(copy=False)
            new_cols[f"sma_{period}"] = out
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index, copy=False)], axis=1)
        df = self._calculate_rsi(df)
        df = self._calculate_macd(df)
        return df

    @staticmethod
    def _compute_rsi_array(
        adj_vals: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        win: int,
    ) -> np.ndarray:
        n = adj_vals.size
        delta = np.empty(n, dtype=np.float64)
        delta[0] = np.nan
        if n > 1:
            delta[1:] = adj_vals[1:] - adj_vals[:-1]
            if starts.size > 0:
                delta[starts] = np.nan
        gain = np.where(delta > 0.0, delta, 0.0)
        loss = np.where(delta < 0.0, -delta, 0.0)
        nan_d = np.isnan(delta)
        gain[nan_d] = np.nan
        loss[nan_d] = np.nan
        avg_gain = _grouped_rolling_mean_contiguous(gain, starts, ends, win)
        avg_loss = _grouped_rolling_mean_contiguous(loss, starts, ends, win)
        denom = avg_gain + avg_loss
        rsi = np.full(n, np.nan, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            pos_m = np.isfinite(denom) & (denom > 0.0)
            flat_m = np.isfinite(denom) & (denom == 0.0)
            rsi[pos_m] = 100.0 * (avg_gain[pos_m] / denom[pos_m])
            rsi[flat_m] = 50.0
        return rsi

    def _calculate_rsi(
        self,
        df: pd.DataFrame,
        period: int = 14,
        *,
        _contiguous_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> pd.DataFrame:
        """
        Calculate Wilder/SMA RSI indicator per ``gvkey`` without division-by-zero
        or flat-price NaN artifacts.
        """
        if isinstance(period, bool) or not isinstance(period, (int, np.integer)) or int(period) < 1:
            raise ValueError(f"period must be an integer >= 1, got {period!r}")
        win = int(period)

        n = len(df)
        if n == 0:
            df["rsi_14"] = pd.Series(dtype=np.float64)
            return df

        adj_vals = df["adj_close"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        if _contiguous_bounds is not None:
            starts, ends = _contiguous_bounds
            is_contig = True
        else:
            is_contig, starts, ends = _contiguous_group_bounds(df, "gvkey")

        if is_contig:
            delta = np.empty(n, dtype=np.float64)
            delta[0] = np.nan
            if n > 1:
                delta[1:] = adj_vals[1:] - adj_vals[:-1]
                if starts.size > 0:
                    delta[starts] = np.nan

            gain = np.where(delta > 0.0, delta, 0.0)
            loss = np.where(delta < 0.0, -delta, 0.0)
            gain[np.isnan(delta)] = np.nan
            loss[np.isnan(delta)] = np.nan

            avg_gain = _grouped_rolling_mean_contiguous(gain, starts, ends, win)
            avg_loss = _grouped_rolling_mean_contiguous(loss, starts, ends, win)
        else:
            codes, _ = pd.factorize(df["gvkey"], sort=False)
            n_groups = int(codes.max()) + 1 if (codes.size > 0 and (codes >= 0).all()) else 0
            avg_gain = np.full(n, np.nan, dtype=np.float64)
            avg_loss = np.full(n, np.nan, dtype=np.float64)
            for g_idx in range(n_groups):
                pos = np.flatnonzero(codes == g_idx)
                if pos.size == 0:
                    continue
                s = pd.Series(adj_vals[pos], copy=False)
                d = s.diff().to_numpy(copy=False)
                g_arr = np.where(d > 0.0, d, 0.0)
                l_arr = np.where(d < 0.0, -d, 0.0)
                g_arr[np.isnan(d)] = np.nan
                l_arr[np.isnan(d)] = np.nan
                avg_gain[pos] = pd.Series(g_arr, copy=False).rolling(win).mean().to_numpy(copy=False)
                avg_loss[pos] = pd.Series(l_arr, copy=False).rolling(win).mean().to_numpy(copy=False)

        # Algebraically identical to 100 - 100 / (1 + gain / loss), with flat-window -> 50.0
        denom = avg_gain + avg_loss
        rsi = np.full(n, np.nan, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            pos_mask = np.isfinite(denom) & (denom > 0.0)
            flat_mask = np.isfinite(denom) & (denom == 0.0)
            rsi[pos_mask] = 100.0 * (avg_gain[pos_mask] / denom[pos_mask])
            rsi[flat_mask] = 50.0

        df["rsi_14"] = rsi
        return df

    def _calculate_macd(
        self,
        df: pd.DataFrame,
        *,
        _contiguous_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> pd.DataFrame:
        """Calculate MACD (12, 26, 9) per ``gvkey`` cleanly across single- and multi-symbol DataFrames."""
        n = len(df)
        if n == 0:
            df["macd"] = pd.Series(dtype=np.float64)
            df["macd_signal"] = pd.Series(dtype=np.float64)
            return df

        adj_vals = df["adj_close"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        if _contiguous_bounds is not None:
            starts, ends = _contiguous_bounds
            is_contig = True
        else:
            is_contig, starts, ends = _contiguous_group_bounds(df, "gvkey")

        if is_contig:
            ema_12 = _grouped_ewm_mean_contiguous(adj_vals, starts, ends, 12)
            ema_26 = _grouped_ewm_mean_contiguous(adj_vals, starts, ends, 26)
            macd = ema_12 - ema_26
            signal = _grouped_ewm_mean_contiguous(macd, starts, ends, 9)
        else:
            codes, _ = pd.factorize(df["gvkey"], sort=False)
            n_groups = int(codes.max()) + 1 if (codes.size > 0 and (codes >= 0).all()) else 0
            macd = np.full(n, np.nan, dtype=np.float64)
            signal = np.full(n, np.nan, dtype=np.float64)
            for g_idx in range(n_groups):
                pos = np.flatnonzero(codes == g_idx)
                if pos.size == 0:
                    continue
                s = pd.Series(adj_vals[pos], copy=False)
                m = (s.ewm(span=12).mean() - s.ewm(span=26).mean()).to_numpy(copy=False)
                sig = pd.Series(m, copy=False).ewm(span=9).mean().to_numpy(copy=False)
                macd[pos] = m
                signal[pos] = sig

        df["macd"] = macd
        df["macd_signal"] = signal
        return df

    def create_ml_dataset(
        self,
        fundamentals_path: str,
        prices_path: str,
        target_period: int = 63,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Create ML-ready dataset by combining fundamentals and price data.

        Args:
            fundamentals_path: Path to processed fundamental data
            prices_path: Path to processed price data
            target_period: Days to look ahead for target variable (must be >= 1)

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if isinstance(target_period, bool) or not isinstance(target_period, (int, np.integer)) or int(target_period) < 1:
            raise ValueError(f"target_period must be an integer >= 1, got {target_period!r}")
        horizon = int(target_period)

        logger.info("Creating ML dataset...")

        fundamentals = pd.read_csv(fundamentals_path)
        prices = pd.read_csv(prices_path, usecols=["gvkey", "datadate", "adj_close"])

        fundamentals["datadate"] = pd.to_datetime(fundamentals["datadate"])
        prices["datadate"] = pd.to_datetime(prices["datadate"])

        # Compute future_return on minimal 3-column frame; avoid redundant sort when already grouped
        is_contig, starts, ends = _contiguous_group_bounds(prices, "gvkey")
        if not (is_contig and _is_sorted_by_group_and_date(prices)):
            prices = prices.sort_values(["gvkey", "datadate"], kind="mergesort")
            is_contig, starts, ends = _contiguous_group_bounds(prices, "gvkey")
        adj_vals = prices["adj_close"].to_numpy(dtype=np.float64, copy=False)
        n_p = len(prices)
        future_ret = np.full(n_p, np.nan, dtype=np.float64)
        if is_contig:
            for s, e in zip(starts.tolist(), ends.tolist()):
                if e - s > horizon:
                    cur_p = adj_vals[s : e - horizon]
                    fut_p = adj_vals[s + horizon : e]
                    valid = np.isfinite(cur_p) & (cur_p > 0.0) & np.isfinite(fut_p)
                    safe_cur = np.where(valid, cur_p, 1.0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ret = np.where(valid, fut_p / safe_cur - 1.0, np.nan)
                    future_ret[s : e - horizon] = np.where(np.isfinite(ret), ret, np.nan)
        else:
            codes, _ = pd.factorize(prices["gvkey"], sort=False)
            n_groups = int(codes.max()) + 1 if (codes.size > 0 and (codes >= 0).all()) else 0
            for g_idx in range(n_groups):
                pos = np.flatnonzero(codes == g_idx)
                if pos.size > horizon:
                    cur_p = adj_vals[pos[:-horizon]]
                    fut_p = adj_vals[pos[horizon:]]
                    valid = np.isfinite(cur_p) & (cur_p > 0.0) & np.isfinite(fut_p)
                    safe_cur = np.where(valid, cur_p, 1.0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ret = np.where(valid, fut_p / safe_cur - 1.0, np.nan)
                    future_ret[pos[:-horizon]] = np.where(np.isfinite(ret), ret, np.nan)

        prices_lean = pd.DataFrame(
            {
                "gvkey": prices["gvkey"],
                "datadate": prices["datadate"],
                "future_return": future_ret,
            }
        ).sort_values("datadate", kind="mergesort")

        merged = pd.merge_asof(
            fundamentals.sort_values("datadate", kind="mergesort"),
            prices_lean,
            on="datadate",
            by="gvkey",
            direction="backward",
        )

        feature_columns = [
            col for col in merged.columns
            if col not in ("gvkey", "datadate", "future_return", "tic")
        ]

        merged = merged.dropna(subset=["future_return"])
        numeric_cols = [
            col for col in feature_columns
            if pd.api.types.is_numeric_dtype(merged[col].dtype)
        ]
        for col in numeric_cols:
            s_col = merged[col]
            arr = s_col.to_numpy(dtype=np.float64, copy=False)
            if not np.isfinite(arr).all():
                merged[col] = np.where(np.isfinite(arr), arr, np.nan)
        merged = merged.dropna(subset=feature_columns + ["future_return"])

        X = merged[feature_columns]
        y = merged["future_return"]

        logger.info(f"Created ML dataset with {len(X)} samples and {len(feature_columns)} features")
        return X, y

    def split_by_sector(
        self,
        df: pd.DataFrame,
        sector_column: str = "sector",
        output_dir: str = "./data/processed/sectors",
    ) -> Dict[str, pd.DataFrame]:
        """
        Split data by sector for sector-neutral strategies.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        sector_data = {}
        for sector, group in df.groupby(sector_column):
            sector_file = output_dir / f"sector_{sector}.csv"
            group.to_csv(sector_file, index=False)
            sector_data[sector] = group
            logger.info(f"Saved sector {sector} with {len(group)} records")

        return sector_data


# Convenience functions
def process_fundamentals(input_path: str, output_path: str = None) -> pd.DataFrame:
    """Process fundamental data."""
    processor = DataProcessor()
    return processor.process_fundamental_data(input_path, output_path)


def process_prices(input_path: str, output_path: str = None) -> pd.DataFrame:
    """Process price data."""
    processor = DataProcessor()
    return processor.process_price_data(input_path, output_path)


def create_ml_dataset(
    fundamentals_path: str,
    prices_path: str,
    target_period: int = 63,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Create ML-ready dataset."""
    processor = DataProcessor()
    return processor.create_ml_dataset(fundamentals_path, prices_path, target_period)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        fundamentals = process_fundamentals("./data/fundamentals.csv")
        prices = process_prices("./data/prices.csv")
        X, y = create_ml_dataset("./data/fundamentals.csv", "./data/prices.csv")
        print(f"Created dataset with {len(X)} samples")
    except FileNotFoundError as e:
        print(f"Sample data not found: {e}")
        print("Run wrds_fetcher.py first to generate sample data")
