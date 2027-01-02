"""Portfolio performance analysis, vectorized metrics, and rolling diagnostics."""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.trading.alpaca_manager import AlpacaManager

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
_REAL_SCALARS = (int, float, np.floating, np.integer)
_INT_SCALARS = (int, np.integer)
_VOL_EPS = 1e-12


# ============================================================================
# Scalar & Array Validation Helpers
# ============================================================================

def _coerce_real_scalar(value: object, name: str) -> float:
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


def _coerce_positive_real(value: object, name: str) -> float:
    """Convert a strictly positive finite non-bool real scalar to float."""
    val = _coerce_real_scalar(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return val


def _coerce_int(value: object, name: str, min_value: int = 1) -> int:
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


def _sanitize_object_values(values: object, name: str) -> np.ndarray:
    """Validate an object-dtype 1D sequence/column: reject bool/complex, map None/pd.NA to NaN."""
    out = np.empty(len(values), dtype=np.float64)
    for i, item in enumerate(values):
        if item is None or item is pd.NA or item is pd.NaT:
            out[i] = np.nan
        elif isinstance(item, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
            raise ValueError(f"{name} contains unsupported value {item!r}")
        else:
            try:
                out[i] = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} contains non-numeric value {item!r}") from exc
    return out


def _extract_float64_1d(data: object, name: str = "series") -> Tuple[np.ndarray, Optional[pd.Index]]:
    """Extract a contiguous float64 1D NumPy array from a Series or sequence.

    Preserves the index when ``data`` is a ``pd.Series``. Deduplicates and sorts
    chronologically when the Series carries a ``DatetimeIndex`` (keeping the last
    observation for duplicate timestamps), then drops non-finite entries.
    """
    if data is None:
        return np.empty(0, dtype=np.float64), None

    index: Optional[pd.Index] = None
    if isinstance(data, pd.Series):
        if len(data) == 0:
            return np.empty(0, dtype=np.float64), data.index[:0]
        dtype = data.dtype
        if pd.api.types.is_complex_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            raise ValueError(f"{name} must have a real numeric dtype, got {dtype}")
        if isinstance(data.index, pd.DatetimeIndex):
            s = data
            if not s.index.is_unique:
                s = s[~s.index.duplicated(keep="last")]
            if not s.index.is_monotonic_increasing:
                s = s.sort_index(kind="mergesort")
            index = s.index
            raw_series = s
        else:
            index = data.index
            raw_series = data
        if dtype == object:
            arr = _sanitize_object_values(raw_series, name)
        else:
            try:
                arr = raw_series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} contains non-numeric or unsupported values") from exc
    elif isinstance(data, (list, tuple)):
        if len(data) == 0:
            return np.empty(0, dtype=np.float64), None
        arr = _sanitize_object_values(data, name)
    else:
        raw_arr = np.asarray(data)
        if raw_arr.ndim != 1:
            raise ValueError(f"{name} must be 1-dimensional, got shape {raw_arr.shape}")
        if raw_arr.size == 0:
            return np.empty(0, dtype=np.float64), None
        if np.iscomplexobj(raw_arr) or np.issubdtype(raw_arr.dtype, np.bool_) or raw_arr.dtype.kind in ("U", "S"):
            raise ValueError(f"{name} must have a real numeric dtype, got {raw_arr.dtype}")
        if raw_arr.dtype == object:
            arr = _sanitize_object_values(raw_arr, name)
        else:
            try:
                arr = np.asarray(raw_arr, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} contains non-numeric values") from exc

    finite_mask = np.isfinite(arr)
    if not finite_mask.all():
        arr = arr[finite_mask]
        if index is not None:
            index = index[finite_mask]

    return np.ascontiguousarray(arr, dtype=np.float64), index


def _extract_panel_float64(panel: pd.DataFrame) -> Tuple[np.ndarray, pd.Index, List[str]]:
    """Convert a 2D DataFrame panel to a float64 array with cleaned unique chronological index."""
    if not isinstance(panel, pd.DataFrame):
        raise ValueError(f"panel must be a pandas DataFrame, got {type(panel).__name__}")

    cols = list(panel.columns)
    if panel.empty or len(cols) == 0:
        return np.empty((0, len(cols)), dtype=np.float64), panel.index[:0], cols

    has_object_col = False
    for pos, (col, dt) in enumerate(zip(cols, panel.dtypes)):
        if pd.api.types.is_complex_dtype(dt) or pd.api.types.is_bool_dtype(dt):
            raise ValueError(f"Column {col!r} has unsupported dtype {dt}")
        if dt == object:
            has_object_col = True

    df = panel
    if isinstance(df.index, pd.DatetimeIndex):
        if not df.index.is_unique:
            df = df[~df.index.duplicated(keep="last")]
        if not df.index.is_monotonic_increasing:
            df = df.sort_index(kind="mergesort")

    if has_object_col:
        n_rows, n_cols = df.shape
        arr = np.empty((n_rows, n_cols), dtype=np.float64)
        for pos, col in enumerate(cols):
            col_s = df.iloc[:, pos]
            if col_s.dtype == object:
                arr[:, pos] = _sanitize_object_values(col_s, f"column {col!r}")
            else:
                arr[:, pos] = col_s.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    else:
        try:
            arr = df.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("panel contains non-numeric or unsupported values") from exc

    return np.ascontiguousarray(arr, dtype=np.float64), df.index, cols


def _normalize_date_index_for_alignment(idx: pd.Index) -> pd.DatetimeIndex:
    """Normalize an index to sorted unique DatetimeIndex, preserving UTC instants when tz-aware."""
    dt_idx = pd.DatetimeIndex(pd.to_datetime(idx))
    return dt_idx


def _align_two_datetime_indices(
    idx_left: pd.DatetimeIndex,
    idx_right: pd.DatetimeIndex,
) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Align two DatetimeIndex objects safely across timezones and datetime64 units."""
    tz_left = idx_left.tz
    tz_right = idx_right.tz
    if tz_left is not None and tz_right is not None:
        # Compare exact UTC instants across differing timezones and resolutions.
        left_out = idx_left.tz_convert("UTC")
        right_out = idx_right.tz_convert("UTC")
        return left_out, right_out
    if tz_left is not None and tz_right is None:
        return idx_left.tz_localize(None), idx_right
    if tz_left is None and tz_right is not None:
        return idx_left, idx_right.tz_localize(None)
    return idx_left, idx_right


def _compute_core_metrics_from_array(
    vals: np.ndarray,
    risk_free_rate: float,
    trading_days_per_year: float,
) -> Dict[str, float]:
    """Compute core performance metrics from a clean contiguous float64 equity array."""
    result = {
        "total_return": 0.0,
        "annual_return": 0.0,
        "annual_volatility": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown": 0.0,
    }
    n_vals = vals.size
    if n_vals < 2:
        return result

    start_val = float(vals[0])
    end_val = float(vals[-1])

    # Maximum drawdown across periods with strictly positive running peak
    running_max = np.maximum.accumulate(vals)
    pos_peak = running_max > 0.0
    if pos_peak.all():
        dd = vals / running_max - 1.0
        np.minimum(dd, 0.0, out=dd)
        max_dd = float(dd.min()) * 100.0
    elif pos_peak.any():
        dd = np.zeros(n_vals, dtype=np.float64)
        np.divide(vals, running_max, out=dd, where=pos_peak)
        dd -= 1.0
        dd[~pos_peak] = 0.0
        np.minimum(dd, 0.0, out=dd)
        max_dd = float(dd.min()) * 100.0
    else:
        max_dd = 0.0

    result["max_drawdown"] = max_dd

    if start_val <= 0.0:
        return result

    total_return = (end_val / start_val - 1.0) * 100.0
    result["total_return"] = float(total_return)

    # Daily simple returns on valid positive prior values (direct division avoids 1/prev subnormal overflow)
    prev = vals[:-1]
    curr = vals[1:]
    valid_prev = prev > 0.0
    has_nonpos = bool((~valid_prev).any()) or bool(end_val <= 0.0)
    if valid_prev.all():
        daily_returns = np.empty(n_vals - 1, dtype=np.float64)
        np.divide(curr, prev, out=daily_returns)
        daily_returns -= 1.0
    else:
        daily_returns = np.empty(int(np.count_nonzero(valid_prev)), dtype=np.float64)
        np.divide(curr[valid_prev], prev[valid_prev], out=daily_returns)
        daily_returns -= 1.0

    n = daily_returns.size

    if end_val <= 0.0:
        result["annual_return"] = -100.0
    elif not has_nonpos:
        log_ratio = math.log(end_val) - math.log(start_val)
        exp_arg = log_ratio * (trading_days_per_year / (n_vals - 1))
        if exp_arg <= -750.0:
            result["annual_return"] = -100.0
        elif exp_arg >= 700.0:
            result["annual_return"] = math.inf
        else:
            result["annual_return"] = float(math.expm1(exp_arg) * 100.0)
    elif n > 0:
        if (daily_returns <= -1.0).any():
            result["annual_return"] = -100.0
        else:
            log_sum = float(np.sum(np.log1p(daily_returns)))
            exp_arg = log_sum * (trading_days_per_year / n)
            if exp_arg <= -750.0:
                result["annual_return"] = -100.0
            elif exp_arg >= 700.0:
                result["annual_return"] = math.inf
            else:
                result["annual_return"] = float(math.expm1(exp_arg) * 100.0)

    if n == 0:
        return result

    vol_dec = float(np.std(daily_returns, ddof=0)) * math.sqrt(trading_days_per_year)
    annual_volatility = vol_dec * 100.0
    result["annual_volatility"] = float(annual_volatility)

    if vol_dec > _VOL_EPS and math.isfinite(result["annual_return"]):
        sharpe_ratio = ((result["annual_return"] / 100.0) - risk_free_rate) / vol_dec
        result["sharpe_ratio"] = float(sharpe_ratio)

    return result


# ============================================================================
# Account & Data Fetching Helpers
# ============================================================================

def get_first_order_date(manager: "AlpacaManager") -> Optional[datetime]:
    """Get the date of the first order in the account using AlpacaManager."""
    try:
        orders = manager.get_orders(status="closed", limit=1, direction="asc")
        if orders:
            first_order = orders[0]
            return datetime.fromisoformat(first_order["submitted_at"].replace("Z", "+00:00"))
        logger.warning("No closed orders found. Using account creation date.")
        account_info = manager.get_account_info()
        creation_date = datetime.fromisoformat(account_info["created_at"].replace("Z", "+00:00"))
        return creation_date
    except Exception as e:
        logger.error(f"Error getting first order date: {e}")
        return None


def get_portfolio_history(
    manager: "AlpacaManager",
    start_date: datetime,
    end_date: datetime,
) -> pd.DataFrame:
    """Get portfolio history from start_date to end_date using AlpacaManager."""
    history = manager.get_portfolio_history(
        timeframe="1D",
        date_start=start_date.date().isoformat(),
        date_end=end_date.date().isoformat(),
        extended_hours=False,
    )
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(history["timestamp"], unit="s"),
            "equity": history["equity"],
            "profit_loss": history["profit_loss"],
            "profit_loss_pct": history["profit_loss_pct"],
        }
    )
    if not df.empty and df["date"].notna().any():
        print(f"[DEBUG] Portfolio history from {df['date'].min().date()} to {df['date'].max().date()}")
    return df


def get_benchmark_data(start_date: str, end_date: str) -> pd.DataFrame:
    """Get historical price data for SPY and QQQ."""
    fetch_fn = globals().get("fetch_price_data")
    if fetch_fn is None:
        from src.data.data_fetcher import fetch_price_data as fetch_fn

    print(f"***************start_date is {start_date}******************")
    print(f"***************end_date is {end_date}******************")
    df = fetch_fn(["SPY", "QQQ"], start_date, end_date)
    if df is None or df.empty or "datadate" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["date"] = pd.to_datetime(df["datadate"])
    df = df.pivot(index="date", columns="tic", values="adj_close")
    df = df[[c for c in ["SPY", "QQQ"] if c in df.columns]]
    print(df.tail(10))
    return df


# ============================================================================
# Core Performance Metrics (Public API)
# ============================================================================

def calculate_returns(df: pd.DataFrame, column: str) -> float:
    """Calculate total return percentage safely over finite positive endpoints."""
    if df is None or df.empty or column not in df.columns:
        return 0.0

    work = df
    if isinstance(df.index, pd.DatetimeIndex):
        if not df.index.is_unique:
            work = df[~df.index.duplicated(keep="last")]
        if not work.index.is_monotonic_increasing:
            work = work.sort_index(kind="mergesort")

    vals, _ = _extract_float64_1d(work[column], name=f"df[{column!r}]")
    if vals.size < 2:
        return 0.0

    start_value = float(vals[0])
    end_value = float(vals[-1])
    if start_value <= 0.0:
        return 0.0
    return float((end_value - start_value) / start_value * 100.0)


def _compute_daily_returns(series: pd.Series) -> pd.Series:
    """Compute clean daily percentage returns from a price/equity series."""
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)

    vals, index = _extract_float64_1d(series, name="series")
    if vals.size < 2:
        return pd.Series(dtype=float)

    prev = vals[:-1]
    curr = vals[1:]
    valid = prev > 0.0
    if not valid.any():
        return pd.Series(dtype=float)

    rets = np.empty(int(np.count_nonzero(valid)), dtype=np.float64)
    np.divide(curr[valid], prev[valid], out=rets)
    rets -= 1.0
    if index is not None:
        ret_index = index[1:][valid]
        return pd.Series(rets, index=ret_index, dtype=np.float64)
    return pd.Series(rets, dtype=np.float64)


def compute_performance_metrics(
    series: pd.Series,
    risk_free_rate: float = 0.02,
    trading_days_per_year: float = TRADING_DAYS_PER_YEAR,
) -> Dict[str, float]:
    """Compute key performance metrics for a price/equity series.

    Returns metrics as percentages for return/volatility/drawdown and raw value for Sharpe:
    - total_return: %
    - annual_return: % (geometric, annualized from log-compounded daily span)
    - annual_volatility: % (std of daily returns * sqrt(trading_days_per_year))
    - sharpe_ratio: (annual_return - risk_free_rate) / annual_volatility
    - max_drawdown: % (min drawdown <= 0.0)
    """
    rfr = _coerce_real_scalar(risk_free_rate, "risk_free_rate")
    ann_days = _coerce_positive_real(trading_days_per_year, "trading_days_per_year")

    vals, _ = _extract_float64_1d(series, name="series")
    return _compute_core_metrics_from_array(vals, rfr, ann_days)


def compute_extended_metrics(
    series: pd.Series,
    risk_free_rate: float = 0.02,
    trading_days_per_year: float = TRADING_DAYS_PER_YEAR,
    mar: float = 0.0,
) -> Dict[str, float]:
    """Compute core and extended downside/drawdown/tail metrics in single-pass NumPy.

    Returns a dictionary containing:
    - Core metrics: total_return, annual_return, annual_volatility, sharpe_ratio, max_drawdown
    - Downside / risk-adjusted: sortino_ratio, calmar_ratio
    - Underwater diagnostics: max_drawdown_duration, avg_drawdown_duration, underwater_pct
    - Distribution diagnostics: win_rate, var_95, cvar_95, n_periods
    """
    rfr = _coerce_real_scalar(risk_free_rate, "risk_free_rate")
    ann_days = _coerce_positive_real(trading_days_per_year, "trading_days_per_year")
    mar_val = _coerce_real_scalar(mar, "mar")

    result: Dict[str, float] = {
        "total_return": 0.0,
        "annual_return": 0.0,
        "annual_volatility": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown": 0.0,
        "sortino_ratio": 0.0,
        "calmar_ratio": 0.0,
        "max_drawdown_duration": 0.0,
        "avg_drawdown_duration": 0.0,
        "underwater_pct": 0.0,
        "win_rate": 0.0,
        "var_95": 0.0,
        "cvar_95": 0.0,
        "n_periods": 0,
    }

    vals, _ = _extract_float64_1d(series, name="series")
    n_vals = vals.size
    if n_vals < 2:
        return result

    core = _compute_core_metrics_from_array(vals, rfr, ann_days)
    result.update(core)

    # Underwater spell durations (O(T) vectorized run-length encoding, positive peaks only)
    running_max = np.maximum.accumulate(vals)
    underwater = (running_max > 0.0) & (vals < running_max)
    if underwater.any():
        padded = np.empty(n_vals + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = underwater.view(np.int8)
        padded[-1] = 0
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        durations = ends - starts
        result["max_drawdown_duration"] = float(durations.max())
        result["avg_drawdown_duration"] = float(durations.mean())
        result["underwater_pct"] = float(underwater.mean()) * 100.0

    if core["max_drawdown"] < -1e-12 and math.isfinite(core["annual_return"]):
        result["calmar_ratio"] = float((core["annual_return"] / 100.0) / abs(core["max_drawdown"] / 100.0))

    prev = vals[:-1]
    curr = vals[1:]
    valid_prev = prev > 0.0
    if valid_prev.all():
        daily_returns = np.empty(n_vals - 1, dtype=np.float64)
        np.divide(curr, prev, out=daily_returns)
        daily_returns -= 1.0
    else:
        daily_returns = np.empty(int(np.count_nonzero(valid_prev)), dtype=np.float64)
        np.divide(curr[valid_prev], prev[valid_prev], out=daily_returns)
        daily_returns -= 1.0

    n = daily_returns.size
    result["n_periods"] = int(n)
    if n == 0:
        return result

    result["win_rate"] = float(np.count_nonzero(daily_returns > 0.0)) / n * 100.0

    # Sortino ratio using full-sample target downside deviation (requires valid positive start)
    if float(vals[0]) > 0.0:
        if mar_val == 0.0:
            mar_daily = 0.0
        elif mar_val > -1.0:
            mar_daily = math.expm1(math.log1p(mar_val) / ann_days)
        else:
            mar_daily = mar_val / ann_days
        downside = np.minimum(daily_returns - mar_daily, 0.0)
        downside_dev = math.sqrt(float(np.dot(downside, downside)) / n) * math.sqrt(ann_days)
        if downside_dev > _VOL_EPS and math.isfinite(core["annual_return"]):
            result["sortino_ratio"] = float(((core["annual_return"] / 100.0) - rfr) / downside_dev)

    # Historical 95% daily VaR and CVaR (Expected Shortfall)
    var_95_dec = float(np.percentile(daily_returns, 5.0))
    result["var_95"] = var_95_dec * 100.0
    tail = daily_returns[daily_returns <= var_95_dec]
    if tail.size > 0:
        result["cvar_95"] = float(tail.mean()) * 100.0
    else:
        result["cvar_95"] = result["var_95"]

    return result


def compute_rolling_metrics(
    series: pd.Series,
    window: int = 63,
    risk_free_rate: float = 0.02,
    trading_days_per_year: float = TRADING_DAYS_PER_YEAR,
    mar: float = 0.0,
) -> pd.DataFrame:
    """Compute exact sliding-window performance metrics in O(T) prefix + L2-chunked NumPy.

    Avoids catastrophic cancellation in rolling variance by using two-pass centered
    L2-cache-resident strips and computes exact rolling max drawdown via in-place
    chunked prefix peaks.

    Returns a DataFrame indexed by the ending date of each window with columns:
    ``['total_return', 'annual_return', 'annual_volatility', 'sharpe_ratio', 'sortino_ratio', 'max_drawdown']``.
    """
    win = _coerce_int(window, "window", min_value=2)
    rfr = _coerce_real_scalar(risk_free_rate, "risk_free_rate")
    ann_days = _coerce_positive_real(trading_days_per_year, "trading_days_per_year")
    mar_val = _coerce_real_scalar(mar, "mar")

    cols = [
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
    ]
    vals, index = _extract_float64_1d(series, name="series")
    n_vals = vals.size
    if n_vals < win:
        empty_idx = index[:0] if index is not None else pd.Index([], dtype=object)
        return pd.DataFrame({c: np.empty(0, dtype=np.float64) for c in cols}, index=empty_idx)

    m = n_vals - win + 1
    rw = win - 1
    sqrt_ann = math.sqrt(ann_days)
    ann_scale = ann_days / rw
    if mar_val == 0.0:
        mar_daily = 0.0
    elif mar_val > -1.0:
        mar_daily = math.expm1(math.log1p(mar_val) / ann_days)
    else:
        mar_daily = mar_val / ann_days

    prev = vals[:-1]
    curr = vals[1:]
    r = np.empty(n_vals - 1, dtype=np.float64)
    np.divide(curr, prev, out=r, where=prev > 0.0)
    r[prev <= 0.0] = 0.0
    r[prev > 0.0] -= 1.0

    # Identify dirty windows (any non-positive prior or bankruptcy return <= -1.0 or non-positive start)
    start_vals = vals[:m]
    end_vals = vals[rw:]
    bad_ret = (r <= -1.0).astype(np.int64)
    cs_bad = np.empty(n_vals, dtype=np.int64)
    cs_bad[0] = 0
    np.cumsum(bad_ret, out=cs_bad[1:])
    has_bad = (cs_bad[rw:] - cs_bad[:-rw]) > 0

    bad_prev = (prev <= 0.0).astype(np.int64)
    cs_bad_prev = np.empty(n_vals, dtype=np.int64)
    cs_bad_prev[0] = 0
    np.cumsum(bad_prev, out=cs_bad_prev[1:])
    has_bad_prev = (cs_bad_prev[rw:] - cs_bad_prev[:-rw]) > 0
    dirty_win = has_bad | has_bad_prev | (start_vals <= 0.0)
    del bad_ret, cs_bad, bad_prev, cs_bad_prev

    # Direct window endpoint log-ratio: log(end) - log(start) avoids -inf/NaN prefix poisoning,
    # cumulative cancellation drift, end/start underflow, and subnormal division overflow.
    safe_start = np.where(start_vals > 0.0, start_vals, 1.0)
    safe_end = np.where(end_vals > 0.0, end_vals, 1.0)
    win_log = np.log(safe_end) - np.log(safe_start)
    expm1_arg = win_log * ann_scale
    del safe_start, safe_end, win_log

    ann_ret_dec = np.empty(m, dtype=np.float64)
    ann_ret_dec[expm1_arg <= -750.0] = -1.0
    ann_ret_dec[expm1_arg >= 700.0] = np.inf
    in_range = (expm1_arg < 700.0) & (expm1_arg > -750.0)
    ann_ret_dec[in_range] = np.expm1(expm1_arg[in_range])
    ann_ret_dec[has_bad] = -1.0
    del expm1_arg, in_range

    # O(T) window total return (strictly 0.0 for non-positive start)
    total_return = np.zeros(m, dtype=np.float64)
    pos_start = start_vals > 0.0
    np.divide(end_vals, start_vals, out=total_return, where=pos_start)
    total_return[pos_start] -= 1.0
    total_return *= 100.0

    ann_vol = np.zeros(m, dtype=np.float64)
    sortino = np.zeros(m, dtype=np.float64)
    max_dd = np.zeros(m, dtype=np.float64)

    # L2-cache-resident chunk size (~512 KiB per buffer)
    batch = max(1, 65536 // max(win, 1))
    r_swv = np.lib.stride_tricks.sliding_window_view(r, rw)
    v_swv = np.lib.stride_tricks.sliding_window_view(vals, win)
    buf = np.empty((batch, rw), dtype=np.float64)
    pbuf = np.empty((batch, win), dtype=np.float64)

    for b0 in range(0, m, batch):
        b1 = min(b0 + batch, m)
        bs = b1 - b0
        rs = r_swv[b0:b1]
        mean = rs.mean(axis=1, keepdims=True)
        c = buf[:bs]
        np.subtract(rs, mean, out=c)
        c *= c
        var = c.sum(axis=1) / rw
        vol_dec = np.sqrt(var) * sqrt_ann
        ann_vol[b0:b1] = vol_dec * 100.0

        np.subtract(rs, mar_daily, out=c)
        np.minimum(c, 0.0, out=c)
        c *= c
        ddev = np.sqrt(c.sum(axis=1) / rw) * sqrt_ann
        ann_slice = ann_ret_dec[b0:b1]
        excess = ann_slice - rfr
        s_slice = sortino[b0:b1]
        valid_ratio = (ddev > _VOL_EPS) & np.isfinite(ann_slice)
        np.divide(excess, ddev, out=s_slice, where=valid_ratio)
        s_slice[~valid_ratio] = 0.0

        vs = v_swv[b0:b1]
        pk = pbuf[:bs]
        np.maximum.accumulate(vs, axis=1, out=pk)
        if (pk > 0.0).all():
            np.divide(vs, pk, out=pk)
            pk -= 1.0
            np.min(pk, axis=1, out=max_dd[b0:b1])
            max_dd[b0:b1] *= 100.0
        else:
            pos_mask = pk > 0.0
            pk_copy = pk.copy()
            pk.fill(1.0)
            np.divide(vs, pk_copy, out=pk, where=pos_mask)
            pk -= 1.0
            pk[~pos_mask] = 0.0
            np.min(pk, axis=1, out=max_dd[b0:b1])
            max_dd[b0:b1] *= 100.0

    # Delegate only the sparse dirty windows (non-positive equity / wipeout) to compute_extended_metrics
    # so rolling metrics match single-series semantics identically.
    if dirty_win.any():
        for k in np.flatnonzero(dirty_win):
            ext = compute_extended_metrics(
                pd.Series(vals[k : k + win]),
                risk_free_rate=rfr,
                trading_days_per_year=ann_days,
                mar=mar_val,
            )
            total_return[k] = ext["total_return"]
            ann_ret_dec[k] = ext["annual_return"] / 100.0
            ann_vol[k] = ext["annual_volatility"]
            sortino[k] = ext["sortino_ratio"]
            max_dd[k] = ext["max_drawdown"]

    sharpe = np.zeros(m, dtype=np.float64)
    vol_dec_all = ann_vol / 100.0
    valid_sharpe = (vol_dec_all > _VOL_EPS) & np.isfinite(ann_ret_dec)
    np.divide(ann_ret_dec - rfr, vol_dec_all, out=sharpe, where=valid_sharpe)

    ann_return = ann_ret_dec * 100.0
    out_index = index[rw:] if index is not None else pd.RangeIndex(rw, n_vals)
    return pd.DataFrame(
        {
            "total_return": total_return,
            "annual_return": ann_return,
            "annual_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
        },
        index=out_index,
    )


def compute_metrics_batch(
    panel: pd.DataFrame,
    risk_free_rate: float = 0.02,
    trading_days_per_year: float = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Compute core performance metrics across all columns of a T x M panel in vectorized 2D NumPy."""
    rfr = _coerce_real_scalar(risk_free_rate, "risk_free_rate")
    ann_days = _coerce_positive_real(trading_days_per_year, "trading_days_per_year")

    arr, _, cols = _extract_panel_float64(panel)
    metric_names = [
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe_ratio",
        "max_drawdown",
    ]
    n_rows, n_cols = arr.shape
    if n_rows < 2 or n_cols == 0:
        return pd.DataFrame(0.0, index=cols, columns=metric_names, dtype=np.float64)

    # Fast fully-finite 2D vectorized path across all columns simultaneously
    # Process in row-strips so temporary working buffers stay L2/L3-cache-sized (~2 MiB max).
    finite_all = np.isfinite(arr).all(axis=0)
    out = np.zeros((n_cols, 5), dtype=np.float64)

    if finite_all.all():
        starts = arr[0]
        ends = arr[-1]
        valid_start = starts > 0.0

        # Total return & annual return
        tot = np.zeros(n_cols, dtype=np.float64)
        np.divide(ends, starts, out=tot, where=valid_start)
        tot -= 1.0
        tot *= 100.0
        tot[~valid_start] = 0.0
        out[:, 0] = tot

        ann_dec = np.full(n_cols, -1.0, dtype=np.float64)
        pos_both = valid_start & (ends > 0.0)
        if pos_both.any():
            pos_idx = np.flatnonzero(pos_both)
            exp_arg = (np.log(ends[pos_both]) - np.log(starts[pos_both])) * (ann_days / (n_rows - 1))
            ann_dec[pos_idx[exp_arg >= 700.0]] = np.inf
            ann_dec[pos_idx[exp_arg <= -750.0]] = -1.0
            in_rng = (exp_arg < 700.0) & (exp_arg > -750.0)
            if in_rng.any():
                ann_dec[pos_idx[in_rng]] = np.expm1(exp_arg[in_rng])
        ann_dec[valid_start & (ends <= 0.0)] = -1.0

        # Daily returns, volatility, Sharpe, and streaming drawdown via L2-resident block-Chan Welford
        pos_all_cols = valid_start & (ends > 0.0) & (arr > 0.0).all(axis=0)
        if pos_all_cols.any():
            col_idx = np.flatnonzero(pos_all_cols)
            sub = arr if col_idx.size == n_cols else np.ascontiguousarray(arr[:, col_idx])
            m_sub = sub.shape[1]
            sqrt_ann = math.sqrt(ann_days)
            block = 64
            r_buf = np.empty((min(block, n_rows - 1), m_sub), dtype=np.float64)
            b_cent = np.empty_like(r_buf)
            w_mean = np.zeros(m_sub, dtype=np.float64)
            w_m2 = np.zeros(m_sub, dtype=np.float64)
            w_count = 0
            running_peak = sub[0].copy()
            min_dd = np.zeros(m_sub, dtype=np.float64)
            row_dd = np.empty(m_sub, dtype=np.float64)

            for b0 in range(1, n_rows, block):
                b1 = min(b0 + block, n_rows)
                k = b1 - b0
                rb = r_buf[:k]
                bc = b_cent[:k]
                np.divide(sub[b0:b1], sub[b0 - 1 : b1 - 1], out=rb)
                rb -= 1.0
                b_mean = rb.mean(axis=0)
                np.subtract(rb, b_mean, out=bc)
                bc *= bc
                b_m2 = bc.sum(axis=0)
                if w_count == 0:
                    w_mean = b_mean
                    w_m2 = b_m2
                    w_count = k
                else:
                    new_count = w_count + k
                    delta = b_mean - w_mean
                    w_mean = w_mean + delta * (k / new_count)
                    w_m2 = w_m2 + b_m2 + (delta * delta) * (w_count * k / new_count)
                    w_count = new_count

                for t in range(b0, b1):
                    row = sub[t]
                    np.maximum(running_peak, row, out=running_peak)
                    np.divide(row, running_peak, out=row_dd)
                    row_dd -= 1.0
                    np.minimum(min_dd, row_dd, out=min_dd)

            vol_sub = np.sqrt(w_m2 / w_count) * sqrt_ann
            ann_sub = ann_dec[col_idx]
            out[col_idx, 1] = ann_sub * 100.0
            out[col_idx, 2] = vol_sub * 100.0
            sh_sub = np.zeros_like(vol_sub)
            np.divide(ann_sub - rfr, vol_sub, out=sh_sub, where=(vol_sub > _VOL_EPS) & np.isfinite(ann_sub))
            out[col_idx, 3] = sh_sub
            out[col_idx, 4] = min_dd * 100.0

        # Fallback for columns that start > 0 but hit <= 0 mid-series (e.g. total wipeout)
        dirty_start = valid_start & (~pos_all_cols)
        if dirty_start.any():
            for col_i in np.flatnonzero(dirty_start):
                m_dict = _compute_core_metrics_from_array(arr[:, col_i], rfr, ann_days)
                out[col_i, 0] = m_dict["total_return"]
                out[col_i, 1] = m_dict["annual_return"]
                out[col_i, 2] = m_dict["annual_volatility"]
                out[col_i, 3] = m_dict["sharpe_ratio"]
                out[col_i, 4] = m_dict["max_drawdown"]

        # Drawdown for non-positive-start columns (may still rise and fall from positive peaks)
        if (~valid_start).any():
            bad_idx = np.flatnonzero(~valid_start)
            sub_bad = arr[:, bad_idx]
            peaks = np.maximum.accumulate(sub_bad, axis=0)
            pos_pk = peaks > 0.0
            dd = np.zeros_like(sub_bad)
            np.divide(sub_bad, peaks, out=dd, where=pos_pk)
            dd -= 1.0
            dd[~pos_pk] = 0.0
            np.minimum(dd, 0.0, out=dd)
            out[bad_idx, 4] = dd.min(axis=0) * 100.0
        out[~valid_start, 3] = 0.0
    else:
        # Mixed panel: batch all finite columns together, clean only the sparse dirty columns
        if finite_all.any():
            clean_idx = np.flatnonzero(finite_all)
            sub_df = compute_metrics_batch(panel.iloc[:, clean_idx], rfr, ann_days)
            out[clean_idx] = sub_df.to_numpy(dtype=np.float64, copy=False)
        for col_i in np.flatnonzero(~finite_all):
            col_vals, _ = _extract_float64_1d(panel.iloc[:, col_i], name=str(cols[col_i]))
            m_dict = _compute_core_metrics_from_array(col_vals, rfr, ann_days)
            out[col_i, 0] = m_dict["total_return"]
            out[col_i, 1] = m_dict["annual_return"]
            out[col_i, 2] = m_dict["annual_volatility"]
            out[col_i, 3] = m_dict["sharpe_ratio"]
            out[col_i, 4] = m_dict["max_drawdown"]

    return pd.DataFrame(out, index=cols, columns=metric_names, dtype=np.float64)


# ============================================================================
# Alignment, Table Display, and Plotting
# ============================================================================

def align_portfolio_and_benchmarks(
    portfolio_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """Align portfolio equity and benchmark prices on common clean chronological dates.

    Handles duplicate timestamps, unsorted dates, mixed timezones, and non-finite values
    without mutating inputs.
    """
    if portfolio_df is None or portfolio_df.empty or benchmark_df is None or benchmark_df.empty:
        return pd.DataFrame(), []
    if "date" not in portfolio_df.columns or "equity" not in portfolio_df.columns:
        return pd.DataFrame(), []

    ps = portfolio_df[["date", "equity"]].copy()
    ps["date"] = pd.to_datetime(ps["date"])
    ps = ps.dropna(subset=["date"])
    if ps.empty:
        return pd.DataFrame(), []
    ps = ps.set_index("date")
    if not ps.index.is_unique:
        ps = ps[~ps.index.duplicated(keep="last")]
    if not ps.index.is_monotonic_increasing:
        ps = ps.sort_index(kind="mergesort")
    ps = ps.rename(columns={"equity": "Portfolio"})

    bs = benchmark_df.copy()
    dt_bs = pd.DatetimeIndex(pd.to_datetime(bs.index))
    if dt_bs.isna().any():
        bs = bs[~dt_bs.isna()].copy()
        dt_bs = pd.DatetimeIndex(pd.to_datetime(bs.index))
    if bs.empty:
        return pd.DataFrame(), []
    bs.index = dt_bs
    if not bs.index.is_unique:
        bs = bs[~bs.index.duplicated(keep="last")]
    if not bs.index.is_monotonic_increasing:
        bs = bs.sort_index(kind="mergesort")

    present_benchmarks = [c for c in ("SPY", "QQQ") if c in bs.columns]
    if not present_benchmarks:
        return pd.DataFrame(), []
    bs = bs[present_benchmarks]

    ps.index, bs.index = _align_two_datetime_indices(
        pd.DatetimeIndex(ps.index),
        pd.DatetimeIndex(bs.index),
    )
    # Re-deduplicate and sort after timezone stripping (handles DST fall-back wall-clock duplicates)
    if not ps.index.is_unique:
        ps = ps[~ps.index.duplicated(keep="last")]
    if not ps.index.is_monotonic_increasing:
        ps = ps.sort_index(kind="mergesort")
    if not bs.index.is_unique:
        bs = bs[~bs.index.duplicated(keep="last")]
    if not bs.index.is_monotonic_increasing:
        bs = bs.sort_index(kind="mergesort")

    combined = pd.concat([ps, bs], axis=1)
    required_cols = ["Portfolio"] + present_benchmarks
    combined = combined.dropna(subset=required_cols)
    if combined.empty:
        return combined, present_benchmarks

    # Filter out non-finite (+/-inf) entries consistently across Portfolio and all benchmarks
    vals_2d = combined[required_cols].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    finite_rows = np.isfinite(vals_2d).all(axis=1)
    if not finite_rows.all():
        combined = combined.loc[finite_rows]
    return combined, present_benchmarks


def compute_metrics_table(
    portfolio_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    risk_free_rate: Optional[float] = None,
) -> pd.DataFrame:
    """Return aligned performance metrics table for Portfolio and present benchmarks."""
    if risk_free_rate is not None:
        rfr = _coerce_real_scalar(risk_free_rate, "risk_free_rate")
    else:
        try:
            get_cfg = globals().get("get_config")
            if get_cfg is None:
                from src.config.settings import get_config as get_cfg
            cfg = get_cfg()
            rfr = _coerce_real_scalar(cfg.strategy.risk_free_rate, "risk_free_rate")
        except Exception:
            rfr = 0.02

    combined, present_benchmarks = align_portfolio_and_benchmarks(portfolio_df, benchmark_df)
    if len(combined) < 2 or not present_benchmarks:
        return pd.DataFrame()

    columns = ["Portfolio"] + present_benchmarks
    batch_df = compute_metrics_batch(combined[columns], risk_free_rate=rfr)

    start_dt = combined.index[0]
    end_dt = combined.index[-1]
    start_val = start_dt.date() if hasattr(start_dt, "date") else start_dt
    end_val = end_dt.date() if hasattr(end_dt, "date") else end_dt

    metrics_order = ["total_return", "annual_return", "annual_volatility", "sharpe_ratio", "max_drawdown"]
    metric_names = {
        "total_return": "Total Return (%)",
        "annual_return": "Annual Return (%)",
        "annual_volatility": "Annual Volatility (%)",
        "sharpe_ratio": "Sharpe Ratio",
        "max_drawdown": "Max Drawdown (%)",
    }

    rows: List[Dict[str, str]] = []
    start_row = {"Metric": "Start Date"}
    end_row = {"Metric": "End Date"}
    for col in columns:
        start_row[col] = f"{start_val}"
        end_row[col] = f"{end_val}"
    rows.append(start_row)
    rows.append(end_row)

    for m in metrics_order:
        row = {"Metric": metric_names[m]}
        for col in columns:
            val = float(batch_df.loc[col, m])
            row[col] = f"{val:.2f}" if m == "sharpe_ratio" else f"{val:.2f}%"
        rows.append(row)

    return pd.DataFrame(rows)


def display_metrics_table(
    portfolio_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    risk_free_rate: Optional[float] = None,
) -> None:
    """Display performance metrics for Portfolio/Benchmarks using aligned common non-null dates."""
    if portfolio_df is None or portfolio_df.empty or benchmark_df is None or benchmark_df.empty:
        print("No data available for metrics table.")
        return

    present_benchmarks = [c for c in ("SPY", "QQQ") if c in benchmark_df.columns]
    if not present_benchmarks:
        print("No benchmark columns (SPY/QQQ) available for metrics table.")
        return

    summary_df = compute_metrics_table(portfolio_df, benchmark_df, risk_free_rate=risk_free_rate)
    if summary_df.empty:
        print("Not enough aligned data to compute metrics.")
        return

    print("\nPerformance Metrics (Aligned):")
    print(summary_df.to_string(index=False))


def display_table(portfolio_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> None:
    """Display summary table."""
    if portfolio_df is None or portfolio_df.empty or benchmark_df is None or benchmark_df.empty:
        print("No data available for table.")
        return

    required_pf = {"date", "equity"}
    required_bm = {"SPY", "QQQ"}
    if not required_pf.issubset(portfolio_df.columns) or not required_bm.issubset(benchmark_df.columns):
        print("Missing required columns for table.")
        return

    summary = {
        "Metric": ["Start Date", "End Date", "Starting Value", "Ending Value", "Total Return (%)"],
        "Portfolio": [
            portfolio_df["date"].iloc[0].date(),
            portfolio_df["date"].iloc[-1].date(),
            f"${portfolio_df['equity'].iloc[0]:.2f}",
            f"${portfolio_df['equity'].iloc[-1]:.2f}",
            f"{calculate_returns(portfolio_df, 'equity'):.2f}%",
        ],
        "SPY": [
            benchmark_df.index[0].date(),
            benchmark_df.index[-1].date(),
            f"${benchmark_df['SPY'].iloc[0]:.2f}",
            f"${benchmark_df['SPY'].iloc[-1]:.2f}",
            f"{calculate_returns(benchmark_df, 'SPY'):.2f}%",
        ],
        "QQQ": [
            benchmark_df.index[0].date(),
            benchmark_df.index[-1].date(),
            f"${benchmark_df['QQQ'].iloc[0]:.2f}",
            f"${benchmark_df['QQQ'].iloc[-1]:.2f}",
            f"{calculate_returns(benchmark_df, 'QQQ'):.2f}%",
        ],
    }
    summary_df = pd.DataFrame(summary)
    print("\nPerformance Summary:")
    print(summary_df.to_string(index=False))


def plot_performance(portfolio_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> None:
    """Plot normalized performance using aligned dates across Portfolio and Benchmarks."""
    if portfolio_df is None or portfolio_df.empty or benchmark_df is None or benchmark_df.empty:
        print("No data available for plotting.")
        return

    combined, present_benchmarks = align_portfolio_and_benchmarks(portfolio_df, benchmark_df)
    if len(combined) < 2 or not present_benchmarks:
        print("No benchmark columns (SPY/QQQ) or not enough aligned data for plotting.")
        return

    required_cols = ["Portfolio"] + present_benchmarks
    normalized = combined[required_cols].copy()
    for col in required_cols:
        s0 = float(normalized[col].iloc[0])
        if math.isfinite(s0) and s0 > 0.0:
            normalized[col] = normalized[col] / s0

    plt_mod = globals().get("plt")
    if plt_mod is None:
        import matplotlib.pyplot as plt_mod

    plt_mod.figure(figsize=(12, 6))
    plt_mod.plot(combined.index, normalized["Portfolio"], label="Portfolio", linewidth=2)
    for name in present_benchmarks:
        plt_mod.plot(combined.index, normalized[name], label=name, linestyle="--")
    plt_mod.title("Normalized Performance Comparison")
    plt_mod.xlabel("Date")
    plt_mod.ylabel("Normalized Value")
    plt_mod.legend()
    plt_mod.grid(True)
    plt_mod.tight_layout()
    plt_mod.show()


def _build_manager_from_env() -> "AlpacaManager":
    """Create an AlpacaManager from environment variables and config."""
    from src.trading.alpaca_manager import (
        AlpacaManager,
        create_alpaca_account_from_env,
        create_multiple_accounts_from_config,
    )

    names_raw = os.getenv("APCA_ACCOUNTS", "").strip()
    if not names_raw:
        account = create_alpaca_account_from_env(name="default")
        return AlpacaManager([account])

    default_base = os.getenv("APCA_BASE_URL", "https://paper-api.alpaca.markets")
    cfg: Dict[str, Dict[str, str]] = {}
    for raw in [n.strip() for n in names_raw.split(",") if n.strip()]:
        tag = raw.upper()
        key = os.getenv(f"APCA_{tag}_API_KEY") or os.getenv("APCA_API_KEY")
        sec = os.getenv(f"APCA_{tag}_API_SECRET") or os.getenv("APCA_API_SECRET")
        base = os.getenv(f"APCA_{tag}_BASE_URL") or default_base
        if not key or not sec:
            raise ValueError(f"Missing API key/secret for account '{raw}' in .env")
        cfg[raw] = {"api_key": key, "api_secret": sec, "base_url": base}

    accounts = create_multiple_accounts_from_config(cfg)
    return AlpacaManager(accounts)


def run_multi_account_performance(
    manager: "AlpacaManager",
    account_names: Optional[List[str]] = None,
    plot: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Loop accounts and print metrics/plot per account using existing functions."""
    if account_names is None:
        account_names = manager.get_available_accounts()

    results: Dict[str, pd.DataFrame] = {}
    for name in account_names:
        try:
            manager.set_account(name)

            start = get_first_order_date(manager)
            if not start:
                print(f"[{name}] No order history. Skip.")
                continue
            if start.tzinfo is None:
                start = start.replace(tzinfo=timezone.utc)
            start = start - timedelta(days=1)
            end = datetime.now(timezone.utc)

            pf = get_portfolio_history(manager, start, end)
            bench = get_benchmark_data(
                start.date().isoformat(),
                (end + timedelta(days=1)).date().isoformat(),
            )

            if not bench.empty and not pf.empty:
                mask = np.isin(bench.index.date, pf["date"].dt.date.unique())
                bench = bench[mask]

            print(f"\n===== {name} =====")
            if pf.empty or bench.empty:
                print("No data available for this account/benchmark window.")
                continue

            display_metrics_table(pf, bench)
            if plot:
                plot_performance(pf, bench)

            results[name] = pf

        except Exception as e:
            print(f"[{name}] performance fetch failed: {e}")

    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    manager = _build_manager_from_env()
    names: List[str] = manager.get_available_accounts()
    print(f"Accounts loaded: {names}")

    for name in names:
        try:
            manager.set_account(name)

            start = get_first_order_date(manager)
            if not start:
                print(f"[{name}] No order history. Skip.")
                continue
            if start.tzinfo is None:
                start = start.replace(tzinfo=timezone.utc)
            start = start - timedelta(days=1)
            end = datetime.now(timezone.utc)

            pf = get_portfolio_history(manager, start, end)
            bench = get_benchmark_data(
                start.date().isoformat(),
                (end + timedelta(days=1)).date().isoformat(),
            )

            if not bench.empty and not pf.empty:
                mask = np.isin(bench.index.date, pf["date"].dt.date.unique())
                bench = bench[mask]

            print(f"\n===== {name} =====")
            if pf.empty or bench.empty:
                print("No data available for this account/benchmark window.")
                continue

            display_metrics_table(pf, bench)
            plot_performance(pf, bench)

        except Exception as e:
            print(f"[{name}] performance fetch failed: {e}")


if __name__ == "__main__":
    main()
