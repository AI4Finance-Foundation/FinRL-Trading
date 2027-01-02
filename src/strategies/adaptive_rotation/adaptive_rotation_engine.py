"""
Adaptive Rotation Engine
========================

Main strategy engine that orchestrates all modules.

High-Level API:
    engine = AdaptiveRotationEngine(config)
    weights, audit_log = engine.run(price_data, as_of_date)

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date as _date, datetime
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from .config_loader import AdaptiveRotationConfig, load_config
from .data_preprocessor import DataPreprocessor, get_data_as_of_date
from .exception_framework import ExceptionDetector
from .group_strength import analyze_group_strength, compute_group_returns
from .intra_group_ranking import IntraGroupRanker
from .market_regime import detect_market_regime
from .portfolio_builder import PortfolioBuilder, PortfolioWeights
from .risk_manager import PositionState, RiskManager


DateLike = Union[str, _date, datetime, pd.Timestamp, np.datetime64]
_EMPTY_SERIES = pd.Series(
    dtype=np.float64,
    index=pd.DatetimeIndex([], dtype="datetime64[ns]"),
)


def _normalize_as_of_timestamp(value: DateLike) -> pd.Timestamp:
    """Normalize a scalar date-like value to a tz-naive UTC pd.Timestamp, rejecting NaT/None."""
    if type(value) is pd.Timestamp:
        if pd.isna(value):
            raise ValueError(f"Invalid as_of_date: {value!r}")
        return value.tz_convert("UTC").tz_localize(None) if value.tzinfo is not None else value

    if value is None or isinstance(value, (list, tuple, set, dict, np.ndarray, pd.Index, pd.Series)):
        raise ValueError(f"Expected a scalar date-like value, got {type(value).__name__}")

    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid as_of_date: {value!r}")
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def _normalize_index_to_utc_naive(idx: pd.Index) -> pd.DatetimeIndex:
    """Convert any DatetimeIndex or date-like Index to tz-naive UTC DatetimeIndex."""
    if type(idx) is pd.DatetimeIndex:
        return idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
    try:
        dt_idx = pd.DatetimeIndex(idx)
    except (TypeError, ValueError):
        dt_idx = pd.DatetimeIndex(pd.to_datetime(idx, utc=True))
    return dt_idx.tz_convert("UTC").tz_localize(None) if dt_idx.tz is not None else dt_idx


def _lookup_price_as_of(series: pd.Series, as_of_ts: pd.Timestamp) -> float:
    """Extract latest finite price at or before tz-naive UTC ``as_of_ts``."""
    if series is None or len(series) == 0:
        return float("nan")

    idx = _normalize_index_to_utc_naive(series.index)
    if idx is not series.index:
        series = series.copy(deep=False)
        series.index = idx
    if idx.hasnans:
        valid = idx.notna()
        series = series[valid]
        idx = series.index
        if len(series) == 0:
            return float("nan")

    if idx.is_monotonic_increasing and idx.is_unique:
        pos = int(idx.searchsorted(as_of_ts, side="right"))
        if pos == 0:
            return float("nan")
        return _extract_last_price_safe(series.iloc[pos - 1 : pos])

    if not idx.is_unique:
        keep = ~idx.duplicated(keep="last")
        series = series[keep]
        idx = series.index
    if not idx.is_monotonic_increasing:
        series = series.sort_index()
        idx = series.index
    pos = int(idx.searchsorted(as_of_ts, side="right"))
    if pos == 0:
        return float("nan")
    return _extract_last_price_safe(series.iloc[pos - 1 : pos])


def _series_tail_returns(series: pd.Series) -> pd.Series:
    """
    Compute simple period-over-period returns with fill_method=None semantics
    and ±inf -> NaN sanitization directly on a contiguous float64 tail view.
    """
    n = len(series)
    if n < 2:
        return pd.Series(
            np.empty(0, dtype=np.float64),
            index=series.index[:0],
            dtype=np.float64,
        )

    vals = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    prev = vals[:-1]
    curr = vals[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = (curr - prev) / prev
    if not np.isfinite(rets).all():
        rets = np.where(np.isfinite(rets), rets, np.nan)
    return pd.Series(rets, index=series.index[1:], copy=False)


def _extract_last_price_safe(series: pd.Series) -> float:
    """Extract the latest price as float64, safely mapping pandas pd.NA to np.nan."""
    if len(series) == 0:
        return float("nan")
    if series.dtype == np.float64:
        return float(series.iloc[-1])
    arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    return float(arr[-1])


# ============================================================================
# Audit Log
# ============================================================================

@dataclass
class AuditLog:
    """Complete decision trace for explainability"""
    date: pd.Timestamp

    # Input summary
    data_summary: Dict[str, Any]

    # Market regime
    regime: Dict[str, Any]

    # Signal generation
    group_strength: Dict[str, Any]
    asset_ranking: Dict[str, Any]

    # Exception framework
    exceptions: Dict[str, Any]

    # Portfolio construction
    portfolio: Dict[str, Any]

    # Risk management
    risk: Dict[str, Any]

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)

    def to_json(self, path: str, indent: int = 2):
        """Save as JSON file"""
        output = self.to_dict()

        # Convert Timestamp to string
        if isinstance(output['date'], pd.Timestamp):
            output['date'] = output['date'].strftime('%Y-%m-%d')

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            json.dump(output, f, indent=indent, default=str)


# ============================================================================
# Main Engine
# ============================================================================

class AdaptiveRotationEngine:
    """
    Main strategy engine
    """

    def __init__(
        self,
        config: Optional[Union[str, Path, AdaptiveRotationConfig]] = None,
        config_path: Optional[Union[str, Path]] = None,
        data_preprocessor: Optional[DataPreprocessor] = None,
    ):
        """
        Initialize strategy engine

        Args:
            config: Config object, path to YAML, or None
            config_path: Alternative way to specify config path
            data_preprocessor: Optional DataPreprocessor instance for accessing daily data
        """
        if config_path is not None:
            self.config = load_config(str(config_path))
        elif isinstance(config, (str, Path)):
            self.config = load_config(str(config))
        elif isinstance(config, AdaptiveRotationConfig):
            self.config = config
        else:
            raise ValueError("Must provide either config or config_path")

        self.data_preprocessor = data_preprocessor
        self._init_modules()
        self._current_positions: Dict[str, PositionState] = {}

    def _init_modules(self):
        """Initialize all strategy modules"""
        self.regime_config = self.config.market_regime
        self.fast_config = self.config.fast_risk_off

        self.intra_group_ranker = IntraGroupRanker(
            lookback_weeks=self.config.ranking.zscore_window or 12,
            robust=self.config.ranking.robust,
        )
        self.exception_detector = ExceptionDetector.from_config(self.config)
        self.risk_manager = RiskManager.from_config(self.config)
        self.portfolio_builder = PortfolioBuilder(self.config)

    def _compute_lookback_requirements(self) -> Tuple[int, Dict[str, int]]:
        """
        Compute exact trailing bar lookbacks required by downstream modules
        from the current strategy configuration.
        """
        gs_lb = int(self.config.group_strength.lookback_weeks)
        rank_lb = int(self.config.ranking.zscore_window or 12)
        strong_cfg = self.config.exception.strong_signal
        ss_lb = (
            int(strong_cfg.return_lookback_weeks) + 1
            if (strong_cfg is not None and strong_cfg.enabled)
            else 0
        )

        base_lb = max(gs_lb + 1, rank_lb + 1, ss_lb)

        slow_cfg = self.config.market_regime.slow_regime
        fast_lb = int(self.config.fast_risk_off.price_shock.lookback_days) + 1

        spx_lb = max(base_lb, int(slow_cfg.trend_ma_weeks), int(slow_cfg.drawdown_weeks), fast_lb)
        vix_weekly_lb = max(base_lb, int(slow_cfg.volatility.vix_lookback_years) * 52)
        vix_lb = (
            vix_weekly_lb
            if self.data_preprocessor is not None
            else max(vix_weekly_lb, int(slow_cfg.volatility.vix_lookback_years) * 252 + 1)
        )

        bench_sym = self.config.benchmark.excess_return_benchmark or "QQQ"
        bench_lb = max(base_lb, fast_lb)

        symbol_lookbacks: Dict[str, int] = {
            "^GSPC": spx_lb,
            "^VIX": vix_lb,
            "QQQ": max(bench_lb, base_lb),
        }
        symbol_lookbacks[bench_sym] = max(symbol_lookbacks.get(bench_sym, 0), bench_lb)
        return base_lb, symbol_lookbacks

    def _slice_prices_as_of(
        self,
        prices_dict: Dict[str, pd.Series],
        as_of_date: pd.Timestamp,
        needed_symbols: Set[str],
    ) -> Tuple[Dict[str, pd.Series], int, Tuple[Optional[str], Optional[str]]]:
        """
        Strictly point-in-time tail slicing using O(log T) searchsorted on monotonic
        unique indices, with full-series keep-last deduplication and sorting fallback
        for duplicate or unsorted indices.

        Unused universe symbols are counted in ``symbols_available`` and
        ``date_range`` without allocating Series slices.
        """
        as_of_ts = _normalize_as_of_timestamp(as_of_date)
        default_lb, special_lbs = self._compute_lookback_requirements()
        prices_as_of: Dict[str, pd.Series] = {}
        symbols_available = 0
        min_first: Optional[pd.Timestamp] = None
        max_last: Optional[pd.Timestamp] = None

        ext_dtype_cls = pd.api.extensions.ExtensionDtype
        float64_dtype = np.dtype(np.float64)

        # Call-local memoization strictly within this single _slice_prices_as_of invocation
        # (no cross-call state) to avoid re-normalizing and re-searching identical index objects
        # shared across hundreds of symbols in the same universe.
        tz_norm_cache: Dict[int, Tuple[pd.Index, pd.DatetimeIndex]] = {}
        idx_info_cache: Dict[int, Tuple[pd.DatetimeIndex, bool, int, Optional[pd.Timestamp], Optional[pd.Timestamp]]] = {}

        for sym, raw_series in prices_dict.items():
            if raw_series is None or len(raw_series) == 0:
                continue

            raw_idx = raw_series.index
            cached_norm = tz_norm_cache.get(id(raw_idx))
            if cached_norm is not None and cached_norm[0] is raw_idx:
                idx = cached_norm[1]
            else:
                idx = _normalize_index_to_utc_naive(raw_idx)
                tz_norm_cache[id(raw_idx)] = (raw_idx, idx)

            if idx is not raw_idx:
                raw_series = raw_series.copy(deep=False)
                raw_series.index = idx

            if idx.hasnans:
                valid = idx.notna()
                raw_series = raw_series[valid]
                idx = raw_series.index
                if len(raw_series) == 0:
                    continue

            cached = idx_info_cache.get(id(idx))
            if cached is not None and cached[0] is idx:
                _, is_clean, pos, cached_first, cached_last = cached
                if not is_clean:
                    # Non-monotonic or non-unique index: always deduplicate & sort full series
                    series = raw_series[~idx.duplicated(keep="last")] if not idx.is_unique else raw_series
                    if not series.index.is_monotonic_increasing:
                        series = series.sort_index()
                    idx_s = series.index
                    pos = int(idx_s.searchsorted(as_of_ts, side="right"))
                    if pos == 0:
                        continue
                    first_ts = idx_s[0]
                    last_ts = idx_s[pos - 1]
                else:
                    series = raw_series
                    first_ts = cached_first
                    last_ts = cached_last
                if pos == 0 or first_ts is None or last_ts is None:
                    continue
            else:
                is_clean = bool(idx.is_monotonic_increasing and idx.is_unique)
                if is_clean:
                    series = raw_series
                    pos = int(idx.searchsorted(as_of_ts, side="right"))
                    first_ts = idx[0]
                    if pos > 0:
                        last_ts = idx[pos - 1]
                        idx_info_cache[id(idx)] = (idx, True, pos, first_ts, last_ts)
                    else:
                        last_ts = None
                        idx_info_cache[id(idx)] = (idx, True, 0, first_ts, None)
                else:
                    series = raw_series[~idx.duplicated(keep="last")] if not idx.is_unique else raw_series
                    if not series.index.is_monotonic_increasing:
                        series = series.sort_index()
                    idx_s = series.index
                    pos = int(idx_s.searchsorted(as_of_ts, side="right"))
                    if len(idx_s) == 0:
                        continue
                    first_ts = idx_s[0]
                    last_ts = idx_s[pos - 1] if pos > 0 else None
                    idx_info_cache[id(idx)] = (idx, False, 0, None, None)

                if pos == 0 or first_ts is None or last_ts is None:
                    continue

            symbols_available += 1
            if min_first is None or first_ts < min_first:
                min_first = first_ts
            if max_last is None or last_ts > max_last:
                max_last = last_ts

            if sym not in needed_symbols:
                continue

            lb = special_lbs.get(sym, default_lb)
            start = pos - lb if pos > lb else 0
            sliced = series if (start == 0 and pos == len(series)) else series.iloc[start:pos]

            # Safely coerce nullable ExtensionDtype (e.g. Float64/Int64 with pd.NA) or non-float64
            dtype = sliced.dtype
            if isinstance(dtype, ext_dtype_cls) or dtype != float64_dtype:
                vals = sliced.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
                sliced = pd.Series(vals, index=sliced.index, copy=False)

            prices_as_of[sym] = sliced

        if symbols_available == 0 or min_first is None or max_last is None:
            date_range: Tuple[Optional[str], Optional[str]] = (None, None)
        else:
            date_range = (min_first.strftime('%Y-%m-%d'), max_last.strftime('%Y-%m-%d'))

        return prices_as_of, symbols_available, date_range

    def run(
        self,
        price_data: Union[pd.DataFrame, Dict[str, pd.Series]],
        as_of_date: DateLike,
        current_positions: Optional[Dict[str, PositionState]] = None,
        mode: str = "backtest",
    ) -> Tuple[PortfolioWeights, AuditLog]:
        """
        Generate portfolio weights for a single decision point.
        """
        as_of_ts = _normalize_as_of_timestamp(as_of_date)

        if isinstance(price_data, pd.DataFrame):
            prices_dict = self._dataframe_to_dict(price_data)
        else:
            prices_dict = price_data

        if current_positions is None:
            current_positions = self._current_positions

        # Determine symbols needed by downstream modules so unused universe tickers skip slicing
        needed_symbols: Set[str] = {"^GSPC", "^VIX", "QQQ"}
        needed_symbols.add(self.config.benchmark.excess_return_benchmark or "QQQ")
        for group_cfg in self.config.asset_groups.values():
            needed_symbols.update(group_cfg.symbols)
        if current_positions:
            needed_symbols.update(current_positions.keys())

        # Strictly point-in-time tail slicing (zero lookahead, O(log T) per symbol)
        prices_as_of, symbols_available, date_range = self._slice_prices_as_of(
            prices_dict,
            as_of_ts,
            needed_symbols,
        )

        audit_data: Dict[str, Any] = {
            'data_summary': {
                'symbols_available': symbols_available,
                'date_range': date_range,
                'as_of_date': as_of_ts.strftime('%Y-%m-%d'),
            }
        }

        # === STEP 1: Market Regime Detection ===
        regime_result = self._detect_regime(prices_as_of, as_of_ts)
        audit_data['regime'] = self._audit_regime(regime_result)

        # === STEP 2: Group Strength Analysis ===
        group_strength = self._analyze_group_strength(prices_as_of, as_of_ts)
        audit_data['group_strength'] = self._audit_group_strength(group_strength)

        # === STEP 3: Intra-Group Ranking ===
        group_rankings = self._rank_assets_in_groups(
            prices_as_of,
            group_strength.active_groups,
            as_of_ts,
        )
        audit_data['asset_ranking'] = self._audit_asset_ranking(group_rankings)

        # === STEP 4: Exception Detection ===
        exceptions = self._detect_exceptions(
            group_rankings,
            prices_as_of,
            as_of_ts,
        )
        audit_data['exceptions'] = self._audit_exceptions(exceptions)

        # === STEP 5: Risk Management ===
        risk_result = self._check_stops(current_positions, prices_as_of, as_of_ts)
        audit_data['risk'] = self._audit_risk(risk_result)

        # Update positions
        self._current_positions = risk_result.updated_positions

        # === STEP 6: Portfolio Construction ===
        portfolio_result = self.portfolio_builder.build(
            regime_result=regime_result,
            group_strength=group_strength,
            group_rankings=group_rankings,
            exceptions=exceptions,
            as_of_date=as_of_ts,
        )

        audit_data['portfolio'] = self._audit_portfolio(portfolio_result)
        audit_data['metadata'] = {
            'mode': mode,
            'strategy_version': self.config.strategy.version,
            'config_hash': self.config.compute_config_hash(),
        }

        audit_log = AuditLog(
            date=as_of_ts,
            **audit_data,
        )

        return portfolio_result.portfolio, audit_log

    def run_backtest(
        self,
        price_data: Union[pd.DataFrame, Dict[str, pd.Series]],
        rebalance_dates: Iterable[DateLike],
        initial_positions: Optional[Dict[str, PositionState]] = None,
        mode: str = "backtest",
    ) -> List[Dict[str, Any]]:
        """
        Run a multi-period backtest sequentially across chronological rebalance dates.

        Converts DataFrame input once and passes point-in-time price data into
        ``run()`` at each rebalance date with strict zero-lookahead semantics.
        """
        if isinstance(price_data, pd.DataFrame):
            prices_dict = self._dataframe_to_dict(price_data)
        else:
            prices_dict = price_data

        norm_dates = sorted(_normalize_as_of_timestamp(d) for d in rebalance_dates)
        current_positions: Dict[str, PositionState] = (
            dict(initial_positions) if initial_positions is not None else {}
        )

        results: List[Dict[str, Any]] = []
        for dt in norm_dates:
            weights, audit_log = self.run(
                price_data=prices_dict,
                as_of_date=dt,
                current_positions=current_positions,
                mode=mode,
            )

            next_positions: Dict[str, PositionState] = {}
            updated_pos = self._current_positions
            for sym, w in weights.weights.items():
                if w <= 0.0:
                    continue
                if sym in updated_pos:
                    # Preserve entry_date, entry_price, peak_price, and cooldown state for continuing positions
                    next_positions[sym] = updated_pos[sym]
                elif sym in prices_dict:
                    px = _lookup_price_as_of(prices_dict[sym], dt)
                    if np.isfinite(px) and px > 0.0:
                        next_positions[sym] = self.risk_manager.create_position(sym, dt, px)

            current_positions = next_positions
            results.append({
                'date': dt,
                'weights': weights,
                'audit': audit_log,
            })

        self._current_positions = current_positions
        return results

    def _dataframe_to_dict(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """
        Convert a long-format price DataFrame [date, symbol, close] to a dict of
        chronologically sorted, deduplicated tz-naive UTC float64 Series in a single grouping pass.
        """
        if df.empty:
            return {}

        required_cols = ("date", "symbol", "close")
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"price_data DataFrame missing required columns: {missing}")

        close_col = df["close"]
        if isinstance(close_col.dtype, pd.api.extensions.ExtensionDtype) or close_col.dtype != np.float64:
            close_vals = close_col.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        else:
            close_vals = close_col.to_numpy(copy=False)

        date_idx = _normalize_index_to_utc_naive(df["date"])
        sym_arr = df["symbol"].to_numpy(copy=False)
        if date_idx.hasnans:
            valid = date_idx.notna()
            if not valid.any():
                return {}
            date_idx = date_idx[valid]
            close_vals = close_vals[valid]
            sym_arr = sym_arr[valid]

        global_sorted_unique = date_idx.is_monotonic_increasing and date_idx.is_unique

        # Fast path for stacked long-format panel DataFrames with equal-sized sorted symbol blocks
        codes, uniques = pd.factorize(sym_arr, sort=False)
        n_groups = len(uniques)
        n_rows = len(date_idx)
        if n_groups > 0 and bool((codes >= 0).all()) and n_rows % n_groups == 0:
            n_bars = n_rows // n_groups
            if n_groups == 1 or np.array_equal(
                codes.reshape(n_groups, n_bars),
                np.broadcast_to(
                    np.arange(n_groups, dtype=codes.dtype)[:, None],
                    (n_groups, n_bars),
                ),
            ):
                first_idx = date_idx[:n_bars]
                if (
                    first_idx.is_monotonic_increasing
                    and first_idx.is_unique
                    and (
                        n_groups == 1
                        or np.array_equal(
                            date_idx.asi8.reshape(n_groups, n_bars),
                            np.broadcast_to(first_idx.asi8, (n_groups, n_bars)),
                        )
                    )
                ):
                    prices_dict: Dict[str, pd.Series] = {}
                    for i, sym in enumerate(uniques):
                        s_i = i * n_bars
                        e_i = s_i + n_bars
                        prices_dict[sym] = pd.Series(
                            close_vals[s_i:e_i],
                            index=first_idx,
                            copy=False,
                        )
                    return prices_dict

        # General single-pass groupby path (handles unsorted / duplicate / ragged / null-symbol panels)
        work_df = pd.DataFrame(
            {"symbol": sym_arr, "date": date_idx, "close": close_vals}
        )
        prices_dict = {}
        if global_sorted_unique:
            for sym, grp in work_df.groupby("symbol", sort=False, observed=True):
                sub_idx = pd.DatetimeIndex(grp["date"])
                prices_dict[sym] = pd.Series(
                    grp["close"].to_numpy(dtype=np.float64, copy=False),
                    index=sub_idx,
                    copy=False,
                )
        else:
            for sym, grp in work_df.groupby("symbol", sort=False, observed=True):
                sub_idx = pd.DatetimeIndex(grp["date"])
                sub_vals = grp["close"].to_numpy(dtype=np.float64, copy=False)
                if not sub_idx.is_unique:
                    keep = ~sub_idx.duplicated(keep="last")
                    sub_idx = sub_idx[keep]
                    sub_vals = sub_vals[keep]
                if not sub_idx.is_monotonic_increasing:
                    order = np.argsort(sub_idx.asi8, kind="mergesort")
                    sub_idx = sub_idx[order]
                    sub_vals = sub_vals[order]
                prices_dict[sym] = pd.Series(sub_vals, index=sub_idx, copy=False)

        return prices_dict

    def _detect_regime(
        self,
        prices: Dict[str, pd.Series],
        as_of_date: pd.Timestamp,
    ):
        """Run market regime detection"""
        spx_weekly = prices.get("^GSPC", _EMPTY_SERIES)
        vix_weekly = prices.get("^VIX", _EMPTY_SERIES)
        qqq_weekly = prices.get("QQQ", _EMPTY_SERIES)

        spx_daily = spx_weekly
        qqq_daily = qqq_weekly
        vix_daily = vix_weekly

        if self.data_preprocessor is not None:
            try:
                daily_data = self.data_preprocessor.get_daily_data_as_of(
                    as_of_date=as_of_date,
                    symbols=["^GSPC", "^VIX", "QQQ"],
                )
                spx_daily = daily_data.get("^GSPC", spx_weekly)
                vix_daily = daily_data.get("^VIX", vix_weekly)
                qqq_daily = daily_data.get("QQQ", qqq_weekly)
            except Exception as e:
                print(f"Warning: Could not load daily data, using weekly as proxy: {e}")

        return detect_market_regime(
            spx_weekly=spx_weekly,
            vix_weekly=vix_weekly,
            spx_daily=spx_daily,
            qqq_daily=qqq_daily,
            vix_daily=vix_daily,
            as_of_date=as_of_date,
            config=self.config,
        )

    def _analyze_group_strength(
        self,
        prices: Dict[str, pd.Series],
        as_of_date: pd.Timestamp,
    ):
        """Run group strength analysis"""
        return analyze_group_strength(prices, self.config, as_of_date)

    def _rank_assets_in_groups(
        self,
        prices: Dict[str, pd.Series],
        active_groups: List[str],
        as_of_date: pd.Timestamp,
    ):
        """Rank assets within each active group, computing returns once for active members"""
        if not active_groups:
            return {}

        group_members_dict: Dict[str, List[str]] = {}
        active_symbols: Set[str] = set()

        for group_name in active_groups:
            if group_name not in self.config.asset_groups:
                continue
            members = self.config.get_group_symbols(group_name)
            group_members_dict[group_name] = members
            active_symbols.update(members)

        if not group_members_dict:
            return {}

        asset_returns_dict = {
            sym: _series_tail_returns(prices[sym])
            for sym in active_symbols
            if sym in prices
        }

        group_returns_dict: Dict[str, pd.Series] = {}
        for group_name, members in group_members_dict.items():
            member_rets = {sym: asset_returns_dict[sym] for sym in members if sym in asset_returns_dict}
            if member_rets:
                group_returns_dict[group_name] = pd.DataFrame(member_rets).mean(axis=1)
            else:
                group_returns_dict[group_name] = pd.Series(dtype=np.float64)

        return self.intra_group_ranker.rank_multiple_groups(
            asset_returns_dict=asset_returns_dict,
            group_returns_dict=group_returns_dict,
            group_members_dict=group_members_dict,
            active_groups=active_groups,
            as_of_date=as_of_date,
            top_n=self.config.ranking.top_n_per_group,
        )

    def _detect_exceptions(
        self,
        group_rankings: Dict,
        prices_as_of: Dict[str, pd.Series],
        as_of_date: pd.Timestamp,
    ):
        """Detect exception assets"""
        all_zscores = {}

        for group_name, ranking in group_rankings.items():
            for symbol, score in ranking.asset_scores.items():
                if score.is_valid:
                    all_zscores[symbol] = pd.Series(
                        [score.zscore],
                        index=[as_of_date],
                    )

        benchmark_symbol = self.config.benchmark.excess_return_benchmark or "QQQ"
        benchmark_prices = prices_as_of.get(benchmark_symbol, None)

        return self.exception_detector.detect_exceptions(
            all_zscores,
            as_of_date,
            asset_prices=prices_as_of,
            benchmark_prices=benchmark_prices,
        )

    def _check_stops(
        self,
        positions: Dict[str, PositionState],
        prices: Dict[str, pd.Series],
        as_of_date: pd.Timestamp,
    ):
        """Check stop-loss conditions only for held positions"""
        current_prices: Dict[str, float] = {}
        if positions:
            for symbol in positions:
                price_series = prices.get(symbol)
                if price_series is not None and len(price_series) > 0:
                    current_prices[symbol] = _extract_last_price_safe(price_series)

        return self.risk_manager.check_stops(
            positions,
            current_prices,
            as_of_date,
        )

    # === Audit Log Helpers ===

    def _audit_regime(self, regime_result) -> Dict:
        """Create regime audit section"""
        return {
            'slow_regime': {
                'state': regime_result.slow_regime.state.value,
                'group_cap': regime_result.slow_regime.group_cap,
                'cash_floor': regime_result.slow_regime.cash_floor,
                'is_persistent': regime_result.slow_regime.is_persistent,
                'signals': {
                    'trend_deterioration': regime_result.slow_regime.signals.trend_deterioration,
                    'drawdown_stress': regime_result.slow_regime.signals.drawdown_stress,
                    'volatility_stress': regime_result.slow_regime.signals.volatility_stress,
                    'risk_score': regime_result.slow_regime.signals.risk_score,
                },
            },
            'fast_risk_off': {
                'is_active': regime_result.fast_risk_off.is_active,
                'days_remaining': regime_result.fast_risk_off.days_remaining,
                'price_shock': regime_result.fast_risk_off.price_shock,
                'volatility_shock': regime_result.fast_risk_off.volatility_shock,
            },
            'effective': {
                'state': regime_result.effective_state,
                'group_cap': regime_result.effective_group_cap,
                'cash_floor': regime_result.effective_cash_floor,
            },
        }

    def _audit_group_strength(self, group_strength) -> Dict:
        """Create group strength audit section"""
        return {
            'ranked_groups': group_strength.ranked_groups,
            'active_groups': group_strength.active_groups,
            'metrics': {
                name: {
                    'information_ratio': metrics.information_ratio,
                    'excess_return': metrics.excess_return,
                    'is_valid': metrics.is_valid,
                    'rank': metrics.rank,
                }
                for name, metrics in group_strength.groups.items()
            },
        }

    def _audit_asset_ranking(self, group_rankings: Dict) -> Dict:
        """Create asset ranking audit section"""
        return {
            group_name: {
                'ranked_assets': ranking.ranked_assets,
                'top_n_selected': ranking.top_n_assets,
                'scores': {
                    symbol: {
                        'zscore': score.zscore,
                        'residual_momentum': score.residual_momentum,
                        'rank': score.rank,
                    }
                    for symbol, score in ranking.asset_scores.items()
                    if score.is_valid
                },
            }
            for group_name, ranking in group_rankings.items()
        }

    def _audit_exceptions(self, exceptions) -> Dict:
        """Create exceptions audit section"""
        return {
            'qualified_count': len(exceptions.exceptions),
            'qualified_symbols': exceptions.get_qualified_symbols(),
            'candidates': {
                symbol: {
                    'trigger_count': exc.trigger_count,
                    'qualifies': exc.qualifies,
                    'latest_zscore': exc.latest_zscore,
                    'trigger_dates': exc.trigger_dates,
                    'strong_signal_qualified': exc.strong_signal_qualified,
                    'strong_signal_return': exc.strong_signal_return,
                    'strong_signal_benchmark_return': exc.strong_signal_benchmark_return,
                    'strong_signal_reason': exc.strong_signal_reason,
                }
                for symbol, exc in exceptions.candidates.items()
            },
        }

    def _audit_risk(self, risk_result) -> Dict:
        """Create risk audit section"""
        return {
            'stops_triggered': len(risk_result.triggered_stops),
            'stopped_symbols': risk_result.get_stopped_symbols(),
            'cooldowns_active': {
                sym: date.strftime('%Y-%m-%d')
                for sym, date in risk_result.cooldowns_active.items()
            },
            'stop_details': [
                {
                    'symbol': stop.symbol,
                    'type': stop.trigger_type,
                    'loss_from_entry': stop.loss_from_entry_pct,
                    'loss_from_peak': stop.loss_from_peak_pct,
                }
                for stop in risk_result.triggered_stops
            ],
        }

    def _audit_portfolio(self, portfolio_result) -> Dict:
        """Create portfolio audit section"""
        portfolio = portfolio_result.portfolio

        return {
            'weights': portfolio.weights,
            'cash_weight': portfolio.cash_weight,
            'invested_weight': portfolio.get_invested_weight(),
            'active_groups': portfolio.active_groups,
            'exception_symbols': portfolio.exception_symbols,
            'regime_state': portfolio.regime_state,
            'risk_budget': portfolio.risk_budget,
            'group_budgets': portfolio.group_budgets,
            'constraints': portfolio_result.constraints_applied,
            'warnings': portfolio_result.warnings,
        }

    def get_current_positions(self) -> Dict[str, PositionState]:
        """Get current position states"""
        return self._current_positions.copy()

    def get_config(self) -> AdaptiveRotationConfig:
        """Get strategy configuration"""
        return self.config

    @staticmethod
    def export_weights_to_dataframe(
        results: List[Dict],
        all_symbols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Export portfolio weights to a DataFrame for analysis.
        """
        n_rows = len(results)
        if all_symbols is None:
            all_symbols_set: Set[str] = set()
            for r in results:
                all_symbols_set.update(r['weights'].weights.keys())
            all_symbols = sorted(all_symbols_set)

        columns = ['date'] + all_symbols + ['cash', 'regime']
        if n_rows == 0:
            return pd.DataFrame(columns=columns)

        dates_col = [
            r['date'].strftime('%Y-%m-%d') if hasattr(r['date'], 'strftime') else str(r['date'])
            for r in results
        ]
        cash_col = np.empty(n_rows, dtype=np.float64)
        regime_col = [r['weights'].regime_state for r in results]

        n_syms = len(all_symbols)
        weight_matrix = np.zeros((n_rows, n_syms), dtype=np.float64)
        sym_to_col = {sym: i for i, sym in enumerate(all_symbols)}

        for row_idx, r in enumerate(results):
            w_obj = r['weights']
            cash_col[row_idx] = w_obj.cash_weight
            for sym, w in w_obj.weights.items():
                col_idx = sym_to_col.get(sym)
                if col_idx is not None:
                    weight_matrix[row_idx, col_idx] = w

        data: Dict[str, Any] = {'date': dates_col}
        for col_idx, sym in enumerate(all_symbols):
            data[sym] = weight_matrix[:, col_idx]
        data['cash'] = cash_col
        data['regime'] = regime_col

        return pd.DataFrame(data, columns=columns)


if __name__ == "__main__":
    """Quick test of engine"""

    print("Testing Adaptive Rotation Engine")
    print("=" * 60)

    print("\n[Test] Initializing engine...")
    engine = AdaptiveRotationEngine(
        config_path="src/strategies/AdaptiveRotationConf_v1.2.1.yaml"
    )
    print("  ✓ Engine initialized")

    dates = pd.date_range("2023-01-01", "2024-12-31", freq="W-FRI")
    prices = {}
    for sym in ["^GSPC", "^VIX", "QQQ"]:
        prices[sym] = pd.Series(
            100 + pd.Series(range(len(dates))).values * 0.5,
            index=dates,
        )
    for sym in ["AAPL", "MSFT", "NVDA", "XOM", "CVX"]:
        prices[sym] = pd.Series(
            100 + pd.Series(range(len(dates))).values * 0.3,
            index=dates,
        )

    print("\n[Test] Running strategy...")
    test_date = pd.Timestamp("2024-06-30")

    weights, audit = engine.run(price_data=prices, as_of_date=test_date)
    print("  ✓ Strategy run complete")
    print(f"\n  Portfolio:")
    print(f"    Invested: {weights.get_invested_weight():.1%}")
    print(f"    Cash: {weights.cash_weight:.1%}")
    print(f"    Regime: {weights.regime_state}")
    print(f"    Active Groups: {weights.active_groups}")
    print(f"    Positions: {len(weights.weights)}")

    print(f"\n{'=' * 60}")
    print("[PASS] Engine test complete!")
