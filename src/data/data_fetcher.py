"""
Unified Data Source Module
==========================

Supports multiple financial data sources:
- Financial Modeling Prep (FMP, API required)

Provides unified data format for all sources.
"""

import bisect
import csv
from datetime import date as _date, datetime
import json
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Protocol, Tuple
from abc import ABC
import concurrent.futures

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import requests
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
_src_root = os.path.join(project_root, 'src')
if _src_root not in sys.path:
    sys.path.insert(0, _src_root)

# Configure logging
logger = logging.getLogger(__name__)

_EPOCH_ORDINAL = _date(1970, 1, 1).toordinal()
_REAL_SCALARS = (int, float, np.floating, np.integer)
_QUARTER_END_MAP = {
    'Q1': (3, 31),
    'Q2': (6, 30),
    'Q3': (9, 30),
    'Q4': (12, 31),
    'FY': (12, 31),
}
_RATIO_FIELD_MAP = {
    # Profitability
    'grossProfitMargin': 'gross_margin',
    'operatingProfitMargin': 'operating_margin',
    'ebitdaMargin': 'ebitda_margin',
    'pretaxProfitMargin': 'pretax_margin',
    'effectiveTaxRate': 'effective_tax_rate',
    'ebtPerEbit': 'ebt_per_ebit',
    # Efficiency
    'assetTurnover': 'asset_turnover',
    'fixedAssetTurnover': 'fixed_asset_turnover',
    'inventoryTurnover': 'inventory_turnover',
    'payablesTurnover': 'payables_turnover',
    'workingCapitalTurnoverRatio': 'wc_turnover',
    # Leverage
    'debtToAssetsRatio': 'debt_to_assets',
    'debtToCapitalRatio': 'debt_to_capital',
    'longTermDebtToCapitalRatio': 'lt_debt_to_capital',
    'interestCoverageRatio': 'interest_coverage',
    'debtServiceCoverageRatio': 'debt_service_coverage',
    'debtToMarketCap': 'debt_to_mktcap',
    # Cash Flow
    'freeCashFlowPerShare': 'fcf_per_share',
    'operatingCashFlowPerShare': 'ocf_per_share',
    'cashPerShare': 'cash_per_share',
    'capexPerShare': 'capex_per_share',
    'freeCashFlowOperatingCashFlowRatio': 'fcf_to_ocf',
    'operatingCashFlowRatio': 'ocf_ratio',
    'operatingCashFlowSalesRatio': 'ocf_to_sales',
    'operatingCashFlowCoverageRatio': 'ocf_coverage',
    'shortTermOperatingCashFlowCoverageRatio': 'st_ocf_coverage',
    'capitalExpenditureCoverageRatio': 'capex_coverage',
    # Per-Share
    'revenuePerShare': 'revenue_per_share',
    'tangibleBookValuePerShare': 'tangible_bvps',
    'interestDebtPerShare': 'interest_debt_per_share',
    # Valuation
    'priceToEarningsGrowthRatio': 'peg',
    'priceToFreeCashFlowRatio': 'price_to_fcf',
    'priceToOperatingCashFlowRatio': 'price_to_ocf',
    'enterpriseValueMultiple': 'ev_multiple',
    # Dividend
    'dividendPayoutRatio': 'dividend_payout',
    'dividendYield': 'dividend_yield',
    'dividendPaidAndCapexCoverageRatio': 'div_capex_coverage',
    # Solvency
    'solvencyRatio': 'solvency_ratio',
}


def _coerce_finite_float(val: Any, default: float = math.nan) -> float:
    """Coerce a non-bool scalar (or numeric string) to a finite float, else return ``default``."""
    t = type(val)
    if t is float:
        return val if math.isfinite(val) else default
    if t is int:
        try:
            f = float(val)
        except OverflowError:
            return default
        return f if math.isfinite(f) else default
    if t is str:
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except (ValueError, OverflowError):
            return default
    if val is None or isinstance(val, bool) or not isinstance(val, _REAL_SCALARS):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return f if math.isfinite(f) else default


def _parse_date_to_epoch_day(raw: Any) -> Optional[int]:
    """Fast parser from ISO date/timestamp string or date-like object to Unix epoch day."""
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if len(s) == 10 and s[4] == '-' and s[7] == '-':
            try:
                return _date.fromisoformat(s).toordinal() - _EPOCH_ORDINAL
            except ValueError:
                pass
        elif len(s) >= 10 and s[4] == '-' and s[7] == '-' and s[10] in (' ', 'T') and ('+' not in s[10:] and 'Z' not in s[10:] and '-' not in s[10:]):
            try:
                return _date.fromisoformat(s[:10]).toordinal() - _EPOCH_ORDINAL
            except ValueError:
                pass
    try:
        ts = pd.Timestamp(raw)
    except Exception:
        try:
            ts = pd.to_datetime(raw, errors='coerce', utc=True)
        except Exception:
            return None
    if pd.isna(ts):
        return None
    if getattr(ts, 'tzinfo', None) is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    try:
        return ts.date().toordinal() - _EPOCH_ORDINAL
    except Exception:
        return None


def _first_present(mapping: Dict[str, Any], *keys: str) -> Any:
    """Return the first value in ``mapping`` for ``keys`` that is not ``None``."""
    for k in keys:
        v = mapping.get(k)
        if v is not None:
            return v
    return None


def _quarter_end_day(item: Dict[str, Any]) -> Optional[int]:
    """Extract calendar quarter-end Unix epoch day from an FMP statement/ratio record."""
    year = item.get('calendarYear')
    period_raw = item.get('period')
    if year is not None and period_raw is not None:
        md = _QUARTER_END_MAP.get(str(period_raw).upper())
        if md is not None:
            try:
                return _date(int(year), md[0], md[1]).toordinal() - _EPOCH_ORDINAL
            except (TypeError, ValueError):
                pass
    raw_d = item.get('date')
    if raw_d:
        d = pd.to_datetime(raw_d, errors='coerce')
        if pd.notna(d):
            if getattr(d, 'tzinfo', None) is not None:
                d = d.tz_convert('UTC').tz_localize(None)
            q = ((int(d.month) - 1) // 3) + 1
            end_month = q * 3
            end_day = 31 if end_month in (3, 12) else 30
            return _date(int(d.year), end_month, end_day).toordinal() - _EPOCH_ORDINAL
    return None


def _index_prices_by_ticker(
    prices: pd.DataFrame,
) -> Dict[str, Tuple[List[int], np.ndarray, np.ndarray]]:
    """
    Build a per-ticker sorted epoch-day price index once in O(N log N) so every
    quarter/aligned price lookup runs in O(log D) via ``bisect_left`` with zero
    per-quarter DataFrame allocations.
    """
    if prices is None or prices.empty or 'tic' not in prices.columns or 'datadate' not in prices.columns:
        return {}

    if pd.api.types.is_datetime64_any_dtype(prices['datadate'].dtype):
        dt_col = prices['datadate']
    else:
        try:
            dt_col = pd.to_datetime(prices['datadate'], errors='coerce')
        except ValueError:
            dt_col = pd.to_datetime(prices['datadate'], errors='coerce', utc=True)
        if not pd.api.types.is_datetime64_any_dtype(dt_col.dtype):
            dt_col = pd.to_datetime(prices['datadate'], errors='coerce', utc=True)
    if getattr(dt_col.dt, 'tz', None) is not None:
        dt_col = dt_col.dt.tz_convert('UTC').dt.tz_localize(None)
    dt_d64 = dt_col.to_numpy(dtype='datetime64[D]', copy=False)
    nat_mask = np.isnat(dt_d64)
    tic_na = prices['tic'].isna().to_numpy(copy=False)
    valid_mask = (~nat_mask) & (~tic_na)
    if not valid_mask.any():
        return {}

    if not valid_mask.all():
        tics_arr = prices['tic'].to_numpy(copy=False)[valid_mask]
        dt_days = dt_d64[valid_mask].astype(np.int64, copy=True)
        prccd_all = (
            prices['prccd'].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)[valid_mask]
            if 'prccd' in prices.columns
            else np.full(tics_arr.size, np.nan, dtype=np.float64)
        )
        adj_all = (
            prices['adj_close'].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)[valid_mask]
            if 'adj_close' in prices.columns
            else np.full(tics_arr.size, np.nan, dtype=np.float64)
        )
    else:
        tics_arr = prices['tic'].to_numpy(copy=False)
        dt_days = dt_d64.astype(np.int64, copy=True)
        prccd_all = (
            prices['prccd'].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            if 'prccd' in prices.columns
            else np.full(tics_arr.size, np.nan, dtype=np.float64)
        )
        adj_all = (
            prices['adj_close'].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            if 'adj_close' in prices.columns
            else np.full(tics_arr.size, np.nan, dtype=np.float64)
        )

    codes, uniques = pd.factorize(tics_arr, sort=False)
    if len(uniques) == 0:
        return {}

    if len(uniques) > 1 and not bool(np.all(codes[:-1] <= codes[1:])):
        order = np.argsort(codes, kind='mergesort')
        codes = codes[order]
        dt_days = dt_days[order]
        prccd_all = prccd_all[order]
        adj_all = adj_all[order]

    changes = np.flatnonzero(codes[1:] != codes[:-1]) + 1 if len(uniques) > 1 else np.empty(0, dtype=np.int64)
    starts = np.empty(len(uniques), dtype=np.int64)
    ends = np.empty(len(uniques), dtype=np.int64)
    starts[0] = 0
    starts[1:] = changes
    ends[:-1] = changes
    ends[-1] = codes.size

    price_index: Dict[str, Tuple[List[int], np.ndarray, np.ndarray]] = {}
    for g_idx, tic in enumerate(uniques.tolist()):
        s = int(starts[g_idx])
        e = int(ends[g_idx])
        d_slice = dt_days[s:e]
        if d_slice.size > 1 and not bool(np.all(d_slice[:-1] <= d_slice[1:])):
            ord_d = np.argsort(d_slice, kind='mergesort')
            d_slice = d_slice[ord_d]
            p_slice = prccd_all[s:e][ord_d]
            a_slice = adj_all[s:e][ord_d]
        else:
            p_slice = prccd_all[s:e]
            a_slice = adj_all[s:e]
        price_index[tic] = (d_slice.tolist(), p_slice, a_slice)

    return price_index


class DataSource(Protocol):
    """Protocol for data source implementations."""

    def get_sp500_components(self, date: str = None) -> pd.DataFrame:
        """Get S&P 500 components."""
        ...

    def get_fundamental_data(self, tickers: List[str],
                           start_date: str, end_date: str, align_quarter_dates: bool = False) -> pd.DataFrame:
        """Get fundamental data for tickers."""
        ...

    def get_price_data(self, tickers: pd.DataFrame,
                      start_date: str, end_date: str) -> pd.DataFrame:
        """Get price data for tickers."""
        ...

    def is_available(self) -> bool:
        """Check if data source is available."""
        ...

    def get_news(self, ticker: str, from_date: str, to_date: str,
                 analyze_sentiment: bool = False,
                 sentiment_model: Optional[str] = None,
                 force_refresh: bool = False) -> pd.DataFrame:
        """Get news articles for a ticker."""
        ...


class BaseDataFetcher(ABC):
    """Base class for data fetchers with common functionality."""

    def __init__(self, cache_dir: str = None):
        """
        Initialize base data fetcher.
        
        Args:
            cache_dir: Deprecated, kept for backward compatibility. Uses DATA_BASE_DIR env var instead.
        """
        # Import here to avoid circular dependency
        from src.data.data_store import get_data_store
        self.data_store = get_data_store(base_dir=cache_dir)

    def _standardize_fundamental_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize fundamental data format."""
        required_columns = ['gvkey', 'datadate', 'tic', 'prccd', 'ajexdi']
        df = df.copy()

        # Ensure required columns exist
        for col in required_columns:
            if col not in df.columns:
                if col == 'gvkey':
                    df['gvkey'] = df.get('tic', df.index)  # Use ticker as gvkey if not available
                elif col == 'datadate':
                    df['datadate'] = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.get('date', df.index))
                elif col == 'tic':
                    df['tic'] = df.get('gvkey', df.index)  # Use gvkey as tic if not available
                elif col == 'prccd':
                    df['prccd'] = df.get('close', df.get('adj_close', 100))
                elif col == 'ajexdi':
                    df['ajexdi'] = df.get('adj_factor', 1.0)

        # Add adjusted price safely (guard zero / non-positive adjustment factor)
        if 'adj_close' not in df.columns and 'prccd' in df.columns and 'ajexdi' in df.columns:
            prccd_v = pd.to_numeric(df['prccd'], errors='coerce')
            ajexdi_v = pd.to_numeric(df['ajexdi'], errors='coerce')
            valid_adj = np.isfinite(ajexdi_v) & (ajexdi_v > 0.0) & np.isfinite(prccd_v)
            df['adj_close'] = np.where(valid_adj, prccd_v / np.where(valid_adj, ajexdi_v, 1.0), np.nan)

        return df[required_columns + ['adj_close']]

    def _standardize_price_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize price data format."""
        df = df.copy()

        # Rename columns to match expected format
        column_mapping = {
            'Open': 'prcod',
            'High': 'prchd',
            'Low': 'prcld',
            'Close': 'prccd',
            'Adj Close': 'adj_close',
            'Volume': 'cshtrd'
        }

        df = df.rename(columns=column_mapping)

        # Ensure required columns exist
        required_columns = ['datadate', 'prccd', 'prcod', 'prchd', 'prcld', 'cshtrd', 'adj_close']
        for col in required_columns:
            if col not in df.columns:
                if col == 'datadate':
                    df['datadate'] = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.index)
                elif col == 'prccd':
                    df['prccd'] = df.get('Close', df.get('close', 100))
                elif col == 'prcod':
                    df['prcod'] = df.get('Open', df.get('open', df['prccd']))
                elif col == 'prchd':
                    df['prchd'] = df.get('High', df.get('high', df['prccd']))
                elif col == 'prcld':
                    df['prcld'] = df.get('Low', df.get('low', df['prccd']))
                elif col == 'cshtrd':
                    df['cshtrd'] = df.get('Volume', df.get('volume', 1000000))
                elif col == 'adj_close':
                    df['adj_close'] = df.get('Adj Close', df.get('adj_close', df['prccd']))

        if not pd.api.types.is_datetime64_any_dtype(df['datadate'].dtype):
            try:
                dt_col = pd.to_datetime(df['datadate'], errors='coerce')
            except ValueError:
                dt_col = pd.to_datetime(df['datadate'], errors='coerce', utc=True)
            if not pd.api.types.is_datetime64_any_dtype(dt_col.dtype):
                dt_col = pd.to_datetime(df['datadate'], errors='coerce', utc=True)
            df['datadate'] = dt_col

        # Add gvkey column if missing
        if 'gvkey' not in df.columns:
            if 'tic' in df.columns:
                df['gvkey'] = df['tic']
            else:
                df['gvkey'] = 'UNKNOWN'

        # Add tic column if missing
        if 'tic' not in df.columns:
            if 'gvkey' in df.columns:
                df['tic'] = df['gvkey']
            else:
                df['tic'] = 'UNKNOWN'

        return df[['gvkey', 'datadate', 'tic', 'prccd', 'prcod', 'prchd', 'prcld', 'cshtrd', 'adj_close']]


class FMPFetcher(BaseDataFetcher, DataSource):
    """Financial Modeling Prep data fetcher."""

    def __init__(self, cache_dir: str = "./data/cache"):
        super().__init__(cache_dir)
        # self.base_url = "https://financialmodelingprep.com/api/v3"
        self.base_url = "https://financialmodelingprep.com/stable/"
        # Offline mode when API key is not provided; computed lazily but default here
        self.api_key = self._get_api_key()
        self.offline_mode = not bool(self.api_key)
        self._openai_client = None
        self._openai_api_key: Optional[str] = None
        self._sentiment_model: Optional[str] = None
        self._sentiment_request_timeout: int = 30
        self._init_sentiment_settings()

    def is_available(self) -> bool:
        """Check if data source is usable (online or offline)."""
        # FMPFetcher supports offline mode using local database even without API key
        return True

    def _get_api_key(self) -> Optional[str]:
        """Get FMP API key from config."""
        try:
            from src.config.settings import get_config
            config = get_config()
            if config.fmp.api_key:
                return config.fmp.api_key.get_secret_value()
            return None
        except Exception as e:
            logger.error(f"Failed to get FMP API key: {e}")
            return None

    def _init_sentiment_settings(self) -> None:
        """Load GPT sentiment analysis configuration."""
        try:
            from src.config.settings import get_config
            config = get_config()
            openai_cfg = getattr(config, 'openai', None)
            if openai_cfg and openai_cfg.api_key:
                self._openai_api_key = openai_cfg.api_key.get_secret_value()
                self._sentiment_model = openai_cfg.model
                self._sentiment_request_timeout = getattr(openai_cfg, 'request_timeout', 30) or 30
            else:
                self._openai_api_key = None
                self._sentiment_model = None
        except Exception as exc:
            logger.debug(f"Failed to initialize OpenAI settings: {exc}")
            self._openai_api_key = None
            self._sentiment_model = None

    def _get_openai_client(self):
        """Lazily initialize OpenAI client."""
        if not self._openai_api_key:
            return None
        if self._openai_client is not None:
            return self._openai_client
        try:
            from openai import OpenAI
        except ImportError:
            logger.warning("openai package not installed; sentiment analysis unavailable")
            return None
        try:
            self._openai_client = OpenAI(api_key=self._openai_api_key)
        except Exception as exc:
            logger.warning(f"Failed to initialize OpenAI client: {exc}")
            self._openai_client = None
        return self._openai_client

    def _fetch_fmp_data(self, ticker: str, endpoint: str, period: str,
                        start_date: Optional[str] = None, end_date: Optional[str] = None) -> List[Dict[str, Any]]:
        """Helper to fetch data from FMP API with local-first strategy.

        - If start/end provided and raw payload in DB is sufficiently fresh, return it.
        - Else call API, then save raw payload and cache.
        """

        # Map endpoint -> payload key for raw save/load
        payload_key = None
        if endpoint in ('income-statement', 'balance-sheet-statement', 'cash-flow-statement', 'ratios', 'profile'):
            payload_key = {
                'income-statement': 'income',
                'balance-sheet-statement': 'balance',
                'cash-flow-statement': 'cashflow',
                'ratios': 'ratios',
                'profile': 'profile'
            }[endpoint]

            # 1) Local-first: return cached payload directly when present or fresh negative cache
            if start_date and end_date:
                try:
                    stored = self.data_store.get_raw_payload(ticker, payload_key, start_date, end_date, source='FMP')
                    if stored:
                        return stored
                    if not self.offline_mode and stored is not None:
                        latest_str = self.data_store.get_raw_payload_latest_date(ticker, payload_key, source='FMP')
                        if latest_str:
                            latest_dt = pd.to_datetime(latest_str)
                            today = pd.Timestamp.today().normalize()
                            req_end_dt = pd.to_datetime(end_date)
                            threshold_dt = min(today - pd.DateOffset(months=3), req_end_dt - pd.DateOffset(months=3))
                            if latest_dt >= threshold_dt:
                                return stored
                except Exception:
                    pass

        # Offline mode: skip any network requests
        if self.offline_mode:
            logger.info(f"Offline mode: skip remote fetch for {endpoint} {ticker}; using local DB if available")
            return []

        # Build URL (profile endpoint doesn't use period).
        if endpoint == 'profile':
            url = f"{self.base_url}/{endpoint}?symbol={ticker}&apikey={self.api_key}"
        else:
            url = f"{self.base_url}/{endpoint}?symbol={ticker}&period={period}&limit=40&apikey={self.api_key}"
            # Append date range so FMP returns full history instead of recent quarters only
            if start_date:
                url += f"&from={start_date}"
            if end_date:
                url += f"&to={end_date}"

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()
            # Save raw payload for fundamentals endpoints
            if payload_key and start_date and end_date:
                try:
                    self.data_store._save_raw_payload('FMP', ticker, payload_key, start_date, end_date, data)
                except Exception as se:
                    logger.debug(f"Failed to save raw FMP payload {payload_key} for {ticker}: {se}")
            return data
        except requests.exceptions.RequestException as e:
            logger.warning(f"Failed to fetch {endpoint} data for {ticker}: {e}")
            return []

    def get_sp500_components(self, date: str = None) -> pd.DataFrame:
        """Get S&P 500 components from FMP."""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        
        # Check database first
        cached_tickers, cached_sectors, cached_dateFirstAdded = self.data_store.get_sp500_components(date)
        if cached_tickers:
            logger.info(f"Loading S&P 500 components from database for {date}")
            return pd.DataFrame({'tickers': cached_tickers.split(","), 'sectors': cached_sectors.split(","), 'dateFirstAdded': cached_dateFirstAdded.split(",")})

        # If offline, return latest available from DB and skip network
        if self.offline_mode:
            latest, latest_sectors, latest_dateFirstAdded = self.data_store.get_sp500_components()
            if latest:
                logger.info("Offline mode: returning latest S&P 500 components from database")
                return pd.DataFrame({'tickers': latest.split(","), 'sectors': latest_sectors.split(","), 'dateFirstAdded': latest_dateFirstAdded.split(",")})
            logger.warning("Offline mode: no S&P 500 components available in database")
            return pd.DataFrame({'tickers': [], 'sectors': [], 'dateFirstAdded': []}).set_index(pd.Index([], name='date'))

        try:
            if not self.api_key:
                raise ValueError("FMP API key not found")

            url = f"{self.base_url}/sp500-constituent?apikey={self.api_key}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            data = response.json()

            # Extract tickers
            tickers = [item['symbol'] for item in data]
            tickers_str = ','.join(tickers)
            sectors = [item['sector'] for item in data]
            sectors_str = ','.join(sectors)
            dateFirstAdded = [item['dateFirstAdded'] for item in data]
            dateFirstAdded_str = ','.join(dateFirstAdded)

            # Create DataFrame
            df = pd.DataFrame({
                'tickers': tickers,
                'sectors': sectors,
                'dateFirstAdded': dateFirstAdded
            })

            # Save to database
            self.data_store.save_sp500_components(date, tickers_str, sectors_str, dateFirstAdded_str)
            logger.info(f"Saved S&P 500 components to database for {date}")

            return df

        except Exception as e:
            logger.error(f"Failed to fetch S&P 500 components from FMP: {e}")
            # Fallback to whatever in DB
            latest, latest_sectors, latest_dateFirstAdded = self.data_store.get_sp500_components()
            if latest:
                return pd.DataFrame({'tickers': latest.split(","), 'sectors': latest_sectors.split(","), 'dateFirstAdded': latest_dateFirstAdded.split(",")})
            return pd.DataFrame({'tickers': [], 'sectors': [], 'dateFirstAdded': []})

    def _parse_sentiment_response(self, content: str) -> Dict[str, Any]:
        """Parse GPT response into sentiment payload."""
        if not content:
            return {}
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                sentiment = str(parsed.get('sentiment') or parsed.get('label') or '').lower()
                if sentiment in {'positive', 'neutral', 'negative'}:
                    confidence = parsed.get('confidence')
                    if confidence is None:
                        confidence = parsed.get('score')
                    try:
                        confidence_val = float(confidence) if confidence is not None and not isinstance(confidence, bool) else None
                        if confidence_val is not None and not math.isfinite(confidence_val):
                            confidence_val = None
                    except (TypeError, ValueError):
                        confidence_val = None
                    return {'sentiment': sentiment, 'confidence': confidence_val}
        except json.JSONDecodeError:
            pass

        lowered = content.strip().lower()
        for sentiment in ('positive', 'neutral', 'negative'):
            if sentiment in lowered:
                return {'sentiment': sentiment, 'confidence': None}
        return {}

    def _annotate_sentiment(self, articles: List[Dict[str, Any]], sentiment_model: Optional[str] = None) -> None:
        """Call GPT API to annotate sentiment for a batch of news articles."""
        if not articles:
            return

        client = self._get_openai_client()
        if not client:
            logger.info("OpenAI client unavailable, skip sentiment analysis")
            return

        model = sentiment_model or self._sentiment_model
        if not model:
            logger.info("Sentiment model not configured, skip sentiment analysis")
            return

        for article in articles:
            title = (article.get('title') or '').strip()
            body = (article.get('text') or article.get('body') or '').strip()
            if not title and not body:
                continue
            if len(body) > 1500:
                body = body[:1500]

            prompt = (
                "请阅读以下新闻并判断整体情绪是 positive、neutral 还是 negative。"
                " 仅返回 JSON，如 {\"sentiment\": \"neutral\", \"confidence\": 0.65}。"
                f"\n标题: {title}\n内容: {body}"
            )

            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "你是一名金融新闻情绪分析助手，只输出JSON。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=60
                )
                message = response.choices[0].message.content.strip()
                parsed = self._parse_sentiment_response(message)
                if parsed.get('sentiment'):
                    article['sentiment'] = parsed['sentiment']
                    article['sentiment_confidence'] = parsed.get('confidence')
                    article['sentiment_model'] = model
            except Exception as exc:
                logger.debug(f"Sentiment analysis failed for news '{title}': {exc}")

    def _ensure_news_sentiment(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        df: pd.DataFrame,
        sentiment_model: Optional[str] = None
    ) -> pd.DataFrame:
        """Ensure cached rows also have sentiment when requested."""
        if df.empty or 'sentiment' not in df.columns:
            return df

        mask_missing = df['sentiment'].isna() | (df['sentiment'].astype(str).str.strip() == '')
        if not mask_missing.any():
            return df

        articles = df[mask_missing].to_dict('records')
        self._annotate_sentiment(articles, sentiment_model)

        updated = False
        for article in articles:
            sentiment = article.get('sentiment')
            if sentiment:
                self.data_store.update_news_sentiment(
                    ticker,
                    article.get('published_datetime'),
                    sentiment,
                    article.get('sentiment_confidence'),
                    article.get('sentiment_model') or sentiment_model or self._sentiment_model
                )
                updated = True

        if updated:
            return self.data_store.get_news_articles(ticker, start_date, end_date)
        return df

    def get_news(
        self,
        ticker: str,
        from_date: str,
        to_date: str,
        analyze_sentiment: bool = False,
        sentiment_model: Optional[str] = None,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """Get news from FMP with local caching and optional GPT sentiment analysis."""
        if not ticker:
            raise ValueError("ticker is required for get_news")

        try:
            start_date = pd.to_datetime(from_date).strftime('%Y-%m-%d')
            end_date = pd.to_datetime(to_date).strftime('%Y-%m-%d')
        except Exception as exc:
            raise ValueError(f"Invalid from/to date: {exc}") from exc

        if pd.to_datetime(start_date) > pd.to_datetime(end_date):
            raise ValueError("from_date must be earlier than to_date")

        cached = self.data_store.get_news_articles(ticker, start_date, end_date)
        logger.info(f"Loaded {len(cached)} cached news rows for {ticker} ({start_date} -> {end_date})")

        if self.offline_mode or not self.api_key:
            logger.info("Offline or missing API key: returning cached news only")
            if analyze_sentiment:
                cached = self._ensure_news_sentiment(ticker, start_date, end_date, cached, sentiment_model)
            return cached

        missing_ranges = (
            [(start_date, end_date)]
            if force_refresh
            else self.data_store.get_missing_news_ranges(ticker, start_date, end_date)
        )

        new_articles: List[Dict[str, Any]] = []
        completed_ranges: List[Tuple[str, str, int]] = []
        if missing_ranges:
            for range_start, range_end in missing_ranges:
                url = (
                    f"{self.base_url}/news/stock?"
                    f"symbols={ticker}&from={range_start}&to={range_end}&apikey={self.api_key}"
                )
                try:
                    response = requests.get(url, timeout=30)
                    response.raise_for_status()
                    payload = response.json()
                    if isinstance(payload, dict) and 'news' in payload:
                        news_items = payload['news']
                    elif isinstance(payload, list):
                        news_items = payload
                    else:
                        news_items = []

                    logger.info(f"Fetched {len(news_items)} news entries for {ticker} ({range_start}->{range_end})")

                    dated_items = [
                        item for item in news_items
                        if isinstance(item, dict) and self.data_store.news_publication_time(item) is not None
                    ]
                    if len(dated_items) < len(news_items):
                        logger.warning(
                            "Skipping %d news entries without a publication date for %s",
                            len(news_items) - len(dated_items), ticker
                        )
                        if not dated_items:
                            # A malformed response is not evidence that this range had no news.
                            continue

                    for item in dated_items:
                        item.setdefault('symbol', ticker)

                    new_articles.extend(dated_items)
                    completed_ranges.append((range_start, range_end, len(dated_items)))
                except requests.RequestException as exc:
                    logger.warning(f"Failed to fetch news for {ticker} ({range_start}->{range_end}): {exc}")
        else:
            logger.info(f"News cache already covers requested range for {ticker}")

        if new_articles:
            if analyze_sentiment:
                self._annotate_sentiment(new_articles, sentiment_model)
            self.data_store.save_news_articles(ticker, new_articles)

        if completed_ranges:
            for range_start, range_end, count in completed_ranges:
                self.data_store.save_news_fetch_range(ticker, range_start, range_end, count)

        result = self.data_store.get_news_articles(ticker, start_date, end_date)
        if analyze_sentiment:
            result = self._ensure_news_sentiment(ticker, start_date, end_date, result, sentiment_model)

        return result

    def get_fundamental_data(self, tickers: pd.DataFrame, start_date: str, end_date: str, align_quarter_dates: bool = False) -> pd.DataFrame:
        """Get fundamental data from FMP with extended fields and forward y_return and incremental updates.
        If align_quarter_dates is True, align each quarter to Mar/Jun/Sep/Dec 1st and compute prices and y_return based on these aligned dates."""
        if tickers is None or len(tickers) == 0:
            return pd.DataFrame()

        if isinstance(tickers, pd.DataFrame):
            if 'tickers' not in tickers.columns:
                return pd.DataFrame()
            tickers_to_fetch = tickers['tickers'].astype(str).tolist()
        else:
            tickers_to_fetch = [str(t) for t in tickers]
        if not tickers_to_fetch:
            return pd.DataFrame()

        if isinstance(tickers, pd.DataFrame) and 'sectors' in tickers.columns:
            sector_map = dict(zip(tickers['tickers'].astype(str), tickers['sectors']))
        else:
            sector_map = {}

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        if pd.isna(start_dt) or pd.isna(end_dt):
            return pd.DataFrame()
        start_day = start_dt.toordinal() - _EPOCH_ORDINAL
        end_day = end_dt.toordinal() - _EPOCH_ORDINAL

        # Extend both ends to ensure previous/next quarter prices are available
        extended_start_dt = start_dt - pd.DateOffset(months=4)
        today = pd.Timestamp.today().normalize()
        extended_end_dt = min(end_dt + pd.DateOffset(months=3), today)
        extended_start_date = extended_start_dt.strftime('%Y-%m-%d')
        extended_end_date = extended_end_dt.strftime('%Y-%m-%d')

        prices = self.get_price_data(tickers, extended_start_date, extended_end_date)
        price_index = _index_prices_by_ticker(prices)

        bisect_left = bisect.bisect_left
        bisect_right = bisect.bisect_right
        epoch_ord = _EPOCH_ORDINAL
        fromordinal = _date.fromordinal
        q_end_day = _quarter_end_day
        ratio_field_items = tuple(_RATIO_FIELD_MAP.items())
        first_present = _first_present
        to_float = _coerce_finite_float
        isfinite = math.isfinite
        nan = math.nan

        all_records: List[Dict[str, Any]] = []
        for ticker in tickers_to_fetch:
            try:
                income_data = self._fetch_fmp_data(ticker, 'income-statement', 'quarter', start_date, end_date)
                balance_data = self._fetch_fmp_data(ticker, 'balance-sheet-statement', 'quarter', start_date, end_date)
                cashflow_data = self._fetch_fmp_data(ticker, 'cash-flow-statement', 'quarter', start_date, end_date)
                ratios_data = self._fetch_fmp_data(ticker, 'ratios', 'quarter', start_date, end_date) or []

                gsector = sector_map.get(ticker)
                ticker_px = price_index.get(ticker)
                if ticker_px is not None:
                    px_days, px_prccd, px_adj = ticker_px
                    n_px = len(px_days)
                else:
                    px_days = None
                    n_px = 0

                def _index_by_day(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
                    out: Dict[int, Dict[str, Any]] = {}
                    for it in items or ():
                        day_i = q_end_day(it)
                        if day_i is not None:
                            out[day_i] = it
                    return out

                income_by_day = _index_by_day(income_data)
                balance_by_day = _index_by_day(balance_data)
                cashflow_by_day = _index_by_day(cashflow_data)
                ratios_by_day = _index_by_day(ratios_data)

                all_q_days = sorted(
                    set(income_by_day.keys()) | set(balance_by_day.keys()) | set(cashflow_by_day.keys())
                )
                inrange_days = [d for d in all_q_days if start_day <= d <= end_day]
                if not inrange_days:
                    continue

                for q_day in inrange_days:
                    qd_d = fromordinal(epoch_ord + q_day)
                    if align_quarter_dates:
                        m = qd_d.month
                        y = qd_d.year
                        if m <= 2:
                            aln_d = _date(y, 3, 1)
                        elif m <= 5:
                            aln_d = _date(y, 6, 1)
                        elif m <= 8:
                            aln_d = _date(y, 9, 1)
                        elif m <= 11:
                            aln_d = _date(y, 12, 1)
                        else:
                            aln_d = _date(y + 1, 3, 1)
                        aln_day = aln_d.toordinal() - epoch_ord
                        date_str = f"{aln_d.year:04d}-{aln_d.month:02d}-{aln_d.day:02d}"
                    else:
                        aln_day = q_day
                        date_str = f"{qd_d.year:04d}-{qd_d.month:02d}-{qd_d.day:02d}"

                    income_q = income_by_day.get(q_day, {})
                    balance_q = balance_by_day.get(q_day, {})
                    cash_q = cashflow_by_day.get(q_day, {})
                    ratio_q = ratios_by_day.get(q_day, {})

                    shares_out = nan
                    for shares_cand in (
                        balance_q.get('commonStockSharesOutstanding'),
                        income_q.get('weightedAverageShsOutDil'),
                        income_q.get('weightedAverageShsOut'),
                    ):
                        shares_f = to_float(shares_cand, nan)
                        if math.isfinite(shares_f) and shares_f > 0.0:
                            shares_out = shares_f
                            break

                    equity = to_float(first_present(balance_q, 'totalStockholdersEquity'), 0.0)

                    net_income_ratio_raw = first_present(ratio_q, 'netProfitMargin')
                    if net_income_ratio_raw is None:
                        net_income_ratio_raw = first_present(income_q, 'netIncomeRatio')
                    net_income_ratio = to_float(net_income_ratio_raw, nan)

                    net_income = to_float(first_present(income_q, 'netIncome'), nan)

                    # O(log D) price lookups (original quarter date & aligned date)
                    prccd_orig = nan
                    adj_close_orig = nan
                    adj_close_aligned = nan
                    if n_px > 0:
                        pos_o = bisect_left(px_days, q_day)
                        idx_o = pos_o if pos_o < n_px else (n_px - 1)
                        prccd_orig = float(px_prccd[idx_o])
                        adj_close_orig = float(px_adj[idx_o])

                        if align_quarter_dates:
                            pos_a = bisect_left(px_days, aln_day)
                            if pos_a < n_px and px_days[pos_a] <= aln_day + 10:
                                adj_close_aligned = float(px_adj[pos_a])
                            elif pos_a > 0:
                                adj_close_aligned = float(px_adj[pos_a - 1])

                    eps_raw = income_q.get('eps')
                    eps = to_float(eps_raw, nan)
                    if eps_raw is None and not math.isnan(shares_out) and not math.isnan(net_income):
                        eps = net_income / shares_out

                    bps = (equity / shares_out) if (not math.isnan(shares_out) and shares_out != 0.0) else nan

                    dps = to_float(ratio_q.get('dividendPerShare'), nan)
                    if math.isnan(dps):
                        div_f = to_float(first_present(cash_q, 'commonDividendsPaid', 'dividendsPaid'), nan)
                        if not math.isnan(div_f) and not math.isnan(shares_out) and shares_out != 0.0:
                            dps = abs(div_f) / shares_out

                    cur_ratio = to_float(ratio_q.get('currentRatio'), nan)
                    if math.isnan(cur_ratio):
                        ca = to_float(balance_q.get('totalCurrentAssets'), nan)
                        cl = to_float(balance_q.get('totalCurrentLiabilities'), nan)
                        if not math.isnan(ca) and not math.isnan(cl) and cl != 0.0:
                            cur_ratio = ca / cl

                    quick_ratio = to_float(ratio_q.get('quickRatio'), nan)
                    if math.isnan(quick_ratio):
                        ca = to_float(balance_q.get('totalCurrentAssets'), nan)
                        inv = to_float(first_present(balance_q, 'inventory', 'inventoryAndOtherCurrentAssets'), nan)
                        cl = to_float(balance_q.get('totalCurrentLiabilities'), nan)
                        if not math.isnan(ca) and not math.isnan(cl) and cl != 0.0 and not math.isnan(inv):
                            quick_ratio = (ca - inv) / cl

                    cash_ratio = to_float(ratio_q.get('cashRatio'), nan)
                    if math.isnan(cash_ratio):
                        cash_st = to_float(first_present(balance_q, 'cashAndShortTermInvestments'), nan)
                        cl = to_float(balance_q.get('totalCurrentLiabilities'), nan)
                        if not math.isnan(cash_st) and not math.isnan(cl) and cl != 0.0:
                            cash_ratio = cash_st / cl

                    acc_rec_turnover = to_float(
                        first_present(ratio_q, 'receivablesTurnover', 'accountsReceivableTurnover'), nan
                    )

                    debt_ratio = to_float(ratio_q.get('debtRatio'), nan)
                    if math.isnan(debt_ratio):
                        liabilities = to_float(balance_q.get('totalLiabilities'), nan)
                        assets = to_float(balance_q.get('totalAssets'), nan)
                        if not math.isnan(liabilities) and not math.isnan(assets) and assets != 0.0:
                            debt_ratio = liabilities / assets

                    debt_to_equity = to_float(first_present(ratio_q, 'debtEquityRatio', 'debtToEquity'), nan)
                    if math.isnan(debt_to_equity):
                        liabilities = to_float(balance_q.get('totalLiabilities'), nan)
                        if not math.isnan(liabilities) and equity != 0.0:
                            debt_to_equity = liabilities / equity

                    pe = to_float(ratio_q.get('priceEarningsRatio'), nan)
                    if math.isnan(pe) and not math.isnan(prccd_orig) and not math.isnan(eps) and eps != 0.0:
                        pe = prccd_orig / eps

                    ps = to_float(ratio_q.get('priceToSalesRatio'), nan)
                    pb = to_float(ratio_q.get('priceToBookRatio'), nan)
                    if math.isnan(pb) and not math.isnan(prccd_orig) and not math.isnan(bps) and bps != 0.0:
                        pb = prccd_orig / bps

                    roe = (net_income / equity) if (not math.isnan(net_income) and equity != 0.0) else nan

                    filing_date = income_q.get('filingDate') or ''
                    accepted_date = (income_q.get('acceptedDate') or '')[:10]

                    record: Dict[str, Any] = {
                        'gvkey': ticker,
                        'datadate': date_str,
                        'tic': ticker,
                        'gsector': gsector,
                        'filing_date': filing_date,
                        'accepted_date': accepted_date,
                        'adj_close_q': (
                            adj_close_aligned
                            if (align_quarter_dates and not math.isnan(adj_close_aligned))
                            else adj_close_orig
                        ),
                        'EPS': eps,
                        'BPS': bps,
                        'DPS': dps,
                        'cur_ratio': cur_ratio,
                        'quick_ratio': quick_ratio,
                        'cash_ratio': cash_ratio,
                        'acc_rec_turnover': acc_rec_turnover,
                        'debt_ratio': debt_ratio,
                        'debt_to_equity': debt_to_equity,
                        'pe': pe,
                        'ps': ps,
                        'pb': pb,
                        'roe': roe,
                        'net_income_ratio': net_income_ratio,
                    }
                    if ratio_q:
                        for fmp_key, db_col in ratio_field_items:
                            v = ratio_q.get(fmp_key)
                            tv = type(v)
                            if tv is float:
                                record[db_col] = v if isfinite(v) else nan
                            elif v is None:
                                record[db_col] = nan
                            else:
                                record[db_col] = to_float(v, nan)
                    else:
                        for _, db_col in ratio_field_items:
                            record[db_col] = nan
                    all_records.append(record)

            except Exception as e:
                logger.error(f"Error fetching fundamentals for {ticker}: {e}")
                continue

        # Step 4: Process and combine data
        df = pd.DataFrame()
        if all_records:
            df = pd.DataFrame(all_records)
            try:
                df = df.sort_values(['tic', 'datadate'], kind='mergesort').reset_index(drop=True)
                adj_q = df['adj_close_q'].to_numpy(dtype=np.float64, copy=False)
                n_rec = adj_q.size
                y_ret = np.full(n_rec, math.nan, dtype=np.float64)

                tic_codes, _ = pd.factorize(df['tic'], sort=False)
                if n_rec > 1:
                    same_tic = tic_codes[1:] == tic_codes[:-1]
                    cur_p = adj_q[:-1]
                    nxt_p = adj_q[1:]
                    valid_log = same_tic & np.isfinite(cur_p) & (cur_p > 0.0) & np.isfinite(nxt_p) & (nxt_p > 0.0)
                    safe_cur = np.where(valid_log, cur_p, 1.0)
                    safe_nxt = np.where(valid_log, nxt_p, 1.0)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        log_r = np.where(valid_log, np.log(safe_nxt / safe_cur), math.nan)
                    y_ret[:-1] = np.where(np.isfinite(log_r), log_r, math.nan)

                # Fill missing y_return for the last quarter of each ticker in O(log D) via price_index
                if price_index:
                    changes = np.flatnonzero(tic_codes[1:] != tic_codes[:-1]) if n_rec > 1 else np.empty(0, dtype=np.int64)
                    last_indices = changes.tolist() + ([n_rec - 1] if n_rec > 0 else [])
                    for last_idx in last_indices:
                        if not math.isnan(y_ret[last_idx]):
                            continue
                        tic_name = df['tic'].iat[last_idx]
                        ticker_px = price_index.get(tic_name)
                        if ticker_px is None:
                            continue
                        cur_price = float(adj_q[last_idx])
                        if not math.isfinite(cur_price) or cur_price <= 0.0:
                            continue
                        px_days, _, px_adj = ticker_px
                        n_px = len(px_days)
                        if n_px == 0:
                            continue
                        last_qd = pd.Timestamp(df['datadate'].iat[last_idx])
                        next_q_end = last_qd + pd.offsets.QuarterEnd(1)
                        nqe_day = next_q_end.toordinal() - epoch_ord

                        lo = bisect_left(px_days, nqe_day - 7)
                        hi = bisect_right(px_days, nqe_day + 3)
                        chosen_idx = -1
                        if lo < hi:
                            best_diff = 10**9
                            for k in range(lo, hi):
                                diff = abs(px_days[k] - nqe_day)
                                if diff < best_diff:
                                    best_diff = diff
                                    chosen_idx = k
                        elif lo > 0:
                            chosen_idx = lo - 1

                        if chosen_idx >= 0:
                            next_price = float(px_adj[chosen_idx])
                            if math.isfinite(next_price) and next_price > 0.0:
                                y_ret[last_idx] = math.log(next_price / cur_price)

                df['y_return'] = y_ret

                # Keep only original in-range quarters
                datadate_dt = pd.to_datetime(df['datadate'])
                mask_in_range = datadate_dt.between(start_dt, end_dt, inclusive='both')
                df = df.loc[mask_in_range].reset_index(drop=True)
            except Exception as e:
                logger.warning(f"Failed to compute forward y_return: {e}")

        mode = 'offline' if self.offline_mode else 'online'
        logger.info(f"Returning {len(df)} total fundamental records ({mode} mode)")
        return df

    def get_active_trading_list(self) -> pd.DataFrame:
        """Get active trading list from FMP."""
        if not self.api_key:
            raise ValueError("FMP API key not found")
        url = f"{self.base_url}/actively-trading-list?apikey={self.api_key}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data

    def get_realtime_single_price_data(self, ticker: str) -> pd.DataFrame:
        """Get realtime price data from FMP."""
        if not self.api_key:
            raise ValueError("FMP API key not found")
        url = f"{self.base_url}/quote?symbol={ticker}&apikey={self.api_key}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data

    def get_realtime_batch_price_data(self, tickers: List[str]) -> pd.DataFrame:
        """Get realtime price data from FMP."""
        if not self.api_key:
            raise ValueError("FMP API key not found")
        url = f"{self.base_url}/batch-quote?symbols={','.join(tickers)}&apikey={self.api_key}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data

    def get_price_data(self, tickers: pd.DataFrame,
                      start_date: str, end_date: str) -> pd.DataFrame:
        """Get price data from FMP with incremental updates."""
        if isinstance(tickers, pd.DataFrame):
            tickers_list = tickers['tickers'].astype(str).tolist() if 'tickers' in tickers.columns else []
        elif tickers is not None:
            tickers_list = [str(t) for t in tickers]
        else:
            tickers_list = []

        if not tickers_list:
            return pd.DataFrame()

        # If end_date is today in exchange timezone and current time is before market close,
        # move end_date back by one day to avoid fetching incomplete day
        now_local = pd.Timestamp.now(tz='America/New_York')
        if now_local.date() == pd.to_datetime(end_date).date():
            schedule = mcal.get_calendar(name='NYSE').schedule(start_date=end_date, end_date=end_date, tz='America/New_York')

            if not schedule.empty:
                try:
                    close_time = schedule['market_close'].iloc[-1]
                    if now_local.time() < close_time.time():
                        end_date = (now_local - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                except Exception:
                    pass

        # Step 1: Check database for existing data
        existing_data = self.data_store.get_price_data(tickers_list, start_date, end_date)
        logger.info(f"Found {len(existing_data)} existing price records in database")

        # Offline: return existing data only
        if self.offline_mode:
            logger.info("Offline mode: returning existing price data from database and skipping remote fetch")
            return existing_data

        # Step 2: Identify tickers that need to be fetched
        tickers_to_fetch = {}

        # Bulk query for missing ranges to reduce overhead
        try:
            bulk_missing = self.data_store.get_missing_price_dates_bulk(tickers, start_date, end_date, exchange='NYSE')
        except Exception as e:
            logger.debug(f"bulk missing ranges failed, fallback to per-ticker: {e}")
            bulk_missing = None

        if bulk_missing is not None:
            for t, ranges in (bulk_missing or {}).items():
                if ranges:
                    tickers_to_fetch[t] = ranges
        else:
            # Prepare per-ticker dateFirstAdded lookup without iterrows()
            if isinstance(tickers, pd.DataFrame) and 'dateFirstAdded' in tickers.columns:
                dfa_map = dict(zip(tickers_list, tickers['dateFirstAdded']))
            else:
                dfa_map = {t: None for t in tickers_list}

            def check_missing_ranges(ticker: str):
                dfa_raw = dfa_map.get(ticker)
                try:
                    dfa = pd.to_datetime(dfa_raw, errors='coerce') if dfa_raw is not None else None
                except Exception:
                    dfa = None
                eff_start_dt = max(pd.to_datetime(start_date), dfa) if dfa is not None else pd.to_datetime(start_date)
                eff_start_str = eff_start_dt.strftime('%Y-%m-%d')

                missing_ranges = self.data_store.get_missing_price_dates(ticker, eff_start_str, end_date, exchange='NYSE')
                if missing_ranges:
                    logger.info(f"Ticker {ticker}: Need to fetch price data")
                    return (ticker, missing_ranges)
                return None

            with concurrent.futures.ThreadPoolExecutor() as executor:
                results = list(executor.map(check_missing_ranges, tickers_list))

            for res in results:
                if res:
                    ticker, missing_ranges = res
                    tickers_to_fetch[ticker] = missing_ranges

        # Step 3: Fetch missing data from API
        all_data = []
        if tickers_to_fetch:
            logger.info(f"Fetching price data for {len(tickers_to_fetch)} tickers from FMP")

            for ticker, date_ranges in tqdm(tickers_to_fetch.items()):
                min_date = min(start for start, _ in date_ranges)
                max_date = max(end for _, end in date_ranges)
                try:
                    url = f"{self.base_url}/historical-price-eod/full?symbol={ticker}&from={min_date}&to={max_date}&apikey={self.api_key}"
                    response = requests.get(url, timeout=30)
                    response.raise_for_status()

                    data = response.json()

                    if isinstance(data, dict) and 'historical' in data:
                        historical_rows = data.get('historical') or []
                    elif isinstance(data, list):
                        historical_rows = data
                    else:
                        logger.warning(f"No historical data key in response for {ticker} ({min_date} to {max_date})")
                        historical_rows = []

                    if historical_rows:
                        ticker_data = []
                        for item in historical_rows:
                            close_val = item.get('close')
                            record = {
                                'gvkey': ticker,
                                'datadate': item['date'],
                                'tic': ticker,
                                'prccd': close_val,
                                'prcod': item.get('open'),
                                'prchd': item.get('high'),
                                'prcld': item.get('low'),
                                'cshtrd': item.get('volume'),
                                'adj_close': item.get('adjClose', close_val)
                            }
                            ticker_data.append(record)

                        if ticker_data:
                            all_data.extend(ticker_data)
                            logger.debug(f"Fetched {len(ticker_data)} records for {ticker} ({min_date} to {max_date})")
                        else:
                            logger.warning(f"No historical data for {ticker} ({min_date} to {max_date})")

                except Exception as e:
                    logger.warning(f"Failed to fetch price data for {ticker} ({min_date} to {max_date}): {e}")
        else:
            logger.warning("No price data to fetch")
            return existing_data

        # Step 4: Save new data to database
        if all_data:
            df = pd.DataFrame(all_data)
            df = self._standardize_price_data(df)
            rows_saved = self.data_store.save_price_data(df)
            logger.info(f"Saved {rows_saved} new price records to database")

        # Step 5: Return combined data from database
        final_data = self.data_store.get_price_data(tickers_list, start_date, end_date)
        logger.info(f"Returning {len(final_data)} total price records")

        return final_data


class DataSourceManager:
    """Manager for multiple data sources with automatic fallback."""

    def __init__(self, cache_dir: str = "./data/cache", preferred_source: Optional[str] = None):
        """
        Initialize DataSourceManager.
        
        Args:
            cache_dir: Directory for caching data
            preferred_source: Preferred data source name ('FMP'), 
                            None for automatic selection
        """
        self.cache_dir = cache_dir
        self.preferred_source = preferred_source

        # Initialize data sources in priority order
        self.data_sources = [
            ('FMP', FMPFetcher(cache_dir))
        ]

        # Determine best available source
        self._select_best_source()

    def _select_best_source(self):
        """Select the best available data source."""
        self.current_source = None
        self.current_source_name = None

        # If a preferred source is specified, try to use it first
        if self.preferred_source:
            preferred_source_upper = self.preferred_source.upper()
            for name, source in self.data_sources:
                if name.upper() == preferred_source_upper:
                    if source.is_available():
                        self.current_source = source
                        self.current_source_name = name
                        logger.info(f"Using preferred data source: {name}")
                        return
                    else:
                        logger.warning(f"Preferred data source '{name}' is not available, falling back to automatic selection")
                        break

        # Automatic selection (priority order)
        for name, source in self.data_sources:
            if source.is_available():
                self.current_source = source
                self.current_source_name = name
                logger.info(f"Selected data source: {name}")
                break

    def _require_source(self):
        if self.current_source is None:
            raise RuntimeError("No available data source configured")
        return self.current_source

    def get_sp500_components(self, date: str = None) -> pd.DataFrame:
        """Get S&P 500 components using best available source."""
        return self._require_source().get_sp500_components(date)

    def get_fundamental_data(self, tickers: pd.DataFrame,
                           start_date: str, end_date: str, align_quarter_dates: bool = False) -> pd.DataFrame:
        """Get fundamental data using best available source."""
        return self._require_source().get_fundamental_data(tickers, start_date, end_date, align_quarter_dates)

    def get_price_data(self, tickers: pd.DataFrame,
                      start_date: str, end_date: str) -> pd.DataFrame:
        """Get price data using best available source."""
        return self._require_source().get_price_data(tickers, start_date, end_date)

    def get_news(self, ticker: str, from_date: str, to_date: str,
                 analyze_sentiment: bool = False,
                 sentiment_model: Optional[str] = None,
                 force_refresh: bool = False) -> pd.DataFrame:
        """Get news data using best available source."""
        source = self._require_source()
        fetcher = getattr(source, 'get_news', None)
        if not callable(fetcher):
            raise NotImplementedError(f"{self.current_source_name} does not support news retrieval")
        return fetcher(
            ticker,
            from_date,
            to_date,
            analyze_sentiment=analyze_sentiment,
            sentiment_model=sentiment_model,
            force_refresh=force_refresh
        )

    def get_source_info(self) -> Dict[str, Any]:
        """Get information about current data source."""
        return {
            'current_source': self.current_source_name,
            'available_sources': [name for name, source in self.data_sources if source.is_available()],
            'cache_dir': self.cache_dir
        }


# Global data source manager instance
_data_manager = None
_data_manager_config = {}

def get_data_manager(cache_dir: str = "./data/cache", preferred_source: Optional[str] = None) -> DataSourceManager:
    """
    Get global data source manager instance.
    
    Args:
        cache_dir: Directory for caching data
        preferred_source: Preferred data source name ('FMP'), 
                        None for automatic selection
    
    Returns:
        DataSourceManager instance
        
    Examples:
        # Automatic selection (default)
        manager = get_data_manager()
        
        # Force use FMP (if API key is configured)
        manager = get_data_manager(preferred_source='FMP')
    """
    global _data_manager, _data_manager_config
    
    # Check if we need to recreate the manager
    current_config = {'cache_dir': cache_dir, 'preferred_source': preferred_source}
    
    if _data_manager is None or _data_manager_config != current_config:
        _data_manager = DataSourceManager(cache_dir, preferred_source)
        _data_manager_config = current_config
        
    return _data_manager


# Convenience functions for backward compatibility
def fetch_sp500_tickers(output_path: str = "./data/sp500_tickers.csv", preferred_source='FMP') -> pd.DataFrame:
    """Fetch S&P 500 tickers and save to file."""
    manager = get_data_manager(preferred_source=preferred_source)
    components = manager.get_sp500_components()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    components.to_csv(output_path, index=False)

    logger.info(f"Saved {len(components)} tickers to {output_path}")
    return components


def fetch_nasdaq100_tickers(preferred_source='FMP') -> pd.DataFrame:
    """Fetch NASDAQ 100 tickers from FMP."""
    manager = get_data_manager(preferred_source=preferred_source)
    fetcher = manager._require_source()

    url = f"{fetcher.base_url}/nasdaq-constituent?apikey={fetcher.api_key}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame({
        'tickers': [item['symbol'] for item in data],
        'sectors': [item.get('sector', '') for item in data],
        'dateFirstAdded': [item.get('dateFirstAdded') or '' for item in data],
    })
    logger.info(f"Fetched {len(df)} NASDAQ 100 tickers")
    return df


def get_sp500_members_at_date(target_date: str,
                              csv_path: str = None) -> set:
    """Return the set of SP500 tickers as of *target_date*.

    Uses the historical constituents CSV (one row per snapshot date).
    Picks the latest snapshot whose date <= target_date, regardless of CSV row order.
    """
    if csv_path is None:
        csv_path = os.path.join(project_root, "data", "sp500_historical_constituents.csv")
    target_day = _parse_date_to_epoch_day(target_date)
    if target_day is None:
        return set()

    best_day: Optional[int] = None
    best_tickers: Optional[str] = None
    with open(csv_path, mode='r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row_day = _parse_date_to_epoch_day(row.get('date'))
            if row_day is None or row_day > target_day:
                continue
            if best_day is None or row_day >= best_day:
                best_day = row_day
                best_tickers = row.get('tickers')

    if best_tickers is None or (isinstance(best_tickers, float) and math.isnan(best_tickers)):
        return set()
    return {tok.strip() for tok in str(best_tickers).split(',') if tok.strip()}


def get_all_historical_sp500_tickers(csv_path: str = None,
                                     start_date: str = "2015-01-01") -> set:
    """Return every ticker that has ever been in SP500 since *start_date*."""
    if csv_path is None:
        csv_path = os.path.join(project_root, "data", "sp500_historical_constituents.csv")
    start_day = _parse_date_to_epoch_day(start_date)
    if start_day is None:
        return set()

    all_tickers: set = set()
    with open(csv_path, mode='r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row_day = _parse_date_to_epoch_day(row.get('date'))
            if row_day is None or row_day < start_day:
                continue
            raw_tickers = row.get('tickers')
            if raw_tickers is None or (isinstance(raw_tickers, float) and math.isnan(raw_tickers)):
                continue
            for tok in str(raw_tickers).split(','):
                clean = tok.strip()
                if clean:
                    all_tickers.add(clean)
    return all_tickers


def fetch_fundamental_data(tickers: List[str] | pd.DataFrame, start_date: str, end_date: str,
                          align_quarter_dates: bool = False, preferred_source='FMP') -> pd.DataFrame:
    """
    Fetch fundamental data for tickers.
    
    All data is automatically stored in and retrieved from the database.
    No CSV files are created.
    
    Args:
        tickers: List of ticker symbols or DataFrame with tickers and sectors
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        align_quarter_dates: Whether to align quarter dates to Mar/Jun/Sep/Dec 1st
        preferred_source: Preferred data source ('FMP')
        
    Returns:
        DataFrame with fundamental data from database
    """
    manager = get_data_manager(preferred_source=preferred_source)
    if isinstance(tickers, list):
        tickers = pd.DataFrame({'tickers': tickers, 'sectors': [None] * len(tickers), 'dateFirstAdded': [None] * len(tickers)})
    df = manager.get_fundamental_data(tickers, start_date, end_date, align_quarter_dates)
    
    logger.info(f"Retrieved {len(df)} fundamental records from database")
    return df


def fetch_price_data(tickers: List[str] | pd.DataFrame, start_date: str, end_date: str,
                    preferred_source='FMP') -> pd.DataFrame:
    """
    Fetch price data for tickers.
    
    All data is automatically stored in and retrieved from the database.
    No CSV files are created.
    
    Args:
        tickers: List of ticker symbols or DataFrame with tickers and sectors
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        preferred_source: Preferred data source ('FMP')
        
    Returns:
        DataFrame with price data from database
    """
    manager = get_data_manager(preferred_source=preferred_source)
    if isinstance(tickers, list):
        tickers = pd.DataFrame({'tickers': tickers, 'sectors': [None] * len(tickers), 'dateFirstAdded': [None] * len(tickers)})
    df = manager.get_price_data(tickers, start_date, end_date)
    
    logger.info(f"Retrieved {len(df)} price records from database")
    return df


def fetch_news(ticker: str, start_date: str, end_date: str,
               analyze_sentiment: bool = False,
               sentiment_model: Optional[str] = None,
               force_refresh: bool = False,
               preferred_source='FMP') -> pd.DataFrame:
    """
    Fetch news for a ticker with optional GPT情绪分析.

    Args:
        ticker: 股票代码
        start_date: 起始日期 (YYYY-MM-DD)
        end_date: 结束日期 (YYYY-MM-DD)
        analyze_sentiment: 是否调用 GPT 进行情绪分析
        sentiment_model: 覆盖默认 GPT 模型
        force_refresh: 是否忽略缓存强制重新抓取
        preferred_source: 指定数据源

    Returns:
        DataFrame of news articles with sentiment metadata.
    """
    manager = get_data_manager(preferred_source=preferred_source)
    return manager.get_news(
        ticker,
        start_date,
        end_date,
        analyze_sentiment=analyze_sentiment,
        sentiment_model=sentiment_model,
        force_refresh=force_refresh
    )


if __name__ == "__main__":
    # Test the data source manager
    logging.basicConfig(level=logging.INFO)

    manager = get_data_manager()
    info = manager.get_source_info()
    print(f"Data Source Info: {info}")

    # Test fetching data
    components = fetch_sp500_tickers()
    print(f"Fetched {len(components)} tickers")

    # # 按字母顺序对tickers排序
    # tickers = sorted(tickers)
    # tickers = ["AEP", "ADM", "INCY", "LIN", "URI", "NVDA"]
    tickers = ["NVDA"]

    # Fetch sample data
    # end_date = datetime.now().strftime('%Y-%m-%d')
    # fundamentals = fetch_fundamental_data(
    #     components, "2015-10-15", "2025-10-15", align_quarter_dates=True
    # )
    # print(f"Fetched {len(fundamentals)} fundamental records")
    # fundamentals.to_csv("./data/fundamentals.csv", index=False)

    # # Fetch sample data
    # fundamentals = fetch_fundamental_data(
    #     tickers[:5], "2025-06-01", "2025-09-15", align_quarter_dates=True
    # )
    # print(f"Fetched {len(fundamentals)} fundamental records")

    # # Fetch sample data
    # fundamentals = fetch_fundamental_data(
    #     tickers[:5], "2025-09-10", "2025-10-20", align_quarter_dates=True
    # )
    # print(f"Fetched {len(fundamentals)} fundamental records")

    # prices = fetch_price_data(
    #     tickers[:5], "2022-01-01", "2025-12-31"
    # )
    # print(f"Fetched {len(prices)} price records")

    # Fetch news sample with情绪分析（需配置 FMP & OpenAI API Key）
    news_df = fetch_news(
        ticker="NVDA",
        start_date="2025-01-01",
        end_date="2025-01-03",
        analyze_sentiment=True
    )
    print(f"Fetched {len(news_df)} cached+fresh news rows")
    news_df.to_csv("./data/news_nvda.csv", index=False)
    if not news_df.empty:
        preview_cols = ['published_date', 'publisher', 'title', 'sentiment']
        available_cols = [col for col in preview_cols if col in news_df.columns]
        print(news_df[available_cols].head())
