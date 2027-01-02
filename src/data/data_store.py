# -*- coding: utf-8 -*-
"""
Data Store Module
================

Manages data persistence and caching:
- Local SQLite database storage with schema indexing and batched I/O
- Incremental data updates and gap detection
- Cache management
"""

from __future__ import annotations

import bisect
import contextlib
from datetime import date as _date
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.data.trading_calendar import (
    consolidate_date_ranges,
    get_missing_trading_days,
    get_trading_days_set,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SQLITE_IN_CHUNK_SIZE = 500
_REAL_SCALARS = (int, float, np.floating, np.integer)

_NEW_FUNDAMENTAL_COLS: Tuple[str, ...] = (
    "gross_margin",
    "operating_margin",
    "ebitda_margin",
    "pretax_margin",
    "effective_tax_rate",
    "ebt_per_ebit",
    "net_income_per_ebt",
    "asset_turnover",
    "fixed_asset_turnover",
    "inventory_turnover",
    "payables_turnover",
    "wc_turnover",
    "debt_to_assets",
    "debt_to_capital",
    "lt_debt_to_capital",
    "financial_leverage",
    "interest_coverage",
    "debt_service_coverage",
    "debt_to_mktcap",
    "fcf_per_share",
    "ocf_per_share",
    "cash_per_share",
    "capex_per_share",
    "fcf_to_ocf",
    "ocf_ratio",
    "ocf_to_sales",
    "ocf_coverage",
    "st_ocf_coverage",
    "capex_coverage",
    "revenue_per_share",
    "tangible_bvps",
    "interest_debt_per_share",
    "peg",
    "price_to_fcf",
    "price_to_ocf",
    "price_to_fair_value",
    "ev_multiple",
    "dividend_payout",
    "dividend_yield",
    "div_capex_coverage",
    "solvency_ratio",
)

_PRICE_COLUMN_MAPPING: Dict[str, str] = {
    "tic": "ticker",
    "datadate": "date",
    "prcod": "open",
    "prchd": "high",
    "prcld": "low",
    "prccd": "close",
    "cshtrd": "volume",
}


# ============================================================================
# Internal Normalization & SQLite Helpers
# ============================================================================

def _iter_chunks(items: Sequence[str], chunk_size: int = _SQLITE_IN_CHUNK_SIZE) -> Iterable[List[str]]:
    """Yield slices of at most ``chunk_size`` elements to stay well under SQLite variable limits."""
    for idx in range(0, len(items), chunk_size):
        yield list(items[idx : idx + chunk_size])


def _is_missing_scalar(v: Any) -> bool:
    """Return True for scalar missing sentinels (None, pd.NA, pd.NaT, NaN, datetime64 NaT)."""
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    t = type(v)
    if t is str or t is int:
        return False
    if t is float:
        return math.isnan(v)
    if isinstance(v, (float, np.floating)):
        return math.isnan(float(v))
    if isinstance(v, np.datetime64):
        return bool(np.isnat(v))
    return False


def _dedup_preserve_order(items: Iterable[Any]) -> List[str]:
    """Convert iterable to deduplicated list of strings preserving first-seen order."""
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if _is_missing_scalar(item):
            continue
        s = str(item)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _parse_date_to_iso(value: Any) -> Optional[str]:
    """Normalize a date-like value to YYYY-MM-DD (UTC) or None without warnings."""
    if _is_missing_scalar(value):
        return None
    if type(value) is str:
        raw = value.strip()
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            try:
                _date.fromisoformat(raw)
                return raw
            except ValueError:
                pass
        if not raw:
            return None
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.strftime("%Y-%m-%d")


def _parse_date_to_ordinal(value: Any) -> Optional[int]:
    """Parse a date-like value to Gregorian ordinal integer (UTC), or None if invalid."""
    if _is_missing_scalar(value):
        return None
    if type(value) is str:
        raw = value.strip()
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            try:
                return _date.fromisoformat(raw).toordinal()
            except ValueError:
                pass
        if not raw:
            return None
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.date().toordinal()


def _normalize_date_series_to_iso(series: pd.Series) -> List[Optional[str]]:
    """Vectorized date normalization for a Series with fast path for ISO strings."""
    n = len(series)
    if n == 0:
        return []
    if isinstance(series.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(series.dtype):
        dt = pd.DatetimeIndex(series)
        if dt.tz is not None:
            dt = dt.tz_convert("UTC").tz_localize(None)
        return [None if pd.isna(v) else v.strftime("%Y-%m-%d") for v in dt]

    # Check if all non-null entries are already canonical YYYY-MM-DD strings
    vals = series.tolist()
    all_iso = True
    for v in vals:
        if type(v) is str:
            if len(v) == 10 and v[4] == "-" and v[7] == "-":
                continue
            all_iso = False
            break
        if _is_missing_scalar(v):
            continue
        all_iso = False
        break

    if all_iso:
        out: List[Optional[str]] = []
        for v in vals:
            if type(v) is str:
                s = v.strip()
                if len(s) == 10 and s[4] == "-" and s[7] == "-":
                    try:
                        _date.fromisoformat(s)
                        out.append(s)
                    except ValueError:
                        out.append(None)
                else:
                    out.append(_parse_date_to_iso(s))
            elif _is_missing_scalar(v):
                out.append(None)
            else:
                out.append(_parse_date_to_iso(v))
        return out

    parsed = pd.to_datetime(series, format="mixed", utc=True, errors="coerce")
    dt = pd.DatetimeIndex(parsed)
    if dt.tz is not None:
        dt = dt.tz_convert("UTC").tz_localize(None)
    return [None if pd.isna(v) else v.strftime("%Y-%m-%d") for v in dt]


def _series_to_optional_float_list(series: pd.Series, col_name: str) -> List[Optional[float]]:
    """Convert a numeric column into a Python list of finite float or None."""
    n = len(series)
    if n == 0:
        return []
    dtype = series.dtype
    if (
        pd.api.types.is_complex_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    ):
        raise ValueError(f"Column {col_name!r} must be real numeric, got {dtype}")
    if dtype == object:
        for v in series.tolist():
            if isinstance(v, (bool, np.bool_, complex, np.complexfloating)):
                raise ValueError(
                    f"Column {col_name!r} must be real numeric, got {type(v).__name__}"
                )
    if dtype == np.float64:
        arr = series.to_numpy(copy=False)
    else:
        try:
            arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {col_name!r} contains non-numeric values") from exc

    if np.isfinite(arr).all():
        return arr.tolist()
    return [float(v) if math.isfinite(v) else None for v in arr.tolist()]


def _series_to_optional_str_list(series: pd.Series) -> List[Optional[str]]:
    """Convert a string/object column into a list of non-empty strings or None (fixing NaN -> 'nan')."""
    n = len(series)
    if n == 0:
        return []
    vals = series.tolist()
    out: List[Optional[str]] = []
    for v in vals:
        if type(v) is str:
            out.append(v if v != "" else None)
        elif _is_missing_scalar(v):
            out.append(None)
        else:
            s = str(v)
            out.append(s if s != "" else None)
    return out


def _sanitize_json_value(val: Any) -> Any:
    """Recursively convert pandas/numpy values to valid strict JSON primitives."""
    if _is_missing_scalar(val):
        return None
    t = type(val)
    if t is str or t is int or t is bool:
        return val
    if t is float:
        return val if math.isfinite(val) else None
    if isinstance(val, (np.floating, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, (pd.Timestamp, datetime, _date)):
        try:
            if pd.isna(val):
                return None
        except Exception:
            pass
        return val.isoformat()
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    if isinstance(val, np.ndarray):
        return [_sanitize_json_value(v) for v in val.tolist()]
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    return str(val)


def _scandir_stats(root_dir: Path) -> Tuple[int, int]:
    """Compute total bytes and file count under root_dir using os.scandir."""
    total_size = 0
    file_count = 0
    stack = [str(root_dir)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total_size += entry.stat(follow_symlinks=False).st_size
                            file_count += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return total_size, file_count


class DataStore:
    """Data store for managing persistent SQLite storage."""

    def __init__(self, base_dir: Optional[str] = None):
        """
        Initialize data store.

        Args:
            base_dir: Base directory for data storage (uses config.data.base_dir if None)
        """
        if base_dir is None:
            try:
                from src.config.settings import get_config

                config = get_config()
                base_dir = config.data.base_dir
            except Exception as e:
                logger.warning(f"Failed to load config, using default 'data': {e}")
                base_dir = "data"

        self.base_dir = Path(base_dir)
        self.processed_dir = self.base_dir / "processed"
        self.db_path = self.base_dir / "finrl_trading.db"

        for dir_path in (self.base_dir, self.processed_dir):
            dir_path.mkdir(parents=True, exist_ok=True)

        self._init_database()

    @contextlib.contextmanager
    def _connect(self):
        """Open a SQLite connection with safe timeout/pragmas and guaranteed close."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA cache_size = -16000")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_database(self) -> None:
        """Initialize SQLite schema, idempotent column migrations, and secondary indexes."""
        with self._connect() as conn:

            # Enable persistent WAL mode once for concurrent reads + fast atomic batch commits
            current_mode = conn.execute("PRAGMA journal_mode").fetchone()
            if not current_mode or str(current_mode[0]).lower() != "wal":
                conn.execute("PRAGMA journal_mode = WAL")

            # Price data table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS price_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    adj_close REAL,
                    volume REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, date)
                )
                """
            )

            # S&P 500 components table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sp500_components_details (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    tickers TEXT NOT NULL,
                    sectors TEXT NOT NULL,
                    dateFirstAdded TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(date, tickers, sectors)
                )
                """
            )

            # Raw fundamentals (per-row) storage keyed by source/payload/ticker/date
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS raw_payloads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    row_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(source, payload, ticker, date)
                )
                """
            )

            # News articles table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS news_articles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    published_datetime TEXT NOT NULL,
                    published_date TEXT NOT NULL,
                    publisher TEXT,
                    title TEXT,
                    site TEXT,
                    image TEXT,
                    body TEXT,
                    url TEXT,
                    raw_json TEXT,
                    sentiment TEXT,
                    sentiment_confidence REAL,
                    sentiment_model TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, published_datetime, title)
                )
                """
            )

            # Track requested news ranges to avoid repeated API calls
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS news_fetch_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    record_count INTEGER DEFAULT 0,
                    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, start_date, end_date)
                )
                """
            )

            # Fundamental data table (processed quarterly factors)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fundamental_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    datadate TEXT NOT NULL,
                    gsector TEXT,
                    adj_close_q REAL,
                    EPS REAL,
                    BPS REAL,
                    DPS REAL,
                    cur_ratio REAL,
                    quick_ratio REAL,
                    cash_ratio REAL,
                    acc_rec_turnover REAL,
                    debt_ratio REAL,
                    debt_to_equity REAL,
                    pe REAL,
                    ps REAL,
                    pb REAL,
                    roe REAL,
                    net_income_ratio REAL,
                    y_return REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, datadate)
                )
                """
            )

            # Inspect existing fundamental_data columns ONCE (avoid 43 failing ALTER TABLE statements)
            existing_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(fundamental_data)").fetchall()
            }
            for col_def in ("filing_date TEXT", "accepted_date TEXT"):
                col_name = col_def.split()[0]
                if col_name not in existing_cols:
                    try:
                        conn.execute(f"ALTER TABLE fundamental_data ADD COLUMN {col_def}")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column name" not in str(exc).lower():
                            raise
                    existing_cols.add(col_name)

            for col in _NEW_FUNDAMENTAL_COLS:
                if col not in existing_cols:
                    try:
                        conn.execute(f"ALTER TABLE fundamental_data ADD COLUMN {col} REAL")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column name" not in str(exc).lower():
                            raise
                    existing_cols.add(col)

            # Secondary index for news_articles range + recency ordering
            # (news_fetch_log already has UNIQUE(ticker, start_date, end_date) autoindex)
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_news_articles_ticker_pubdate
                ON news_articles(ticker, published_date DESC, published_datetime DESC)
                """
            )

            conn.commit()
            logger.info(f"Initialized database at {self.db_path}")

    def save_price_data(self, df: pd.DataFrame) -> int:
        """
        Save price data to database (batched vectorized upsert).

        Args:
            df: DataFrame with columns: ticker/tic, date/datadate,
                open/prcod, high/prchd, low/prcld, close/prccd, adj_close, volume/cshtrd

        Returns:
            Number of rows inserted/updated
        """
        if df is None or df.empty:
            return 0

        # Build rename map only for columns that need renaming (single copy at most)
        rename_map = {
            old_col: new_col
            for old_col, new_col in _PRICE_COLUMN_MAPPING.items()
            if old_col in df.columns and new_col not in df.columns
        }
        work = df.rename(columns=rename_map) if rename_map else df

        n_rows = len(work)
        if "ticker" in work.columns:
            tickers = _series_to_optional_str_list(work["ticker"])
        elif "gvkey" in work.columns:
            tickers = _series_to_optional_str_list(work["gvkey"])
        else:
            tickers = ["UNKNOWN"] * n_rows

        if "date" in work.columns:
            dates = _normalize_date_series_to_iso(work["date"])
        elif isinstance(work.index, pd.DatetimeIndex):
            dt_idx = work.index
            if dt_idx.tz is not None:
                dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
            dates = [None if pd.isna(v) else v.strftime("%Y-%m-%d") for v in dt_idx]
        else:
            dates = [None] * n_rows

        numeric_cols: Dict[str, List[Optional[float]]] = {}
        for col in ("open", "high", "low", "close", "adj_close", "volume"):
            if col in work.columns:
                numeric_cols[col] = _series_to_optional_float_list(work[col], col)
            else:
                numeric_cols[col] = [None] * n_rows

        # Deduplicate (ticker, date) keeping last valid occurrence in input order
        deduped: Dict[Tuple[str, str], int] = {}
        for idx in range(n_rows):
            tic = tickers[idx]
            dt_str = dates[idx]
            if tic is None or dt_str is None:
                continue
            deduped[(tic, dt_str)] = idx

        if not deduped:
            return 0

        opens = numeric_cols["open"]
        highs = numeric_cols["high"]
        lows = numeric_cols["low"]
        closes = numeric_cols["close"]
        adj_closes = numeric_cols["adj_close"]
        volumes = numeric_cols["volume"]

        rows = [
            (
                tic,
                dt_str,
                opens[idx],
                highs[idx],
                lows[idx],
                closes[idx],
                adj_closes[idx],
                volumes[idx],
            )
            for (tic, dt_str), idx in deduped.items()
        ]

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO price_data
                (ticker, date, open, high, low, close, adj_close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

        rows_affected = len(rows)
        logger.info(f"Saved {rows_affected} price data records to database")
        return rows_affected

    def get_price_data(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """
        Get price data from database (deduplicated & chunked to avoid SQLite variable limits).

        Args:
            tickers: List/Series/DataFrame of ticker symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with price data
        """
        if isinstance(tickers, pd.Series):
            tickers_list = _dedup_preserve_order(tickers.tolist())
        elif isinstance(tickers, pd.DataFrame):
            tickers_list = (
                _dedup_preserve_order(tickers["tickers"].tolist())
                if "tickers" in tickers.columns
                else []
            )
        else:
            tickers_list = _dedup_preserve_order(tickers) if tickers is not None else []

        if not tickers_list or not start_date or not end_date or start_date > end_date:
            return pd.DataFrame()

        if len(tickers_list) > _SQLITE_IN_CHUNK_SIZE:
            tickers_list = sorted(tickers_list)

        frames: List[pd.DataFrame] = []
        with self._connect() as conn:
            for chunk in _iter_chunks(tickers_list):
                placeholders = ",".join("?" * len(chunk))
                query = f"""
                    SELECT ticker, date, open, high, low, close, adj_close, volume
                    FROM price_data
                    WHERE ticker IN ({placeholders})
                    AND date >= ? AND date <= ?
                    ORDER BY ticker, date
                """
                part = pd.read_sql_query(query, conn, params=chunk + [start_date, end_date])
                if not part.empty:
                    frames.append(part)

        if not frames:
            return pd.DataFrame()

        df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
        df = df.rename(
            columns={
                "ticker": "tic",
                "date": "datadate",
                "open": "prcod",
                "high": "prchd",
                "low": "prcld",
                "close": "prccd",
                "volume": "cshtrd",
            }
        )
        df["gvkey"] = df["tic"]
        return df

    # =========================
    # News helpers
    # =========================

    @staticmethod
    def news_publication_time(article: Dict[str, Any]) -> Optional[datetime]:
        """Read a source date without filling in missing dates from the system clock."""
        for field in ("publishedDate", "published_datetime", "date"):
            value = article.get(field)
            if isinstance(value, str):
                try:
                    return datetime.fromisoformat(value.strip())
                except ValueError:
                    continue
        return None

    def save_news_articles(self, ticker: str, articles: List[Dict[str, Any]]) -> int:
        """Persist news articles with a source publication date."""
        if not ticker or not articles:
            return 0

        rows = []
        dumps = json.dumps
        pub_time_fn = self.news_publication_time
        for article in articles:
            symbol = article.get("symbol") or ticker
            published_ts = pub_time_fn(article)
            if published_ts is None:
                continue
            published_datetime = published_ts.strftime("%Y-%m-%d %H:%M:%S")
            published_date = published_ts.strftime("%Y-%m-%d")
            body = article.get("text") or article.get("body") or ""

            rows.append(
                (
                    symbol,
                    published_datetime,
                    published_date,
                    article.get("publisher"),
                    article.get("title"),
                    article.get("site"),
                    article.get("image"),
                    body,
                    article.get("url"),
                    dumps(article, ensure_ascii=False),
                    article.get("sentiment"),
                    article.get("sentiment_confidence"),
                    article.get("sentiment_model"),
                )
            )

        if not rows:
            return 0

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO news_articles
                (ticker, published_datetime, published_date, publisher, title, site, image, body, url, raw_json,
                 sentiment, sentiment_confidence, sentiment_model, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                rows,
            )
            conn.commit()

        logger.info(f"Saved {len(rows)} news articles for {ticker}")
        return len(rows)

    def get_news_articles(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load cached news articles."""
        if not ticker:
            return pd.DataFrame()

        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT ticker, published_datetime, published_date, publisher, title, site, image, body, url,
                       sentiment, sentiment_confidence, sentiment_model
                FROM news_articles
                WHERE ticker = ?
                  AND published_date >= ?
                  AND published_date <= ?
                ORDER BY published_datetime DESC
                """,
                conn,
                params=(ticker, start_date, end_date),
            )

        return df

    def save_news_fetch_range(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        record_count: int,
    ) -> None:
        """Store fetched date ranges for news."""
        if not ticker or not start_date or not end_date:
            return

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO news_fetch_log (ticker, start_date, end_date, record_count, fetched_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (ticker, start_date, end_date, int(record_count)),
            )
            conn.commit()

    def get_missing_news_ranges(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
    ) -> List[Tuple[str, str]]:
        """Identify which sub ranges of [start_date, end_date] have not been fetched yet."""
        if not ticker:
            return [(start_date, end_date)]

        req_start_ord = _parse_date_to_ordinal(start_date)
        req_end_ord = _parse_date_to_ordinal(end_date)
        if req_start_ord is None or req_end_ord is None or req_start_ord > req_end_ord:
            return []

        req_start_str = _date.fromordinal(req_start_ord).isoformat()
        req_end_str = _date.fromordinal(req_end_ord).isoformat()

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT start_date, end_date
                FROM news_fetch_log
                WHERE ticker = ?
                  AND start_date <= ?
                  AND end_date >= ?
                ORDER BY start_date
                """,
                (ticker, req_end_str, req_start_str),
            ).fetchall()

        existing_ranges: List[Tuple[int, int]] = []
        for s_raw, e_raw in rows:
            s_ord = _parse_date_to_ordinal(s_raw)
            e_ord = _parse_date_to_ordinal(e_raw)
            if s_ord is None or e_ord is None or s_ord > e_ord:
                continue
            if e_ord < req_start_ord or s_ord > req_end_ord:
                continue
            existing_ranges.append((s_ord, e_ord))

        merged_ranges = self._merge_ordinal_ranges(existing_ranges)

        missing: List[Tuple[str, str]] = []
        pointer = req_start_ord
        fromordinal = _date.fromordinal
        for s_ord, e_ord in merged_ranges:
            cover_start = req_start_ord if req_start_ord > s_ord else s_ord
            cover_end = req_end_ord if req_end_ord < e_ord else e_ord

            if cover_start > pointer:
                gap_end = cover_start - 1
                if gap_end >= pointer:
                    missing.append(
                        (fromordinal(pointer).isoformat(), fromordinal(gap_end).isoformat())
                    )

            next_ptr = cover_end + 1
            if next_ptr > pointer:
                pointer = next_ptr
            if pointer > req_end_ord:
                break

        if pointer <= req_end_ord:
            missing.append((fromordinal(pointer).isoformat(), fromordinal(req_end_ord).isoformat()))

        return missing

    def update_news_sentiment(
        self,
        ticker: str,
        published_datetime: str,
        sentiment: Optional[str],
        sentiment_confidence: Optional[float],
        sentiment_model: Optional[str],
    ) -> None:
        """Update sentiment fields for an existing news record."""
        if not ticker or not published_datetime:
            return

        if sentiment_confidence is not None:
            t = type(sentiment_confidence)
            if t is float:
                conf: Optional[float] = sentiment_confidence if math.isfinite(sentiment_confidence) else None
            elif t is int or (isinstance(sentiment_confidence, _REAL_SCALARS) and not isinstance(sentiment_confidence, (bool, np.bool_))):
                fv = float(sentiment_confidence)
                conf = fv if math.isfinite(fv) else None
            else:
                raise ValueError(f"sentiment_confidence must be a real number or None, got {sentiment_confidence!r}")
        else:
            conf = None

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE news_articles
                   SET sentiment = ?,
                       sentiment_confidence = ?,
                       sentiment_model = ?,
                       updated_at = CURRENT_TIMESTAMP
                 WHERE ticker = ? AND published_datetime = ?
                """,
                (sentiment, conf, sentiment_model, ticker, published_datetime),
            )
            conn.commit()

    @staticmethod
    def _merge_ordinal_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Merge overlapping or adjacent ordinal date ranges."""
        if not ranges:
            return []
        sorted_ranges = sorted(ranges, key=lambda item: item[0])
        merged: List[Tuple[int, int]] = [sorted_ranges[0]]
        for s_ord, e_ord in sorted_ranges[1:]:
            last_start, last_end = merged[-1]
            if s_ord <= last_end + 1:
                if e_ord > last_end:
                    merged[-1] = (last_start, e_ord)
            else:
                merged.append((s_ord, e_ord))
        return merged

    @staticmethod
    def _merge_date_ranges(
        ranges: List[Tuple[pd.Timestamp, pd.Timestamp]],
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """Merge overlapping or adjacent Timestamp date ranges."""
        if not ranges:
            return []
        ord_ranges: List[Tuple[int, int]] = []
        for start_ts, end_ts in ranges:
            if pd.isna(start_ts) or pd.isna(end_ts) or start_ts > end_ts:
                continue
            ord_ranges.append((start_ts.date().toordinal(), end_ts.date().toordinal()))
        merged_ords = DataStore._merge_ordinal_ranges(ord_ranges)
        fromordinal = _date.fromordinal
        return [
            (pd.Timestamp(fromordinal(s_ord)), pd.Timestamp(fromordinal(e_ord)))
            for s_ord, e_ord in merged_ords
        ]

    def get_missing_price_dates(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        exchange: str = "NYSE",
    ) -> List[Tuple[str, str]]:
        """
        Identify missing date ranges for price data using real trading calendar.

        Args:
            ticker: Ticker symbol
            start_date: Requested start date (YYYY-MM-DD)
            end_date: Requested end date (YYYY-MM-DD)
            exchange: Exchange name (default: NYSE)

        Returns:
            List of (start_date, end_date) tuples for missing ranges
        """
        if not ticker or not start_date or not end_date or start_date > end_date:
            return []

        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT date
                FROM price_data
                WHERE ticker = ? AND date >= ? AND date <= ?
                ORDER BY date
                """,
                (ticker, start_date, end_date),
            )
            existing_dates = [row[0] for row in cur]

        if not existing_dates:
            return [(start_date, end_date)]

        missing_trading_days = get_missing_trading_days(
            existing_dates,
            start_date,
            end_date,
            exchange=exchange,
        )
        if not missing_trading_days:
            return []

        return consolidate_date_ranges(missing_trading_days)

    def get_missing_price_dates_bulk(
        self,
        tickers: List[str] | pd.DataFrame,
        start_date: str,
        end_date: str,
        exchange: str = "NYSE",
    ) -> Dict[str, List[Tuple[str, str]]]:
        """
        Bulk version of missing trading date range detection.

        Pre-sorts trading days once and uses O(log T) binary search per distinct
        effective start date plus chunked raw SQLite iterator fetches (avoiding
        O(N * T log T) per-ticker scans and pandas groupby overhead).

        Args:
            tickers: List of symbols or DataFrame with columns 'tickers' and optionally 'dateFirstAdded'
            start_date: YYYY-MM-DD
            end_date: YYYY-MM-DD
            exchange: Trading calendar name

        Returns:
            Dict[ticker, List[(start, end)]]
        """
        results: Dict[str, List[Tuple[str, str]]] = {}
        if tickers is None or not start_date or not end_date:
            return results

        req_start_ord = _parse_date_to_ordinal(start_date)
        req_end_ord = _parse_date_to_ordinal(end_date)
        if req_start_ord is None or req_end_ord is None or req_start_ord > req_end_ord:
            if isinstance(tickers, pd.DataFrame):
                if "tickers" not in tickers.columns:
                    return results
                for t in _dedup_preserve_order(tickers["tickers"].tolist()):
                    results[t] = []
                return results
            for t in _dedup_preserve_order(tickers):
                results[t] = []
            return results

        date_first_added_map: Dict[str, Optional[str]] = {}
        if isinstance(tickers, pd.DataFrame):
            if "tickers" not in tickers.columns:
                return results
            raw_tickers = tickers["tickers"].tolist()
            tickers_list = _dedup_preserve_order(raw_tickers)
            if "dateFirstAdded" in tickers.columns:
                dfa_vals = tickers["dateFirstAdded"].tolist()
                for t_raw, dfa_raw in zip(raw_tickers, dfa_vals):
                    if not _is_missing_scalar(t_raw):
                        date_first_added_map[str(t_raw)] = dfa_raw
        else:
            tickers_list = _dedup_preserve_order(tickers)

        if not tickers_list:
            return results

        # Pre-compute and sort trading days ONCE for [start_date, end_date]
        req_start_str = _date.fromordinal(req_start_ord).isoformat()
        req_end_str = _date.fromordinal(req_end_ord).isoformat()
        sorted_days = sorted(get_trading_days_set(req_start_str, req_end_str, exchange))
        if not sorted_days:
            return {t: [] for t in tickers_list}
        sorted_ords = [_date.fromisoformat(d).toordinal() for d in sorted_days]
        n_days = len(sorted_days)

        # Fetch existing dates for all tickers in chunked raw SQLite queries (no DataFrame/groupby)
        existing_dates_by_ticker: Dict[str, Set[str]] = {t: set() for t in tickers_list}
        with self._connect() as conn:
            for chunk in _iter_chunks(tickers_list):
                placeholders = ",".join("?" * len(chunk))
                cur = conn.execute(
                    f"""
                    SELECT ticker, date
                    FROM price_data
                    WHERE ticker IN ({placeholders}) AND date >= ? AND date <= ?
                    """,
                    chunk + [req_start_str, req_end_str],
                )
                for tic, dt_str in cur:
                    bucket = existing_dates_by_ticker.get(tic)
                    if bucket is not None:
                        bucket.add(dt_str)

        # Cache bisect_left index locally per call for each distinct effective start date
        eff_start_cache: Dict[Optional[int], Tuple[int, bool]] = {}
        bisect_left = bisect.bisect_left
        fromordinal = _date.fromordinal

        for t in tickers_list:
            dfa_raw = date_first_added_map.get(t)
            dfa_ord = _parse_date_to_ordinal(dfa_raw) if dfa_raw is not None else None

            if dfa_ord is not None and dfa_ord > req_start_ord:
                if dfa_ord > req_end_ord:
                    results[t] = []
                    continue
                eff_key: Optional[int] = dfa_ord
            else:
                eff_key = None

            cached = eff_start_cache.get(eff_key)
            if cached is None:
                lo = bisect_left(sorted_days, req_start_str if eff_key is None else fromordinal(eff_key).isoformat())
                cached = (lo, lo < n_days)
                eff_start_cache[eff_key] = cached

            lo, has_days = cached
            if not has_days:
                results[t] = []
                continue

            existing_set = existing_dates_by_ticker.get(t)
            if not existing_set:
                # Fast consolidation over full contiguous slice sorted_days[lo:]
                ranges: List[Tuple[str, str]] = []
                run_start_str = sorted_days[lo]
                run_start_ord = sorted_ords[lo]
                prev_str = run_start_str
                prev_ord = run_start_ord
                for i in range(lo + 1, n_days):
                    cur_ord = sorted_ords[i]
                    cur_str = sorted_days[i]
                    if cur_ord == prev_ord + 1:
                        prev_str = cur_str
                        prev_ord = cur_ord
                    else:
                        ranges.append((run_start_str, prev_str))
                        run_start_str = cur_str
                        run_start_ord = cur_ord
                        prev_str = cur_str
                        prev_ord = cur_ord
                ranges.append((run_start_str, prev_str))
                results[t] = ranges
            else:
                ranges = []
                run_start_str: Optional[str] = None
                prev_str: Optional[str] = None
                prev_ord = -1
                for i in range(lo, n_days):
                    d_str = sorted_days[i]
                    if d_str in existing_set:
                        if run_start_str is not None:
                            ranges.append((run_start_str, prev_str))  # type: ignore[arg-type]
                            run_start_str = None
                        continue
                    d_ord = sorted_ords[i]
                    if run_start_str is None:
                        run_start_str = d_str
                        prev_str = d_str
                        prev_ord = d_ord
                    elif d_ord == prev_ord + 1:
                        prev_str = d_str
                        prev_ord = d_ord
                    else:
                        ranges.append((run_start_str, prev_str))  # type: ignore[arg-type]
                        run_start_str = d_str
                        prev_str = d_str
                        prev_ord = d_ord
                if run_start_str is not None:
                    ranges.append((run_start_str, prev_str))  # type: ignore[arg-type]
                results[t] = ranges

        return results

    def save_sp500_components(
        self,
        date: str,
        tickers: str,
        sectors: str,
        dateFirstAdded: str,
    ) -> bool:
        """Save S&P 500 components to database."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO sp500_components_details (date, tickers, sectors, dateFirstAdded)
                    VALUES (?, ?, ?, ?)
                    """,
                    (date, tickers, sectors, dateFirstAdded),
                )
                conn.commit()

            logger.info(f"Saved S&P 500 components for {date}")
            return True
        except Exception as e:
            logger.error(f"Failed to save S&P 500 components: {e}")
            return False

    def get_sp500_components(self, date: Optional[str] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Get S&P 500 components from database (latest if date is None)."""
        with self._connect() as conn:
            if date:
                result = conn.execute(
                    """
                    SELECT tickers, sectors, dateFirstAdded FROM sp500_components_details
                    WHERE date = ?
                    """,
                    (date,),
                ).fetchone()
            else:
                result = conn.execute(
                    """
                    SELECT tickers, sectors, dateFirstAdded FROM sp500_components_details
                    ORDER BY date DESC LIMIT 1
                    """
                ).fetchone()

            if result:
                return result[0], result[1], result[2]
            return None, None, None

    def get_storage_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        total_size, file_count = _scandir_stats(self.processed_dir)

        if self.db_path.exists():
            total_size += self.db_path.stat().st_size

        with self._connect() as conn:
            price_count = conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0]

        return {
            "total_files": file_count,
            "total_size_mb": total_size / (1024 * 1024),
            "price_records": price_count,
            "database_path": str(self.db_path),
        }

    # =========================
    # Raw fundamentals helpers
    # =========================

    def _find_date_column(self, df: pd.DataFrame) -> Optional[str]:
        """Identify likely date column within a DataFrame."""
        if df is None or df.empty:
            return None

        preferred = (
            "date",
            "datadate",
            "reportdate",
            "reporteddate",
            "filingdate",
            "fillingdate",
            "calendardate",
            "timestamp",
            "datetime",
        )
        lower_map = {col.lower(): col for col in df.columns}

        for candidate in preferred:
            if candidate in lower_map:
                return lower_map[candidate]

        for col in df.columns:
            if col.lower().endswith("date"):
                return col
        return None

    def _save_raw_payload(
        self,
        source: str,
        ticker: Optional[str],
        payload: str,
        start_date: Optional[str],
        end_date: Optional[str],
        data: Any,
    ) -> Optional[str]:
        """
        Save raw fundamentals payload into raw_payloads table.

        Args:
            source: 'FMP' | 'Yahoo' | 'WRDS' etc.
            ticker: Ticker symbol or None for bulk
            payload: e.g., 'income', 'balance', 'cashflow', 'ratios', 'profile', 'yahoo_quarterly_financials'
            start_date: requested start (inclusive, YYYY-MM-DD) or None
            end_date: requested end (inclusive, YYYY-MM-DD) or None
            data: list/dict/DataFrame

        Returns:
            version string if saved, else None
        """
        if data is None:
            return None

        obj_to_store: Optional[pd.DataFrame]
        if isinstance(data, pd.DataFrame):
            obj_to_store = data.copy()
        elif isinstance(data, list):
            try:
                obj_to_store = pd.DataFrame(data)
            except Exception:
                obj_to_store = None
        elif isinstance(data, dict):
            try:
                obj_to_store = pd.json_normalize(data)
            except Exception:
                obj_to_store = None
        else:
            obj_to_store = None

        if obj_to_store is None or obj_to_store.empty:
            logger.warning(f"No tabular data to store for raw payload {payload} ({source})")
            return None

        date_column = self._find_date_column(obj_to_store)
        if not date_column:
            logger.warning(
                f"Skipping raw payload {payload} from {source} for {ticker}: no date column found"
            )
            return None

        try:
            dt_col = pd.to_datetime(
                obj_to_store[date_column],
                format="mixed",
                utc=True,
                errors="coerce",
            )
            dt_idx = pd.DatetimeIndex(dt_col)
            if dt_idx.tz is not None:
                dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
            obj_to_store[date_column] = dt_idx
        except Exception:
            logger.warning(
                f"Failed to parse date column '{date_column}' for raw payload {payload} ({source})"
            )
            return None

        obj_to_store = obj_to_store.dropna(subset=[date_column])
        if obj_to_store.empty:
            logger.warning(
                f"All rows invalid after date parsing for raw payload {payload} ({source})"
            )
            return None

        # Filter by requested date range safely across mixed tz-aware/tz-naive inputs
        try:
            dt_idx = pd.DatetimeIndex(obj_to_store[date_column])
            if start_date:
                start_ts = pd.Timestamp(start_date)
                if start_ts.tzinfo is not None:
                    start_ts = start_ts.tz_convert("UTC").tz_localize(None)
                obj_to_store = obj_to_store[dt_idx >= start_ts]
                dt_idx = pd.DatetimeIndex(obj_to_store[date_column])
            if end_date and not obj_to_store.empty:
                end_ts = pd.Timestamp(end_date)
                if end_ts.tzinfo is not None:
                    end_ts = end_ts.tz_convert("UTC").tz_localize(None)
                obj_to_store = obj_to_store[dt_idx <= end_ts]
        except Exception:
            pass

        if obj_to_store.empty:
            logger.warning(
                f"No rows within requested range for raw payload {payload} of {ticker} ({source})"
            )
            return None

        obj_to_store = obj_to_store.copy()
        obj_to_store[date_column] = pd.DatetimeIndex(obj_to_store[date_column]).strftime("%Y-%m-%d")
        obj_to_store = obj_to_store.sort_values(date_column, kind="mergesort").drop_duplicates(
            subset=[date_column], keep="last"
        )

        # Convert to records without iterrows() and sanitize NaN/Timestamp safely for strict JSON
        records = obj_to_store.to_dict(orient="records")
        key_ticker = ticker or "bulk"
        params: List[Tuple[str, str, str, str, str]] = []
        dumps = json.dumps
        for rec in records:
            try:
                date_str = str(rec.get(date_column, ""))
                if not date_str:
                    continue
                clean_rec = {str(k): _sanitize_json_value(v) for k, v in rec.items()}
                params.append((source, payload, key_ticker, date_str, dumps(clean_rec)))
            except Exception:
                continue

        if not params:
            return None

        try:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO raw_payloads (source, payload, ticker, date, row_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    params,
                )
                conn.commit()
            return f"raw_{payload}_{key_ticker}"
        except Exception as e:
            logger.warning(f"Failed to save raw payload rows for {payload}/{ticker}: {e}")
            return None

    def get_raw_payload(
        self,
        ticker: str,
        payload: str,
        start_date: str,
        end_date: str,
        source: str = "FMP",
    ) -> Optional[List[Dict[str, Any]]]:
        """Load saved raw payload rows from raw_payloads in the requested range."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT row_json FROM raw_payloads
                WHERE source = ? AND payload = ? AND ticker = ?
                  AND date >= ? AND date <= ?
                ORDER BY date
                """,
                (source, payload, ticker, start_date, end_date),
            ).fetchall()

        if not rows:
            return None

        loads = json.loads
        out: List[Dict[str, Any]] = []
        for (row_json,) in rows:
            try:
                out.append(loads(row_json))
            except Exception:
                continue
        return out if out else None

    # =========================
    # Fundamental data helpers
    # =========================

    FUNDAMENTAL_COLS: List[str] = [
        # Original 14 factors
        "EPS",
        "BPS",
        "DPS",
        "cur_ratio",
        "quick_ratio",
        "cash_ratio",
        "acc_rec_turnover",
        "debt_ratio",
        "debt_to_equity",
        "pe",
        "ps",
        "pb",
        "roe",
        "net_income_ratio",
        # Profitability (6) — net_income_per_ebt removed (= 1 - effective_tax_rate)
        "gross_margin",
        "operating_margin",
        "ebitda_margin",
        "pretax_margin",
        "effective_tax_rate",
        "ebt_per_ebit",
        # Efficiency (5)
        "asset_turnover",
        "fixed_asset_turnover",
        "inventory_turnover",
        "payables_turnover",
        "wc_turnover",
        # Leverage (6) — financial_leverage removed (= debt_to_equity + 1)
        "debt_to_assets",
        "debt_to_capital",
        "lt_debt_to_capital",
        "interest_coverage",
        "debt_service_coverage",
        "debt_to_mktcap",
        # Cash Flow (10)
        "fcf_per_share",
        "ocf_per_share",
        "cash_per_share",
        "capex_per_share",
        "fcf_to_ocf",
        "ocf_ratio",
        "ocf_to_sales",
        "ocf_coverage",
        "st_ocf_coverage",
        "capex_coverage",
        # Per-Share (3)
        "revenue_per_share",
        "tangible_bvps",
        "interest_debt_per_share",
        # Valuation (4) — price_to_fair_value removed (= pb)
        "peg",
        "price_to_fcf",
        "price_to_ocf",
        "ev_multiple",
        # Dividend (3)
        "dividend_payout",
        "dividend_yield",
        "div_capex_coverage",
        # Solvency (1)
        "solvency_ratio",
        # Target
        "y_return",
    ]

    def save_fundamental_data(self, df: pd.DataFrame) -> int:
        """
        Save processed fundamental data to database (batched vectorized upsert).

        Args:
            df: DataFrame from data_fetcher.get_fundamental_data().
                Expected columns: gvkey/tic, datadate, gsector, adj_close_q,
                EPS, BPS, DPS, cur_ratio, ..., y_return

        Returns:
            Number of rows inserted/updated
        """
        if df is None or df.empty:
            return 0

        work = df
        if "datadate" not in work.columns and "date" in work.columns:
            work = work.rename(columns={"date": "datadate"})
        if "datadate" not in work.columns:
            logger.warning("fundamental_data missing required column (datadate)")
            return 0

        n_rows = len(work)
        if "ticker" in work.columns:
            tickers = _series_to_optional_str_list(work["ticker"])
        elif "tic" in work.columns:
            tickers = _series_to_optional_str_list(work["tic"])
        elif "gvkey" in work.columns:
            tickers = _series_to_optional_str_list(work["gvkey"])
        else:
            tickers = ["UNKNOWN"] * n_rows

        dates = _normalize_date_series_to_iso(work["datadate"])

        # Filter valid rows and deduplicate (ticker, datadate) keeping last occurrence
        keep_map: Dict[Tuple[str, str], int] = {}
        for idx in range(n_rows):
            tic = tickers[idx]
            dt_str = dates[idx]
            if tic is None or dt_str is None:
                continue
            keep_map[(tic, dt_str)] = idx

        if not keep_map:
            return 0

        keep_indices = list(keep_map.values())
        if len(keep_indices) == n_rows:
            sub = work
            ordered_keys = list(keep_map.keys())
        else:
            sub = work.iloc[keep_indices]
            ordered_keys = [(tickers[i], dates[i]) for i in keep_indices]  # type: ignore[misc]

        # Vectorized extraction of metadata + all factor columns (NaN/pd.NA -> None, never literal "nan")
        gsectors = (
            _series_to_optional_str_list(sub["gsector"])
            if "gsector" in sub.columns
            else [None] * len(sub)
        )
        adj_close_q = (
            _series_to_optional_float_list(sub["adj_close_q"], "adj_close_q")
            if "adj_close_q" in sub.columns
            else [None] * len(sub)
        )
        filing_dates = (
            _series_to_optional_str_list(sub["filing_date"])
            if "filing_date" in sub.columns
            else [None] * len(sub)
        )
        accepted_dates = (
            _series_to_optional_str_list(sub["accepted_date"])
            if "accepted_date" in sub.columns
            else [None] * len(sub)
        )

        factor_cols = self.FUNDAMENTAL_COLS
        factor_lists: List[List[Optional[float]]] = [
            _series_to_optional_float_list(sub[col], col)
            if col in sub.columns
            else [None] * len(sub)
            for col in factor_cols
        ]

        rows = [
            (tic, dt_str, gsectors[i], adj_close_q[i], filing_dates[i], accepted_dates[i])
            + tuple(col_list[i] for col_list in factor_lists)
            for i, (tic, dt_str) in enumerate(ordered_keys)
        ]

        # Build parameterized SQL once outside the loop
        cols_sql = ", ".join(factor_cols)
        placeholders_sql = ", ".join(["?"] * len(factor_cols))
        insert_sql = (
            f"INSERT OR REPLACE INTO fundamental_data "
            f"(ticker, datadate, gsector, adj_close_q, filing_date, accepted_date, {cols_sql}) "
            f"VALUES (?, ?, ?, ?, ?, ?, {placeholders_sql})"
        )

        with self._connect() as conn:
            conn.executemany(insert_sql, rows)
            conn.commit()

        rows_affected = len(rows)
        logger.info(f"Saved {rows_affected} fundamental records to database")
        return rows_affected

    def get_fundamental_data(
        self,
        tickers: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load fundamental data from database (deduplicated & chunked for large ticker lists).

        Args:
            tickers: Optional list/Series/DataFrame of ticker symbols (all if None)
            start_date: Optional start date filter
            end_date: Optional end date filter

        Returns:
            DataFrame with fundamental columns
        """
        base_conditions: List[str] = []
        base_params: List[Any] = []

        if start_date:
            base_conditions.append("datadate >= ?")
            base_params.append(start_date)
        if end_date:
            base_conditions.append("datadate <= ?")
            base_params.append(end_date)
        if start_date and end_date and start_date > end_date:
            return pd.DataFrame()

        tickers_list: Optional[List[str]] = None
        if tickers is not None:
            if isinstance(tickers, pd.Series):
                tickers_list = _dedup_preserve_order(tickers.tolist())
            elif isinstance(tickers, pd.DataFrame):
                tickers_list = (
                    _dedup_preserve_order(tickers["tickers"].tolist())
                    if "tickers" in tickers.columns
                    else []
                )
            else:
                tickers_list = _dedup_preserve_order(tickers)
            if not tickers_list:
                return pd.DataFrame()

        if tickers_list is not None and len(tickers_list) > _SQLITE_IN_CHUNK_SIZE:
            tickers_list = sorted(tickers_list)

        frames: List[pd.DataFrame] = []
        with self._connect() as conn:
            if tickers_list is None:
                where = f"WHERE {' AND '.join(base_conditions)}" if base_conditions else ""
                query = f"SELECT * FROM fundamental_data {where} ORDER BY ticker, datadate"
                df = pd.read_sql_query(query, conn, params=base_params)
                if not df.empty:
                    frames.append(df)
            else:
                for chunk in _iter_chunks(tickers_list):
                    placeholders = ",".join("?" * len(chunk))
                    conditions = [f"ticker IN ({placeholders})"] + base_conditions
                    query = (
                        f"SELECT * FROM fundamental_data "
                        f"WHERE {' AND '.join(conditions)} "
                        f"ORDER BY ticker, datadate"
                    )
                    part = pd.read_sql_query(query, conn, params=chunk + base_params)
                    if not part.empty:
                        frames.append(part)

        if not frames:
            return pd.DataFrame()

        df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
        df = df.rename(columns={"ticker": "tic"})
        df["gvkey"] = df["tic"]
        return df

    def get_raw_payload_latest_date(
        self,
        ticker: str,
        payload: str,
        source: str = "FMP",
    ) -> Optional[str]:
        """Return the latest available date for a given (source, payload, ticker)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT date FROM raw_payloads
                WHERE source = ? AND payload = ? AND ticker = ?
                ORDER BY date DESC LIMIT 1
                """,
                (source, payload, ticker),
            ).fetchone()
            return row[0] if row else None


# Global data store instance
_data_store: Optional[DataStore] = None
_data_store_config: Dict[str, str] = {}


def get_data_store(base_dir: Optional[str] = None) -> DataStore:
    """
    Get global data store instance.

    Args:
        base_dir: Base directory for data storage. If None, uses config.data.base_dir

    Returns:
        DataStore instance
    """
    global _data_store, _data_store_config

    if base_dir is None:
        try:
            from src.config.settings import get_config

            config = get_config()
            base_dir = config.data.base_dir
        except Exception as e:
            logger.warning(f"Failed to load config, using default 'data': {e}")
            base_dir = "data"

    resolved_base_dir = Path(base_dir)
    if not resolved_base_dir.is_absolute():
        resolved_base_dir = _PROJECT_ROOT / resolved_base_dir

    current_config = {"base_dir": str(resolved_base_dir)}
    if _data_store is None or _data_store_config != current_config:
        _data_store = DataStore(str(resolved_base_dir))
        _data_store_config = current_config

    return _data_store


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    store = get_data_store()
    stats = store.get_storage_stats()
    print(f"Database path: {stats['database_path']}")
    print(f"Records - price: {stats['price_records']}")
