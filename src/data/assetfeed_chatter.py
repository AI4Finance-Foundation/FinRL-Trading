"""
Daily mention counts and sentiment index for US stocks from the AssetFeed API.

Reference: https://assetfeed.com/docs/market-data?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=FinRL-Trading (get_chart_data).
By default 7 days are requested. The data can be up to two days late, so the
last point may be the day before yesterday.
The API key is read from the ASSETFEED_API_KEY environment variable.
"""

import logging
import os
from typing import List, Optional, Tuple

import pandas as pd
import requests

logger = logging.getLogger(__name__)

CHART_DATA_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
ALLOWED_DAYS = (3, 7, 14, 30, 90, 180, 365)


def fetch_daily_series(
    ticker: str,
    kind: str,
    days: int = 7,
    api_key: Optional[str] = None,
    session=None,
) -> pd.Series:
    """
    Fetch one value per UTC day for a stock.

    Args:
        ticker: US stock ticker, e.g. "AAPL"
        kind: "mentions" (daily mentions) or "index" (sentiment, 0 to 100)
        days: history window
        api_key: defaults to the ASSETFEED_API_KEY environment variable
        session: object with a requests-like get(), used by the tests

    Returns:
        Series indexed by date. Missing values stay NaN. The series is empty
        when the API has no data for the ticker.
    """
    if days not in ALLOWED_DAYS:
        raise ValueError(f"days must be one of {ALLOWED_DAYS}, got {days}")
    api_key = api_key or os.getenv("ASSETFEED_API_KEY")
    if not api_key:
        raise RuntimeError("Set the ASSETFEED_API_KEY environment variable")

    response = (session or requests).get(
        CHART_DATA_URL,
        params={"class": "stock", "identifier": ticker, "kind": kind, "days": days},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30,
    )
    if response.status_code == 422:
        logger.warning("AssetFeed has no %s data for %s", kind, ticker)
        return pd.Series(dtype=float, name=ticker)
    if response.status_code != 200:
        try:
            error = response.json()["error"]
            detail = f"{error['code']}: {error['message']}"
        except (ValueError, KeyError, TypeError):
            detail = "no error details"
        raise RuntimeError(f"AssetFeed returned {response.status_code} ({detail})")

    rows = response.json()["data"]["series"]
    return pd.Series(
        [row["value"] for row in rows],
        index=pd.to_datetime([row["date"] for row in rows]),
        dtype=float,
        name=ticker,
    )


def fetch_chatter(
    tickers: List[str],
    days: int = 7,
    api_key: Optional[str] = None,
    session=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch mentions and sentiment index for several stocks.

    Makes two API requests per ticker. Tickers without data are left out.

    Returns:
        (mentions, index), both with dates as rows and tickers as columns
    """
    mentions, index = {}, {}
    for ticker in tickers:
        counts = fetch_daily_series(ticker, "mentions", days, api_key, session)
        if counts.empty:
            continue
        scores = fetch_daily_series(ticker, "index", days, api_key, session)
        if scores.empty:
            continue
        mentions[ticker] = counts
        index[ticker] = scores
    return pd.DataFrame(mentions).sort_index(), pd.DataFrame(index).sort_index()
