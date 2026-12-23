"""
Chatter overlay on an equal-weight portfolio: today's weights and a tiny check.

    export ASSETFEED_API_KEY=...
    python examples/chatter_overlay_example.py --tickers AAPL MSFT NVDA TSLA

Mentions and sentiment come from AssetFeed, daily closes from Yahoo Finance.
By default it uses 7 days, and the newest point can be two days old. The
backtest then covers only a few trading days: read it as a check that the
overlay works, not as evidence that it helps.

BacktestEngine scales every weights row to 100%, so the trimmed part is kept in
a flat "_CASH" column. Moves in and out of it pay the same transaction cost as
a stock, which counts against the overlay.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.backtest_engine import BacktestConfig, BacktestEngine  # noqa: E402
from src.data.assetfeed_chatter import ALLOWED_DAYS, fetch_chatter  # noqa: E402
from src.strategies.chatter_overlay import ChatterOverlay  # noqa: E402


def compare(prices, mentions, index, transaction_cost=0.001):
    """
    Backtest equal weight with and without the overlay.

    Args:
        prices: daily closes, dates as rows and tickers as columns
        mentions, index: frames from fetch_chatter

    Returns:
        (plain backtest, overlay backtest, overlay StrategyResult)
    """
    prices = prices.dropna()
    weights = pd.DataFrame(
        1.0 / prices.shape[1], index=prices.index, columns=prices.columns
    )
    overlay = ChatterOverlay()
    result = overlay.generate_weights(
        {"weights": weights, "mentions": mentions, "index": index}
    )
    cash = overlay.config.cash_column

    engine = BacktestEngine(
        BacktestConfig(
            start_date=str(prices.index[0].date()),
            end_date=str(prices.index[-1].date()),
            transaction_cost=transaction_cost,
            benchmark_tickers=[],
        )
    )
    with_cash = prices.assign(**{cash: 1.0})
    plain = engine.run_backtest(
        "Equal weight", with_cash, weights.assign(**{cash: 0.0})
    )
    trimmed = engine.run_backtest("With chatter overlay", with_cash, result.weights)
    return plain, trimmed, result


def weights_for(today, trading_days, mentions, index):
    """Equal weights for `today` after the overlay, as a Series."""
    days = trading_days.union([today])
    tickers = list(mentions.columns)
    weights = pd.DataFrame(1.0 / len(tickers), index=days, columns=tickers)
    result = ChatterOverlay().generate_weights(
        {"weights": weights, "mentions": mentions, "index": index},
        target_date=str(today.date()),
    )
    return result.weights.iloc[-1]


def fetch_closes(tickers, start, end):
    import yfinance as yf

    data = yf.download(
        tickers,
        start=start,
        end=end + pd.Timedelta(days=1),
        auto_adjust=True,
        progress=False,
    )
    closes = data["Close"]
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    return closes.dropna(axis=1, how="all")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument(
        "--tickers", nargs="+", default=["AAPL", "MSFT", "NVDA", "TSLA"]
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        choices=[d for d in ALLOWED_DAYS if d >= 7],
        help="history window in days (default: 7)",
    )
    args = parser.parse_args()

    mentions, index = fetch_chatter(args.tickers, days=args.days)
    if mentions.empty:
        sys.exit("AssetFeed returned no data for these tickers")
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    prices = fetch_closes(list(mentions.columns), mentions.index[0], today)
    if prices.dropna().shape[0] < 2:
        sys.exit("Not enough price history for these tickers")

    plain, trimmed, result = compare(prices, mentions, index)

    print(f"\nNewest AssetFeed day: {mentions.index[-1].date()}")
    print(f"Weights for {today.date()}:")
    for name, weight in weights_for(today, prices.index, mentions, index).items():
        print(f"  {name:8}{weight:8.1%}")

    print(f"\nTrimmed in the backtest: {len(result.metadata['trimmed'])} ticker-days")
    for date, ticker in result.metadata["trimmed"]:
        print(f"  {date.date()}  {ticker}")
    print(f"\n{'':24}{'total return':>14}{'max drawdown':>14}")
    for run in (plain, trimmed):
        print(
            f"{run.strategy_name:24}"
            f"{run.metrics['total_return']:>14.2%}"
            f"{run.metrics['max_drawdown']:>14.2%}"
        )


if __name__ == "__main__":
    main()
