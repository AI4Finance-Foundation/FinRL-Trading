"""
Chatter overlay: trim a stock for a day when many more people than usual are
talking about it and the tone is sour. It works on a week of daily data.

It takes the weights of any strategy (dates as rows, tickers as columns) and
returns adjusted weights. It only reduces long positions. An example of a risk
overlay, not a trading signal.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from src.strategies.base_strategy import BaseStrategy, StrategyConfig, StrategyResult

MAX_GAP_DAYS = 4  # most days one row looks at when there is a gap before it


@dataclass
class ChatterOverlayConfig(StrategyConfig):
    name: str = "ChatterOverlay"
    lookback: int = 30  # days in the "usual" mention level (median)
    min_history: int = 4  # days needed before anything is trimmed
    data_delay_days: int = 2  # how old the newest usable day is
    spike_ratio: float = 2.0  # spike: mentions >= ratio * usual level
    min_mentions: float = 20  # ignore spikes on very quiet names
    sour_below: float = 40  # sentiment index (0-100) below this is sour
    trim: float = 0.5  # share of the weight to remove
    cash_column: str = "_CASH"  # receives the removed weight


class ChatterOverlay(BaseStrategy):
    """Risk overlay on top of another strategy's weights."""

    def __init__(self, config: Optional[ChatterOverlayConfig] = None):
        super().__init__(config or ChatterOverlayConfig())

    def sour_spikes(self, mentions: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
        """Boolean frame: was day d both a mention spike and sour?"""
        mentions = mentions.sort_index().asfreq("D")
        index = index.reindex(index=mentions.index, columns=mentions.columns)
        usual = (
            mentions.shift(1)
            .rolling(self.config.lookback, min_periods=self.config.min_history)
            .median()
        )
        # Stocks are mentioned far less at weekends, which would pull a short
        # median down, so a weekday also has to stand out from other weekdays.
        weekdays = mentions[mentions.index.dayofweek < 5]
        weekday_usual = (
            weekdays.shift(1)
            .rolling(self.config.lookback, min_periods=1)
            .median()
            .reindex(mentions.index)
        )
        usual = usual.mask(weekday_usual > usual, weekday_usual)
        spike = (mentions >= self.config.spike_ratio * usual) & (
            mentions >= self.config.min_mentions
        )
        return spike & (index < self.config.sour_below)

    def generate_weights(
        self, data: Dict[str, pd.DataFrame], target_date: Optional[str] = None
    ) -> StrategyResult:
        """
        Args:
            data: "weights" (dates x tickers), "mentions" and "index"
                  (days x tickers), as returned by fetch_chatter
            target_date: return only the last weights row up to this date

        The data arrives late, so a row dated d uses nothing newer than day
        d-2, in a backtest as well. After a gap (a weekend) the row also looks
        at the days it skipped, so a Saturday spike still counts on Monday.
        Missing data means no trim.
        """
        weights = data["weights"].sort_index()
        spikes = self.sour_spikes(data["mentions"], data["index"]).reindex(
            columns=weights.columns, fill_value=False
        )

        one_day = pd.Timedelta(days=1)
        delay = self.config.data_delay_days * one_day
        previous = [None, *weights.index[:-1]]
        rows = []
        for date, before in zip(weights.index, previous):
            end = date - delay
            start = end
            if before is not None:
                earliest = end - (MAX_GAP_DAYS - 1) * one_day
                start = max(before - delay + one_day, earliest)
            rows.append(spikes.loc[start:end].any())
        flags = pd.DataFrame(rows, index=weights.index, columns=weights.columns)
        flags = flags.astype(bool) & (weights > 0)
        if target_date is not None:
            flags = flags.loc[: pd.Timestamp(target_date)].tail(1)
            weights = weights.loc[flags.index]

        removed = weights.where(flags, 0.0) * self.config.trim
        adjusted = weights - removed
        cash = self.config.cash_column
        adjusted[cash] = adjusted.get(cash, 0.0) + removed.sum(axis=1)

        trimmed = [
            (date, ticker)
            for date, row in flags.iterrows()
            for ticker in row.index[row]
        ]
        return StrategyResult(
            strategy_name=self.config.name,
            weights=adjusted,
            metadata={"trimmed": trimmed},
        )
