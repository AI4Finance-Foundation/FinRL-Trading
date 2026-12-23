"""Tests for the chatter overlay. No network and no real API key."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.assetfeed_chatter import fetch_chatter, fetch_daily_series
from src.strategies.chatter_overlay import ChatterOverlay, ChatterOverlayConfig

# What a week of data looks like: 7 points, the last one two days old.
TODAY = pd.Timestamp("2026-12-23")
DATES = pd.date_range(end=TODAY - pd.Timedelta(days=2), periods=7, freq="D")
SPIKE = DATES[4]  # a Saturday, with four days before it
DELAY = pd.Timedelta(days=2)
WEIGHT_DAYS = pd.date_range(DATES[0], TODAY, freq="D")


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class FakeSession:
    """Answers get_chart_data the way the API reference shows it."""

    def __init__(self, series=None, errors=None):
        self.series = series or {}
        self.errors = errors or {}
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers))
        key = (params["identifier"], params["kind"])
        if key in self.errors:
            status, code = self.errors[key]
            return FakeResponse(
                status,
                {"success": False, "error": {"code": code, "message": "nope"}},
            )
        values = self.series.get(key, [])
        return FakeResponse(
            200,
            {
                "success": True,
                "data": {"series": [{"date": d, "value": v} for d, v in values]},
                "meta": None,
            },
        )


def chatter(mentions_on_spike=500, index_on_spike=20, spike=SPIKE):
    mentions = pd.DataFrame({"AAA": 100.0, "BBB": 100.0}, index=DATES)
    index = pd.DataFrame({"AAA": 55.0, "BBB": 55.0}, index=DATES)
    mentions.loc[spike, "AAA"] = mentions_on_spike
    index.loc[spike, "AAA"] = index_on_spike
    return mentions, index


def run_overlay(mentions, index, **config):
    weights = pd.DataFrame({"AAA": 0.5, "BBB": 0.5}, index=WEIGHT_DAYS)
    overlay = ChatterOverlay(ChatterOverlayConfig(**config))
    return overlay.generate_weights(
        {"weights": weights, "mentions": mentions, "index": index}
    )


def test_sour_spike_trims_one_row_two_days_later_and_moves_it_to_cash():
    result = run_overlay(*chatter())
    weights = result.weights

    row = SPIKE + DELAY
    assert weights.loc[row].to_dict() == {"AAA": 0.25, "BBB": 0.5, "_CASH": 0.25}
    # Nothing earlier: the numbers for a day arrive up to two days late.
    others = weights.drop(index=row)
    assert (others["AAA"] == 0.5).all()
    assert (others["_CASH"] == 0.0).all()
    assert result.metadata["trimmed"] == [(row, "AAA")]


def test_last_point_two_days_old_still_counts_today():
    result = run_overlay(*chatter(spike=DATES[-1]))
    assert result.metadata["trimmed"] == [(TODAY, "AAA")]


@pytest.mark.parametrize(
    "mentions_on_spike, index_on_spike",
    [(500, 70), (150, 20), (500, np.nan), (np.nan, 20)],
    ids=["spike but not sour", "sour but no spike", "no index", "no mentions"],
)
def test_no_trim_without_both_conditions(mentions_on_spike, index_on_spike):
    result = run_overlay(*chatter(mentions_on_spike, index_on_spike))
    assert result.metadata["trimmed"] == []


def test_quiet_names_are_ignored_below_min_mentions():
    result = run_overlay(*chatter(), min_mentions=1000)
    assert result.metadata["trimmed"] == []


def test_no_trim_until_there_is_enough_history():
    mentions, index = chatter(spike=DATES[2])  # only two days before it
    result = run_overlay(mentions, index)
    assert result.metadata["trimmed"] == []


@pytest.mark.parametrize(
    "wednesday, expected", [(520, 0), (900, 1)], ids=["ordinary", "real spike"]
)
def test_quiet_weekend_does_not_turn_a_weekday_into_a_spike(wednesday, expected):
    days = pd.date_range("2026-10-03", periods=5, freq="D")
    assert days[0].day_name() == "Saturday"
    mentions = pd.DataFrame({"AAA": [100, 90, 400, 380, wednesday]}, index=days)
    index = pd.DataFrame({"AAA": [55, 55, 55, 55, 20]}, index=days)

    flags = ChatterOverlay().sour_spikes(mentions, index)

    assert flags["AAA"].sum() == expected


def test_target_date_returns_that_single_row():
    mentions, index = chatter()
    weights = pd.DataFrame({"AAA": 0.5, "BBB": 0.5}, index=WEIGHT_DAYS)
    result = ChatterOverlay().generate_weights(
        {"weights": weights, "mentions": mentions, "index": index},
        target_date=str((SPIKE + DELAY).date()),
    )
    assert list(result.weights["AAA"]) == [0.25]


def test_weekend_spike_reaches_monday():
    mentions, index = chatter()
    assert SPIKE.day_name() == "Saturday"
    trading_days = pd.bdate_range(DATES[0], TODAY)
    weights = pd.DataFrame({"AAA": 0.5, "BBB": 0.5}, index=trading_days)

    result = ChatterOverlay().generate_weights(
        {"weights": weights, "mentions": mentions, "index": index}
    )

    monday = SPIKE + DELAY
    assert monday.day_name() == "Monday"
    assert result.metadata["trimmed"] == [(monday, "AAA")]


def test_existing_cash_is_kept():
    mentions, index = chatter()
    weights = pd.DataFrame({"AAA": 0.5, "BBB": 0.3, "_CASH": 0.2}, index=WEIGHT_DAYS)

    result = ChatterOverlay().generate_weights(
        {"weights": weights, "mentions": mentions, "index": index}
    )

    row = result.weights.loc[SPIKE + DELAY]
    assert row["_CASH"] == pytest.approx(0.45)
    assert row.sum() == pytest.approx(1.0)


def test_fetch_daily_series_sends_the_documented_request(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    session = FakeSession(
        {("AAPL", "mentions"): [("2026-12-20", 12), ("2026-12-21", None)]}
    )

    series = fetch_daily_series("AAPL", "mentions", session=session)

    url, params, headers = session.calls[0]
    assert url == "https://api.assetfeed.com/api/v2/get_chart_data"
    assert params == {
        "class": "stock",
        "identifier": "AAPL",
        "kind": "mentions",
        "days": 7,
    }
    assert headers == {"Authorization": "Bearer test-key"}
    assert series.loc["2026-12-20"] == 12
    assert np.isnan(series.loc["2026-12-21"])


def test_fetch_needs_a_key(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ASSETFEED_API_KEY"):
        fetch_daily_series("AAPL", "mentions", session=FakeSession())


def test_fetch_rejects_unsupported_window():
    with pytest.raises(ValueError, match="days"):
        fetch_daily_series("AAPL", "mentions", days=45, session=FakeSession())


def test_ticker_without_data_is_skipped():
    session = FakeSession(
        {
            ("AAA", "mentions"): [("2026-12-21", 5)],
            ("AAA", "index"): [("2026-12-21", 50)],
        },
        errors={("BBB", "mentions"): (422, "validation_error")},
    )

    mentions, index = fetch_chatter(["AAA", "BBB"], api_key="k", session=session)

    assert list(mentions.columns) == ["AAA"]
    assert list(index.columns) == ["AAA"]


def test_api_errors_are_raised_with_their_code():
    session = FakeSession(errors={("AAA", "mentions"): (500, "server_error")})
    with pytest.raises(RuntimeError, match="server_error"):
        fetch_chatter(["AAA"], api_key="k", session=session)


def load_example():
    path = Path(__file__).parents[1] / "examples" / "chatter_overlay_example.py"
    spec = importlib.util.spec_from_file_location("chatter_overlay_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_runs_both_backtests_and_trimmed_part_stays_in_cash():
    """Real BacktestEngine; prices and API answers are made up."""
    example = load_example()
    mentions, index = chatter()
    # AAA falls 10% after the trimmed day, BBB stays flat.
    prices = pd.DataFrame({"AAA": 100.0, "BBB": 100.0}, index=WEIGHT_DAYS)
    prices.loc[SPIKE + DELAY + pd.Timedelta(days=1) :, "AAA"] = 90.0

    plain, trimmed, result = example.compare(
        prices, mentions, index, transaction_cost=0.0
    )

    assert result.metadata["trimmed"] == [(SPIKE + DELAY, "AAA")]
    assert plain.metrics["total_return"] == pytest.approx(-0.05, abs=0.002)
    # Half as much AAA, nothing added to BBB.
    assert trimmed.metrics["total_return"] == pytest.approx(-0.025, abs=0.002)


def test_example_shows_weights_for_today_from_a_week_of_api_answers():
    example = load_example()
    mentions, index = chatter(spike=DATES[-1])

    def rows(frame, ticker):
        return [(str(d.date()), v) for d, v in frame[ticker].items()]

    session = FakeSession(
        {
            (ticker, kind): rows(frame, ticker)
            for kind, frame in (("mentions", mentions), ("index", index))
            for ticker in ("AAA", "BBB")
        }
    )
    fetched = fetch_chatter(["AAA", "BBB"], api_key="k", session=session)
    trading_days = pd.bdate_range(DATES[0], TODAY - pd.Timedelta(days=1))

    today = example.weights_for(TODAY, trading_days, *fetched)

    assert {call[1]["days"] for call in session.calls} == {7}
    assert today.to_dict() == {"AAA": 0.25, "BBB": 0.5, "_CASH": 0.25}
