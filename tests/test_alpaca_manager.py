"""Offline regression tests for AlpacaManager account valuation and rebalancing."""

import math
from unittest.mock import patch

from src.trading.alpaca_manager import AlpacaAccount, AlpacaManager


def _make_manager(accounts=None):
    if accounts is None:
        accounts = [AlpacaAccount(name="default", api_key="key", api_secret="secret")]
    mgr = AlpacaManager(accounts)
    mgr._assets_loaded = True
    mgr._asset_cache = {
        "AAPL": {
            "symbol": "AAPL",
            "tradable": True,
            "status": "active",
            "fractionable": True,
        },
        "MSFT": {
            "symbol": "MSFT",
            "tradable": True,
            "status": "active",
            "fractionable": True,
        },
        "BAD": {
            "symbol": "BAD",
            "tradable": True,
            "status": "active",
            "fractionable": True,
        },
    }
    return mgr


def test_get_portfolio_value_falls_back_to_equity_and_handles_invalid_values():
    mgr = _make_manager()

    cases = [
        ({"portfolio_value": "95000.5", "equity": "95000.5"}, 95000.5),
        ({"equity": "100000"}, 100000.0),
        ({"portfolio_value": None, "equity": "100000.25"}, 100000.25),
        ({"portfolio_value": "", "equity": "85000"}, 85000.0),
        ({}, 0.0),
        ({"portfolio_value": None, "equity": None}, 0.0),
        ({"portfolio_value": "", "equity": ""}, 0.0),
        ({"portfolio_value": "nan", "equity": "nan"}, 0.0),
        ({"portfolio_value": "inf"}, 0.0),
    ]

    for payload, expected in cases:
        with patch.object(mgr, "get_account_info", return_value=payload):
            assert mgr.get_portfolio_value() == expected


def test_rebalance_sanitizes_non_finite_weights():
    mgr = _make_manager()

    with (
        patch.object(mgr, "_is_market_open", return_value=True),
        patch.object(mgr, "get_positions", return_value=[]),
        patch.object(mgr, "get_portfolio_value", return_value=100000.0),
        patch.object(mgr, "get_account_info", return_value={"buying_power": "100000"}),
        patch.object(mgr, "_get_latest_price", return_value=100.0),
    ):
        plan_nan = mgr.execute_portfolio_rebalance(
            {"AAPL": 0.8, "MSFT": 0.8, "BAD": float("nan")},
            dry_run=True,
        )
        assert math.isclose(plan_nan["target_weights"]["AAPL"], 0.5, rel_tol=1e-9)
        assert math.isclose(plan_nan["target_weights"]["MSFT"], 0.5, rel_tol=1e-9)
        assert plan_nan["target_weights"]["BAD"] == 0.0

        plan_inf = mgr.execute_portfolio_rebalance(
            {"AAPL": 0.5, "MSFT": 0.5, "BAD": float("inf")},
            dry_run=True,
        )
        assert math.isclose(plan_inf["target_weights"]["AAPL"], 0.5, rel_tol=1e-9)
        assert math.isclose(plan_inf["target_weights"]["MSFT"], 0.5, rel_tol=1e-9)
        assert plan_inf["target_weights"]["BAD"] == 0.0

        plan_neg_inf = mgr.execute_portfolio_rebalance(
            {"AAPL": 0.6, "MSFT": 0.6, "BAD": float("-inf")},
            dry_run=True,
        )
        assert math.isclose(plan_neg_inf["target_weights"]["AAPL"], 0.5, rel_tol=1e-9)
        assert math.isclose(plan_neg_inf["target_weights"]["MSFT"], 0.5, rel_tol=1e-9)
        assert plan_neg_inf["target_weights"]["BAD"] == 0.0


def test_rebalance_sell_price_lookup_error_and_zero_price_fallback():
    mgr = _make_manager()
    positions = [
        {
            "symbol": "AAPL",
            "qty": "10",
            "qty_available": "10",
            "market_value": "1500",
            "avg_entry_price": "150.0",
        }
    ]

    with (
        patch.object(mgr, "_is_market_open", return_value=True),
        patch.object(mgr, "get_positions", return_value=positions),
        patch.object(mgr, "get_portfolio_value", return_value=100000.0),
        patch.object(mgr, "get_account_info", return_value={"buying_power": "100000"}),
        patch.object(
            mgr, "_get_latest_price", side_effect=RuntimeError("market data timeout")
        ),
    ):
        plan = mgr.execute_portfolio_rebalance({"AAPL": 0.0}, dry_run=True)

    sells = plan["orders_plan"]["sell"]
    assert len(sells) == 1
    assert sells[0]["symbol"] == "AAPL"
    assert sells[0]["side"] == "sell"
    assert math.isclose(sells[0]["quantity"], 10.0, rel_tol=1e-9)

    # Zero price with no avg_entry_price should fall back instead of raising ZeroDivisionError
    positions_no_avg = [
        {
            "symbol": "AAPL",
            "qty": "10",
            "qty_available": "10",
            "market_value": "1500",
        }
    ]
    with (
        patch.object(mgr, "_is_market_open", return_value=True),
        patch.object(mgr, "get_positions", return_value=positions_no_avg),
        patch.object(mgr, "get_portfolio_value", return_value=100000.0),
        patch.object(mgr, "get_account_info", return_value={"buying_power": "100000"}),
        patch.object(mgr, "_get_latest_price", return_value=0.0),
    ):
        plan_zero = mgr.execute_portfolio_rebalance({"AAPL": 0.0}, dry_run=True)

    sells_zero = plan_zero["orders_plan"]["sell"]
    assert len(sells_zero) == 1
    assert math.isclose(sells_zero[0]["quantity"], 10.0, rel_tol=1e-9)


def test_rebalance_multi_account_forwards_account_name_without_current_account():
    acc1 = AlpacaAccount(name="paper1", api_key="k1", api_secret="s1")
    acc2 = AlpacaAccount(name="paper2", api_key="k2", api_secret="s2")
    mgr = AlpacaManager([acc1, acc2])
    assert mgr.current_account is None

    seen_accounts = []

    def fake_api_request(method, path, account=None, json_body=None, params=None, timeout=30):
        resolved = mgr._get_account() if account is None else account
        seen_accounts.append((path, resolved.name))
        if path == "/v2/clock":
            return {"is_open": True}
        if path == "/v2/assets":
            return [
                {
                    "symbol": "AAPL",
                    "tradable": True,
                    "status": "active",
                    "fractionable": True,
                }
            ]
        if path == "/v2/positions":
            return []
        if path == "/v2/account":
            return {"portfolio_value": "50000", "buying_power": "50000"}
        return {}

    with (
        patch.object(mgr, "_api_request", side_effect=fake_api_request),
        patch.object(mgr, "_get_latest_price", return_value=100.0),
    ):
        plan = mgr.execute_portfolio_rebalance(
            {"AAPL": 0.5},
            account_name="paper1",
            dry_run=True,
        )

    assert plan["market_open"] is True
    assert math.isclose(plan["target_weights"]["AAPL"], 0.5, rel_tol=1e-9)
    buys = plan["orders_plan"]["buy"]
    assert len(buys) == 1
    assert buys[0]["symbol"] == "AAPL"
    assert math.isclose(buys[0]["quantity"], 250.0, rel_tol=1e-9)
    assert ("/v2/clock", "paper1") in seen_accounts
    assert ("/v2/assets", "paper1") in seen_accounts
