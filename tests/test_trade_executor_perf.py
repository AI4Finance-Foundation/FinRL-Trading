"""Regression and API-amplification tests for TradeExecutor."""
from datetime import datetime
from types import SimpleNamespace
import math

import numpy as np
import pandas as pd
import pytest

from src.trading.alpaca_manager import OrderRequest, OrderResponse
from src.trading.trade_executor import ExecutionConfig, TradeExecutor


class _CountingAlpaca:
    """In-memory mock AlpacaManager tracking API call counts."""

    def __init__(self, portfolio_value=1_000_000.0, positions=None, quotes=None):
        self.accounts = {"default": SimpleNamespace(name="default")}
        self.portfolio_value = portfolio_value
        self.positions = list(positions) if positions is not None else []
        self.quotes = dict(quotes) if quotes is not None else {}
        self.default_price = 100.0
        self.reset_counters()

    def reset_counters(self):
        self.get_positions_calls = 0
        self.get_account_info_calls = 0
        self.get_portfolio_value_calls = 0
        self.quote_calls = 0
        self.placed_orders = []

    def set_account(self, account_name):
        self.current_account = account_name

    def _get_account(self, account_name=None):
        return self.accounts.get(account_name or "default")

    def get_account_info(self, account_name=None):
        self.get_account_info_calls += 1
        return {
            "equity": str(self.portfolio_value),
            "cash": str(self.portfolio_value * 0.5),
            "portfolio_value": str(self.portfolio_value),
        }

    def get_portfolio_value(self, account_name=None):
        self.get_portfolio_value_calls += 1
        return self.portfolio_value

    def get_positions(self, account_name=None):
        self.get_positions_calls += 1
        return self.positions

    def _api_request(self, method, endpoint, account=None, **kwargs):
        self.quote_calls += 1
        ticker = endpoint.split("/")[3]
        return self.quotes.get(ticker, {"askprice": self.default_price})

    def place_order(self, order, account_name=None):
        self.placed_orders.append(order)
        return OrderResponse(
            order_id=f"ord-{len(self.placed_orders)}",
            status="filled",
            symbol=order.symbol,
            quantity=order.quantity,
            filled_quantity=order.quantity,
            side=order.side,
            order_type=order.order_type,
            submitted_at=datetime.now(),
        )

    def wait_for_order_fill(self, order_id, timeout_seconds=300, account_name=None):
        return None


class _DummyStrategy:
    def __init__(self, weights_df):
        self.config = SimpleNamespace(name="dummy")
        self._weights_df = weights_df

    def generate_weights(self, data, target_date=None):
        return SimpleNamespace(
            strategy_name="dummy",
            weights=self._weights_df,
            metadata={},
        )


def test_weights_to_orders_single_positions_fetch_and_netting():
    """N symbols trigger exactly 1 get_positions call; duplicate gvkeys & ticker collisions net cleanly."""
    positions = [
        {"symbol": f"SYM{i:03d}", "market_value": "1000.0"}
        for i in range(50)
    ]
    positions.append({"symbol": "AAPL", "market_value": "60000.0"})
    alp = _CountingAlpaca(portfolio_value=1_000_000.0, positions=positions)
    executor = TradeExecutor(alp, ExecutionConfig(log_orders=False, risk_checks_enabled=False))

    # Duplicate gvkey ('001' -> 'AAPL' and 'AAPL' -> 'AAPL') plus 50 distinct symbols
    rows = [(f"SYM{i:03d}", 0.005) for i in range(50)]
    rows.append(("001", 0.08))
    rows.append(("AAPL", 0.04))
    # Opposing weights on an unheld symbol cancel to 0 -> no order
    rows.append(("CANCEL", 0.05))
    rows.append(("CANCEL", -0.05))
    # Opposing weights on a held symbol net to 0 -> single full sell exit
    positions.append({"symbol": "EXITME", "market_value": "10000.0"})
    alp.positions = positions
    rows.append(("EXITME", 0.05))
    rows.append(("EXITME", -0.05))

    df = pd.DataFrame(rows, columns=["gvkey", "weight"])
    orders = executor._weights_to_orders(df, "default")

    assert alp.get_positions_calls == 1
    # AAPL target = (0.08 + 0.04) * 1_000_000 = 120_000; current = 60_000 -> single BUY $60_000 (600 shares @ $100)
    aapl_orders = [o for o in orders if o.symbol == "AAPL"]
    assert len(aapl_orders) == 1
    assert aapl_orders[0].side == "buy"
    assert aapl_orders[0].quantity == pytest.approx(600.0)

    assert [o for o in orders if o.symbol == "CANCEL"] == []

    exit_orders = [o for o in orders if o.symbol == "EXITME"]
    assert len(exit_orders) == 1
    assert exit_orders[0].side == "sell"
    assert exit_orders[0].quantity == pytest.approx(100.0)


def test_invalid_portfolio_weights_and_prices_rejected():
    """Non-positive portfolio_value, non-finite/bool weights, and non-positive/NaN prices never emit orders."""
    # Non-positive portfolio values
    for bad_pv in (0.0, -50_000.0, float("nan"), float("inf")):
        alp = _CountingAlpaca(portfolio_value=bad_pv)
        ex = TradeExecutor(alp, ExecutionConfig(log_orders=False, risk_checks_enabled=False))
        df = pd.DataFrame({"gvkey": ["AAPL"], "weight": [0.1]})
        assert ex._weights_to_orders(df, "default") == []

    # Non-finite & boolean weights skipped while valid finite weight succeeds
    alp = _CountingAlpaca(portfolio_value=100_000.0)
    ex = TradeExecutor(alp, ExecutionConfig(log_orders=False, risk_checks_enabled=False))
    df = pd.DataFrame(
        {
            "gvkey": ["BAD_NAN", "BAD_INF", "BAD_BOOL", "GOOD"],
            "weight": [float("nan"), float("inf"), True, 0.1],
        }
    )
    orders = ex._weights_to_orders(df, "default")
    assert [o.symbol for o in orders] == ["GOOD"]
    assert orders[0].side == "buy"
    assert orders[0].quantity == pytest.approx(100.0)

    # Non-positive / non-finite prices skipped in both _weights_to_orders and _apply_risk_checks
    alp_q = _CountingAlpaca(
        portfolio_value=100_000.0,
        quotes={
            "ZERO": {"askprice": 0.0},
            "NEG": {"askprice": -25.0},
            "NAN": {"askprice": float("nan")},
            "INF": {"askprice": float("inf")},
            "NONE": {"askprice": None},
            "OK": {"askprice": 50.0},
        },
    )
    ex_q = TradeExecutor(alp_q, ExecutionConfig(log_orders=False, risk_checks_enabled=True))
    df_q = pd.DataFrame(
        {"gvkey": ["ZERO", "NEG", "NAN", "INF", "NONE", "OK"], "weight": [0.05] * 6}
    )
    orders_q = ex_q._weights_to_orders(df_q, "default")
    assert [o.symbol for o in orders_q] == ["OK"]

    # Direct _apply_risk_checks also rejects orders whose price is <= 0 or non-finite
    direct_orders = [
        OrderRequest("ZERO", 10.0, "buy"),
        OrderRequest("NEG", 10.0, "buy"),
        OrderRequest("NAN", 10.0, "buy"),
        OrderRequest("OK", 10.0, "buy"),
    ]
    alp_q.quote_calls = 0
    checked = ex_q._apply_risk_checks(direct_orders, "default")
    assert [o.symbol for o in checked] == ["OK"]
    assert alp_q.quote_calls == 4  # Exactly 1 quote per unique symbol (not 2x)


def test_execute_strategy_reuses_portfolio_snapshot_and_quotes():
    """execute_strategy avoids redundant position/account/quote calls across planning and risk checks."""
    positions = [{"symbol": f"S{i:03d}", "market_value": "500.0"} for i in range(40)]
    alp = _CountingAlpaca(portfolio_value=100_000.0, positions=positions)
    cfg = ExecutionConfig(
        max_order_value=100_000.0,
        max_portfolio_turnover=1.0,
        min_order_size=100.0,
        risk_checks_enabled=True,
        execution_timeout=0,
        log_orders=False,
    )
    ex = TradeExecutor(alp, cfg)
    weights_df = pd.DataFrame({"gvkey": [f"S{i:03d}" for i in range(40)], "weight": [0.02] * 40})
    strat = _DummyStrategy(weights_df)

    res = ex.execute_strategy(strat, {})
    assert len(res.orders_placed) == 40
    # portfolio_before + portfolio_after = 2 get_positions & 2 get_account_info calls (0 extra in planning/risk!)
    assert alp.get_positions_calls == 2
    assert alp.get_account_info_calls == 2
    assert alp.get_portfolio_value_calls == 0
    # Exactly 1 quote per traded symbol (down from 3: 1 in _weights_to_orders + 2 in _apply_risk_checks)
    assert alp.quote_calls == 40


def test_apply_risk_checks_zero_or_negative_turnover_limit():
    """Turnover scaling never emits zero or negative share quantities."""
    alp = _CountingAlpaca(portfolio_value=100_000.0)
    for max_turnover in (0.0, -0.5):
        ex = TradeExecutor(alp, ExecutionConfig(max_portfolio_turnover=max_turnover, log_orders=False))
        orders = [OrderRequest("AAPL", 50.0, "buy")]
        assert ex._apply_risk_checks(orders, "default") == []

    # Positive scaling keeps positive finite quantities
    ex_pos = TradeExecutor(
        alp,
        ExecutionConfig(max_order_value=100_000.0, max_portfolio_turnover=0.1, log_orders=False),
    )
    orders = [OrderRequest("AAPL", 200.0, "buy")]  # $20,000 = 20% turnover -> scaled by 0.5 to 100 shares
    scaled = ex_pos._apply_risk_checks(orders, "default")
    assert len(scaled) == 1
    assert scaled[0].quantity == pytest.approx(100.0)


def test_positions_map_handles_duplicate_symbol_rows_and_bad_market_values():
    """Duplicate broker position rows sum cleanly; malformed/NaN market_value entries are ignored."""
    positions = [
        {"symbol": "AAPL", "market_value": "10000.0"},
        {"symbol": "AAPL", "market_value": "5000.0"},
        {"symbol": "AAPL", "market_value": "nan"},
        {"symbol": "AAPL", "market_value": None},
        {"symbol": "", "market_value": "9999.0"},
    ]
    alp = _CountingAlpaca(portfolio_value=100_000.0, positions=positions)
    ex = TradeExecutor(alp, ExecutionConfig(log_orders=False, risk_checks_enabled=False))
    val = ex._get_current_position_value("AAPL", "default")
    assert val == pytest.approx(15000.0)
