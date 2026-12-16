import pandas as pd
import pytest

from signalforge.execution import (
    AlpacaPaperBroker,
    DryRunBroker,
    SafetyError,
    plan_orders,
)


def plan(sig, capital, **kw):
    kw.setdefault("max_order_frac", 0.5)  # the test weights are chunky on purpose
    return plan_orders(sig, capital, **kw)


def _signals():
    return pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "weight": [0.3, -0.2, 0.0],
            "price": [100.0, 50.0, 10.0],
        }
    )


def test_plan_sizes_and_rounds_buys_down():
    o = plan(_signals(), capital=10_000).set_index("ticker")
    assert o.loc["AAA", "side"] == "buy" and o.loc["AAA", "qty"] == 30
    assert o.loc["BBB", "side"] == "sell" and o.loc["BBB", "qty"] == 40
    assert "CCC" not in o.index  # zero target, nothing held


def test_plan_trades_only_the_difference_and_closes_dropped_names():
    o = plan(_signals(), capital=10_000, current_shares={"AAA": 30, "ZZZ": 5}).set_index("ticker")
    assert "AAA" not in o.index  # already at target
    assert o.loc["ZZZ", "side"] == "sell" and o.loc["ZZZ", "qty"] == 5


def test_lot_size_and_fractional():
    s = _signals()
    lot = plan(s, capital=10_000, lot_size=25).set_index("ticker")
    assert lot.loc["AAA", "qty"] == 25
    frac = plan(s, capital=1_000, fractional=True).set_index("ticker")
    assert frac.loc["AAA", "qty"] == pytest.approx(3.0)


def test_safety_caps():
    big = pd.DataFrame({"ticker": ["A"], "weight": [0.9], "price": [10.0]})
    with pytest.raises(SafetyError):
        plan_orders(big, capital=1_000)  # single order is 90% of capital
    lev = pd.DataFrame({"ticker": list("ABCD"), "weight": [0.5] * 4, "price": [10.0] * 4})
    with pytest.raises(SafetyError):
        plan_orders(lev, capital=1_000)  # 2x gross


def test_bad_inputs():
    with pytest.raises(ValueError):
        plan_orders(pd.DataFrame({"ticker": ["A"]}), capital=100)
    with pytest.raises(ValueError):
        plan_orders(_signals(), capital=0)


def test_broker_refuses_non_paper_host():
    for url in ("https://api.alpaca.markets", "https://paper-api.alpaca.markets.evil.com"):
        with pytest.raises(ValueError):
            AlpacaPaperBroker("k", "s", base_url=url, session=object())


def test_broker_needs_keys(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET_KEY", raising=False)
    with pytest.raises(ValueError):
        AlpacaPaperBroker(session=object())


class _Resp:
    def __init__(self, code, payload):
        self.status_code, self._p, self.content = code, payload, b"x"

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _FakeSession:
    def __init__(self, fail_for=None, boom_for=None):
        self.calls, self.fail_for, self.boom_for = [], fail_for, boom_for

    def request(self, method, url, headers=None, json=None, timeout=None):
        self.calls.append((method, url, headers, json))
        if json and json["symbol"] == self.boom_for:
            raise TimeoutError("slow")
        if json and json["symbol"] == self.fail_for:
            return _Resp(403, {"message": "insufficient buying power"})
        if method == "GET" and url.endswith("/v2/positions"):
            return _Resp(
                200,
                [
                    {"symbol": "AAA", "qty": "5", "side": "long"},
                    {"symbol": "BBB", "qty": "3", "side": "short"},
                ],
            )
        return _Resp(200, {"id": "abc", "status": "accepted"})


def test_submit_formats_orders_and_captures_errors():
    sess = _FakeSession(fail_for="BBB")
    b = AlpacaPaperBroker("k", "s", session=sess)
    orders = plan(_signals(), capital=10_000)
    res = {r["symbol"]: r for r in b.submit(orders, tag="t")}
    assert res["AAA"]["status"] == "accepted" and res["BBB"]["status"] == "rejected"
    assert "buying power" in res["BBB"]["detail"]
    method, url, headers, body = sess.calls[0]
    assert method == "POST" and url == "https://paper-api.alpaca.markets/v2/orders"
    assert headers["APCA-API-KEY-ID"] == "k"
    assert body["qty"] == "30" and body["type"] == "market" and body["time_in_force"] == "day"
    assert body["client_order_id"] == "sf-t-AAA-buy"


def test_submit_never_retries_on_exception():
    sess = _FakeSession(boom_for="AAA")
    b = AlpacaPaperBroker("k", "s", session=sess)
    res = b.submit(plan(_signals(), capital=10_000))
    assert res[0]["status"] == "unknown" and "Do not resend" in res[0]["detail"]
    assert sum(1 for c in sess.calls if c[3] and c[3]["symbol"] == "AAA") == 1


def test_positions_signed():
    b = AlpacaPaperBroker("k", "s", session=_FakeSession())
    assert b.positions() == {"AAA": 5.0, "BBB": -3.0}


def test_dry_run_sends_nothing():
    res = DryRunBroker().submit(plan(_signals(), capital=10_000))
    assert {r["status"] for r in res} == {"dry-run"}
