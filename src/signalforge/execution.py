"""From target weights to orders, plus a paper-trading adapter.

Two layers:

* ``plan_orders`` is broker-agnostic. It turns target weights into share quantities (respecting
  lot sizes, fractional-share support and a minimum order size) and enforces hard safety caps.
  Its output is a plain table you can import into any broker's basket or CSV tool.
* ``AlpacaPaperBroker`` sends those orders to Alpaca's **paper** trading API. It refuses any
  other host by design, never retries an order automatically, and tags every order with a
  deterministic ``client_order_id`` so running the same plan twice on one day cannot
  double-submit.

Alpaca is a US broker. For other markets use the order table directly. Nothing here is investment
advice, and the Alpaca adapter has been exercised only against a fake HTTP session in the tests,
not against Alpaca's servers, so try it on a paper account first.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from urllib.parse import urlparse

import pandas as pd

PAPER_HOST = "paper-api.alpaca.markets"


class SafetyError(ValueError):
    """Raised when a plan breaks a hard safety cap."""


def plan_orders(
    signals: pd.DataFrame,
    capital: float,
    current_shares: dict[str, float] | None = None,
    lot_size: int = 1,
    fractional: bool = False,
    min_notional: float = 1.0,
    max_order_frac: float = 0.25,
    max_gross_frac: float = 1.5,
) -> pd.DataFrame:
    """Turn ``signals`` (columns ``ticker``, ``weight``, ``price``) into an order table.

    Quantities move the account from ``current_shares`` to ``weight * capital / price`` shares.
    Buys round *down* so a plan never spends more than the weights allow. Hard caps raise
    ``SafetyError``: no single order above ``max_order_frac`` of capital, and total target
    gross exposure no higher than ``max_gross_frac`` of capital.
    """
    need = {"ticker", "weight", "price"}
    if not need <= set(signals.columns):
        raise ValueError(f"signals needs columns {sorted(need)}; got {list(signals.columns)}")
    if capital <= 0:
        raise ValueError("capital must be positive")
    current = {k: float(v) for k, v in (current_shares or {}).items()}

    sig = signals.dropna(subset=["weight", "price"]).copy()
    sig = sig[sig["price"] > 0]
    gross = float(sig["weight"].abs().sum())
    if gross > max_gross_frac + 1e-9:
        raise SafetyError(f"Target gross exposure {gross:.2f}x exceeds the {max_gross_frac}x cap")

    # Names we hold but no longer want must be closed, even if absent from the signal table.
    held_only = [t for t in current if t not in set(sig["ticker"]) and abs(current[t]) > 0]
    price_lookup = dict(zip(sig["ticker"], sig["price"], strict=True))

    rows = []
    for _, r in sig.iterrows():
        target = r["weight"] * capital / r["price"]
        rows.append((r["ticker"], r["weight"], r["price"], target))
    for t in held_only:  # no price known: cannot size the exit, so flag it for the human
        rows.append((t, 0.0, price_lookup.get(t, float("nan")), 0.0))

    out = []
    for ticker, weight, price, target in rows:
        cur = current.get(ticker, 0.0)
        step = 1.0 if fractional else float(lot_size)
        delta = target - cur
        qty = (
            math.floor(abs(delta) / step) * step
            if not fractional
            else math.floor(abs(delta) * 1e4) / 1e4
        )
        if delta < 0 and abs(target) < 1e-12:
            qty = abs(cur)  # a full exit sells every share, whatever the rounding
        if qty <= 0 or (not math.isnan(price) and qty * price < min_notional):
            continue
        notional = qty * price if not math.isnan(price) else float("nan")
        if not math.isnan(notional) and notional > max_order_frac * capital + 1e-9:
            raise SafetyError(
                f"{ticker}: order notional {notional:,.0f} exceeds {max_order_frac:.0%} of capital"
            )
        out.append(
            {
                "ticker": ticker,
                "side": "buy" if delta > 0 else "sell",
                "qty": qty,
                "price": price,
                "notional": notional,
                "target_weight": weight,
                "current_shares": cur,
                "target_shares": target,
            }
        )
    cols = [
        "ticker",
        "side",
        "qty",
        "price",
        "notional",
        "target_weight",
        "current_shares",
        "target_shares",
    ]
    return pd.DataFrame(out, columns=cols)


def orders_from_signals_csv(path: str, **kwargs) -> pd.DataFrame:
    """Convenience for the CLI: read ``signals_latest.csv`` and plan orders."""
    return plan_orders(pd.read_csv(path), **kwargs)


@dataclass
class DryRunBroker:
    """Prints nothing and sends nothing; returns what *would* have been submitted."""

    def submit(self, orders: pd.DataFrame, tag: str = "") -> list[dict]:
        return [
            {"symbol": o.ticker, "side": o.side, "qty": o.qty, "status": "dry-run"}
            for o in orders.itertuples()
        ]


class AlpacaPaperBroker:
    """Minimal client for Alpaca's paper trading API (never the live API)."""

    def __init__(
        self,
        key: str | None = None,
        secret: str | None = None,
        base_url: str = f"https://{PAPER_HOST}",
        session=None,
        timeout: float = 15.0,
    ) -> None:
        if urlparse(base_url).hostname != PAPER_HOST:
            raise ValueError(f"Only the paper endpoint ({PAPER_HOST}) is allowed, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.key = key or os.environ.get("ALPACA_API_KEY_ID", "")
        self.secret = secret or os.environ.get("ALPACA_API_SECRET_KEY", "")
        if not (self.key and self.secret):
            raise ValueError(
                "Set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY (paper-trading keys) "
                "or pass key= and secret="
            )
        if session is None:  # pragma: no cover - needs the network
            try:
                import requests
            except ImportError as exc:
                raise ImportError(
                    "Install the broker extra: pip install 'signalforge[broker]'"
                ) from exc
            session = requests.Session()
        self.session = session
        self.timeout = timeout

    def _call(self, method: str, path: str, json: dict | None = None):
        resp = self.session.request(
            method,
            f"{self.base_url}{path}",
            headers={"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret},
            json=json,
            timeout=self.timeout,
        )
        return resp

    def account(self) -> dict:
        resp = self._call("GET", "/v2/account")
        resp.raise_for_status()
        return resp.json()

    def positions(self) -> dict[str, float]:
        """Signed share counts by symbol (shorts negative)."""
        resp = self._call("GET", "/v2/positions")
        resp.raise_for_status()
        out = {}
        for p in resp.json():
            qty = float(p["qty"])
            if str(p.get("side", "")).lower() == "short" and qty > 0:
                qty = -qty
            out[p["symbol"]] = qty
        return out

    def submit(self, orders: pd.DataFrame, tag: str | None = None) -> list[dict]:
        """Send market/day orders one by one. Never retries: a timeout leaves the order's fate
        unknown, so check the dashboard rather than resending."""
        tag = tag or pd.Timestamp.now(tz="UTC").strftime("%Y%m%d")
        results = []
        for o in orders.itertuples():
            body = {
                "symbol": o.ticker,
                "qty": f"{o.qty:.4f}".rstrip("0").rstrip("."),
                "side": o.side,
                "type": "market",
                "time_in_force": "gtc" if "/" in o.ticker else "day",
                "client_order_id": f"sf-{tag}-{o.ticker}-{o.side}"[:128],
            }
            try:
                resp = self._call("POST", "/v2/orders", json=body)
                ok = 200 <= resp.status_code < 300
                payload = resp.json() if resp.content else {}
                results.append(
                    {
                        "symbol": o.ticker,
                        "side": o.side,
                        "qty": o.qty,
                        "status": payload.get("status", "accepted") if ok else "rejected",
                        "http": resp.status_code,
                        "detail": "" if ok else str(payload.get("message", payload)),
                        "order_id": payload.get("id", ""),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - report, never retry
                results.append(
                    {
                        "symbol": o.ticker,
                        "side": o.side,
                        "qty": o.qty,
                        "status": "unknown",
                        "http": None,
                        "detail": f"{type(exc).__name__}: {exc}. Do not resend; check the account.",
                    }
                )
        return results
