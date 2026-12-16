"""Market presets: what changes when you move from one market to another.

A ``MarketSpec`` captures the handful of things that make a backtest market-specific:

* **annualisation**: trading days per year (252 for most exchanges, ~365 for crypto)
* **shorting**: many cash markets (e.g. Indian delivery equity, crypto spot) are long-only
* **costs**: spread, commission, and side-specific taxes (stamp duty, transaction taxes)
* **calendar**: business-day vs every-day bars, and the Yahoo Finance ticker suffix

IMPORTANT: the cost numbers below are rough, rounded defaults meant to be the right order of
magnitude, so that a strategy is not tested at an unrealistically cheap 0 bps. Taxes, fees and
borrow rates change and differ by broker, instrument and your account type. Check your own
broker's current schedule and override them:

    spec = get_market("india_equity")
    cfg = PipelineConfig(market=spec, cost_model=spec.cost_model(sell_tax_bps=12.0))

Add your own market with ``register_market(MarketSpec(...))``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from signalforge.costs import CostModel


@dataclass(frozen=True)
class MarketSpec:
    name: str
    description: str
    periods_per_year: int = 252
    freq: str = "B"  # pandas offset alias for the bar calendar: "B" weekdays, "D" every day
    can_short: bool = True
    currency: str = "USD"
    close_time: str = "16:00"  # local time the daily bar closes ("24:00" = end of calendar day)
    yahoo_suffix: str = ""  # appended to bare tickers when downloading from Yahoo
    known_suffixes: tuple[str, ...] = ()  # suffixes that mean "already qualified"
    costs: dict = field(default_factory=dict)  # CostModel keyword overrides

    def cost_model(self, **overrides) -> CostModel:
        kwargs = {**self.costs, "periods_per_year": self.periods_per_year, **overrides}
        return CostModel(**kwargs)

    def normalize_ticker(self, ticker: str) -> str:
        t = ticker.strip()
        if not t or t.startswith("^"):  # indices are passed through untouched
            return t
        t = t.upper()
        suffixes = self.known_suffixes or ((self.yahoo_suffix,) if self.yahoo_suffix else ())
        if self.yahoo_suffix and not any(t.endswith(s.upper()) for s in suffixes):
            t += self.yahoo_suffix
        return t


MARKETS: dict[str, MarketSpec] = {}


def register_market(spec: MarketSpec) -> MarketSpec:
    MARKETS[spec.name] = spec
    return spec


for _spec in (
    MarketSpec(
        name="generic",
        description="Neutral defaults: 252 bars/year, shorting allowed, mid-range costs",
        costs={"half_spread_bps": 2.0, "commission_bps": 1.0},
    ),
    MarketSpec(
        name="us_equity",
        description="US stocks and ETFs (NYSE/Nasdaq); shorting allowed",
        costs={
            "half_spread_bps": 1.5,
            "commission_bps": 0.0,
            "sell_tax_bps": 0.3,
            "borrow_bps_annual": 30.0,
        },
    ),
    MarketSpec(
        name="india_equity",
        close_time="15:30",
        description="Indian cash-market equity, delivery (NSE/BSE); long-only because "
        "delivery shorting is not available; securities transaction tax on the sell side, "
        "stamp duty on the buy side",
        periods_per_year=250,
        can_short=False,
        currency="INR",
        yahoo_suffix=".NS",
        known_suffixes=(".NS", ".BO"),
        costs={
            "half_spread_bps": 3.0,
            "commission_bps": 0.0,
            "buy_tax_bps": 1.9,
            "sell_tax_bps": 10.4,
        },
    ),
    MarketSpec(
        name="uk_equity",
        close_time="16:30",
        description="London-listed stocks (LSE); stamp duty reserve tax on purchases",
        periods_per_year=252,
        currency="GBP",
        yahoo_suffix=".L",
        known_suffixes=(".L",),
        costs={
            "half_spread_bps": 3.0,
            "commission_bps": 1.0,
            "buy_tax_bps": 50.0,
            "borrow_bps_annual": 50.0,
        },
    ),
    MarketSpec(
        name="hk_equity",
        close_time="16:00",
        description="Hong Kong stocks (HKEX); stamp duty on both sides",
        periods_per_year=247,
        currency="HKD",
        yahoo_suffix=".HK",
        known_suffixes=(".HK",),
        costs={
            "half_spread_bps": 4.0,
            "commission_bps": 2.0,
            "buy_tax_bps": 10.0,
            "sell_tax_bps": 10.0,
            "borrow_bps_annual": 100.0,
        },
    ),
    MarketSpec(
        name="jp_equity",
        close_time="15:30",
        description="Tokyo-listed stocks (TSE)",
        periods_per_year=245,
        currency="JPY",
        yahoo_suffix=".T",
        known_suffixes=(".T",),
        costs={"half_spread_bps": 3.0, "commission_bps": 1.0, "borrow_bps_annual": 100.0},
    ),
    MarketSpec(
        name="crypto_spot",
        close_time="24:00",
        description="Crypto spot; trades 24/7 so 365 bars/year; long-only; taker fees",
        periods_per_year=365,
        freq="D",
        can_short=False,
        currency="USD",
        yahoo_suffix="-USD",
        known_suffixes=("-USD", "-USDT", "-EUR", "-GBP", "-INR"),
        costs={"half_spread_bps": 5.0, "commission_bps": 10.0, "default_adv_usd": 20_000_000.0},
    ),
    MarketSpec(
        name="crypto_perp",
        close_time="24:00",
        description="Crypto perpetual futures; 24/7, shorting allowed, funding charged on shorts",
        periods_per_year=365,
        freq="D",
        currency="USD",
        yahoo_suffix="-USD",
        known_suffixes=("-USD", "-USDT", "-EUR", "-GBP", "-INR"),
        costs={
            "half_spread_bps": 3.0,
            "commission_bps": 5.0,
            "borrow_bps_annual": 1000.0,
            "default_adv_usd": 20_000_000.0,
        },
    ),
    MarketSpec(
        name="forex",
        close_time="17:00",
        description="Major FX pairs; ~260 weekdays/year; spread-dominated; swap on shorts",
        periods_per_year=260,
        currency="USD",
        yahoo_suffix="=X",
        known_suffixes=("=X",),
        costs={
            "half_spread_bps": 0.8,
            "commission_bps": 0.0,
            "borrow_bps_annual": 150.0,
            "default_adv_usd": 500_000_000.0,
        },
    ),
):
    register_market(_spec)


def get_market(market: str | MarketSpec | None) -> MarketSpec | None:
    if market is None or isinstance(market, MarketSpec):
        return market
    key = market.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in MARKETS:
        raise ValueError(f"Unknown market {market!r}. Available: {', '.join(sorted(MARKETS))}")
    return MARKETS[key]


def list_markets() -> list[MarketSpec]:
    return [MARKETS[k] for k in sorted(MARKETS)]
