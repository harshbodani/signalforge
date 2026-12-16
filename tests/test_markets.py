import numpy as np
import pandas as pd
import pytest

from signalforge import PipelineConfig, run_pipeline
from signalforge.costs import CostModel, cost_breakdown
from signalforge.data import clean_prices, make_synthetic_prices, make_synthetic_volume
from signalforge.markets import (
    MARKETS,
    MarketSpec,
    get_market,
    list_markets,
    register_market,
)
from signalforge.metrics import sharpe
from signalforge.risk import RiskConfig


def test_every_preset_is_wellformed():
    assert len(list_markets()) >= 8
    for spec in list_markets():
        cm = spec.cost_model()
        assert cm.periods_per_year == spec.periods_per_year
        assert 240 <= spec.periods_per_year <= 365
        assert spec.freq in {"B", "D"}
    assert get_market("India Equity").name == "india_equity"
    assert get_market(None) is None
    with pytest.raises(ValueError, match="Unknown market"):
        get_market("mars_equity")


def test_cost_overrides_and_custom_market():
    spec = get_market("india_equity")
    assert spec.cost_model(sell_tax_bps=12.0).sell_tax_bps == 12.0
    custom = register_market(
        MarketSpec(name="test_market", description="x", can_short=False, periods_per_year=300)
    )
    try:
        assert get_market("test_market") is custom
    finally:
        MARKETS.pop("test_market")


def test_ticker_normalisation():
    india, crypto, fx, us = (
        get_market(m) for m in ("india_equity", "crypto_spot", "forex", "us_equity")
    )
    assert india.normalize_ticker(" reliance ") == "RELIANCE.NS"
    assert india.normalize_ticker("TCS.NS") == "TCS.NS"
    assert india.normalize_ticker("INFY.BO") == "INFY.BO"
    assert india.normalize_ticker("^NSEI") == "^NSEI"
    assert crypto.normalize_ticker("btc") == "BTC-USD"
    assert crypto.normalize_ticker("ETH-USD") == "ETH-USD"
    assert fx.normalize_ticker("EURUSD") == "EURUSD=X"
    assert us.normalize_ticker("aapl") == "AAPL"


def test_annualisation_scales_with_periods_per_year():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    assert sharpe(r, 365) / sharpe(r, 252) == pytest.approx(np.sqrt(365 / 252))


@pytest.fixture(scope="module")
def px():
    p = make_synthetic_prices(n_assets=6, n_days=900, seed=11)
    return p, make_synthetic_volume(p)


def _held(prices, rows):
    held = pd.DataFrame(0.0, index=prices.index[:6], columns=prices.columns)
    for i, (col, w) in rows.items():
        held.loc[held.index[i], col] = w
    return held


def test_taxes_are_charged_by_side(px):
    prices, _ = px
    a = prices.columns[0]
    cm = CostModel(
        half_spread_bps=0,
        commission_bps=0,
        impact_coef=0,
        borrow_bps_annual=0,
        buy_tax_bps=2.0,
        sell_tax_bps=10.0,
    )
    # buy 0.5 on day 1 (held from day 1), hold, sell it all on day 4
    held = _held(prices, {1: (a, 0.5), 2: (a, 0.5), 3: (a, 0.5)})
    parts = cost_breakdown(prices.iloc[:6], held, cm)
    assert parts["cost_taxes"].iloc[1] == pytest.approx(0.5 * 2.0 / 1e4)  # the purchase
    assert parts["cost_taxes"].iloc[2] == 0 and parts["cost_taxes"].iloc[3] == 0
    assert parts["cost_taxes"].iloc[4] == pytest.approx(0.5 * 10.0 / 1e4)  # the sale


def test_borrow_only_on_shorts_and_uses_market_calendar(px):
    prices, _ = px
    a = prices.columns[0]
    long_book = _held(prices, {i: (a, 0.5) for i in range(1, 6)})
    short_book = _held(prices, {i: (a, -0.5) for i in range(1, 6)})
    cm252 = CostModel(borrow_bps_annual=100, periods_per_year=252)
    cm365 = CostModel(borrow_bps_annual=100, periods_per_year=365)
    p6 = prices.iloc[:6]
    assert cost_breakdown(p6, long_book, cm252)["cost_borrow"].sum() == 0
    s252 = cost_breakdown(p6, short_book, cm252)["cost_borrow"].iloc[3]
    s365 = cost_breakdown(p6, short_book, cm365)["cost_borrow"].iloc[3]
    assert s252 == pytest.approx(0.5 * 100 / 1e4 / 252)
    assert s365 < s252


def test_market_impact_grows_with_capital(px):
    prices, vol = px
    a = prices.columns[0]
    held = _held(prices, {2: (a, 1.0), 3: (a, 1.0)})
    small = cost_breakdown(prices.iloc[:6], held, CostModel(capital=1e6), vol.iloc[:6])
    big = cost_breakdown(prices.iloc[:6], held, CostModel(capital=1e9), vol.iloc[:6])
    ratio = big["cost_impact"].sum() / small["cost_impact"].sum()
    assert ratio > 10  # 1000x the capital -> sqrt(1000) ~ 32x the impact, and no flat ceiling
    huge = cost_breakdown(prices.iloc[:6], held, CostModel(capital=1e11), vol.iloc[:6])
    assert huge["cost_impact"].sum() > big["cost_impact"].sum()


def test_long_only_markets_never_short(px):
    prices, vol = px
    cfg = PipelineConfig(market="india_equity", model="logit", n_splits=3, min_train_days=300)
    res = run_pipeline(prices, cfg, volume=vol)
    assert (res.weights >= -1e-12).all().all()
    assert res.summary["long_only"] is True
    assert res.summary["periods_per_year"] == 250
    assert res.summary["annual_cost_taxes"] > 0
    assert res.summary["annual_cost_borrow"] == 0


def test_long_only_market_rejects_neutrality_overlays(px):
    prices, _ = px
    cfg = PipelineConfig(
        market="crypto_spot", n_splits=3, min_train_days=300, risk=RiskConfig(beta_neutral=True)
    )
    with pytest.raises(ValueError, match="short"):
        run_pipeline(prices, cfg)


def test_spot_markets_cap_leverage_at_one(px):
    prices, _ = px
    cfg = PipelineConfig(
        market="india_equity",
        model="logit",
        n_splits=3,
        min_train_days=300,
        risk=RiskConfig(vol_target=0.30, max_leverage=3.0),
    )
    res = run_pipeline(prices, cfg)
    assert res.weights.abs().sum(axis=1).max() <= 1.0 + 1e-9


def test_crypto_calendar_and_annualisation():
    p = make_synthetic_prices(n_assets=6, n_days=800, seed=2, freq="D", daily_vol=0.03)
    assert (p.index.dayofweek >= 5).any()
    res = run_pipeline(p, PipelineConfig(market="crypto_perp", model="logit", n_splits=3))
    assert res.summary["periods_per_year"] == 365
    assert res.summary["market"] == "crypto_perp"
    assert res.summary["annual_cost_borrow"] > 0  # funding on shorts


def test_mixed_calendars_align_to_business_days():
    eq = make_synthetic_prices(n_assets=4, n_days=700, seed=3, freq="B")
    crypto = make_synthetic_prices(n_assets=3, n_days=1000, seed=4, freq="D").add_prefix("C_")
    mixed = pd.concat([eq, crypto], axis=1, sort=True).loc[eq.index.min() : eq.index.max()]
    aligned = clean_prices(mixed, align_business_days=True)
    assert (aligned.index.dayofweek < 5).all()
    res = run_pipeline(
        mixed,
        PipelineConfig(n_splits=3, min_train_days=300, model="logit", align_business_days=True),
    )
    assert res.prices.shape[1] == 7
    assert not res.scores.empty


def test_rebalance_every_cuts_turnover(px):
    prices, _ = px
    base = dict(model="logit", n_splits=3, min_train_days=300)
    daily = run_pipeline(prices, PipelineConfig(**base))
    slow = run_pipeline(prices, PipelineConfig(rebalance_every=10, **base))
    assert slow.backtest["turnover"].mean() < 0.4 * daily.backtest["turnover"].mean()
