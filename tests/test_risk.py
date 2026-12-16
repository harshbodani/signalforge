import numpy as np
import pandas as pd
import pytest

from signalforge.backtest import run_backtest, scores_to_weights
from signalforge.data import make_synthetic_prices
from signalforge.risk import (
    RiskConfig,
    apply_overlays,
    beta_neutralize,
    kill_switch,
    rolling_betas,
    sector_neutralize,
    vol_target,
)


@pytest.fixture(scope="module")
def setup():
    prices = make_synthetic_prices(n_assets=8, n_days=900, seed=21)
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product([prices.index[100:], prices.columns], names=["date", "ticker"])
    w = scores_to_weights(pd.Series(rng.random(len(idx)), index=idx), top_frac=0.375)
    return prices, w


def test_sector_neutral_nets_each_sector_and_keeps_gross(setup):
    prices, w = setup
    cols = list(prices.columns)
    sectors = {c: ("A" if i < 3 else "B" if i < 6 else "C") for i, c in enumerate(cols)}
    out = sector_neutralize(w, sectors)
    for s in "ABC":
        members = [c for c in cols if sectors[c] == s]
        assert np.allclose(out[members].sum(axis=1), 0.0, atol=1e-9)
    gross_out = out.abs().sum(axis=1)
    feasible = gross_out > 1e-12
    assert np.allclose(gross_out[feasible], w.abs().sum(axis=1)[feasible], atol=1e-9)
    # When every sector holds identical weights (e.g. all longs in one sector, all shorts in
    # another) sector neutrality is impossible, and the book must go flat rather than lie.
    for d in w.index[~feasible]:
        assert all(w.loc[d, [c for c in cols if sectors[c] == s]].nunique() == 1 for s in "ABC")


def test_beta_neutral_portfolio_has_zero_beta(setup):
    prices, w = setup
    out = beta_neutralize(w, prices, window=63)
    beta = rolling_betas(prices, 63).reindex(out.index).reindex(columns=out.columns).fillna(1.0)
    port_beta = (out * beta).sum(axis=1)
    before = (w * beta).sum(axis=1).abs().mean()
    assert port_beta.abs().max() < 1e-9
    assert before > 1e-3  # the overlay did real work


def test_vol_target_tracks_target(setup):
    prices, w = setup
    scaled, lev = vol_target(w, prices, target=0.05, window=21, max_leverage=20.0)
    base = run_backtest(prices, w, cost_bps=0)["gross"]
    tgt = run_backtest(prices, scaled, cost_bps=0)["gross"]
    realised = tgt.iloc[100:].std() * np.sqrt(252)
    assert abs(realised - 0.05) / 0.05 < 0.35
    assert abs(realised - 0.05) < abs(base.iloc[100:].std() * np.sqrt(252) - 0.05)
    assert lev.max() <= 20.0


def test_vol_target_uses_given_periods(setup):
    prices, w = setup
    _, lev252 = vol_target(w, prices, 0.05, periods=252, max_leverage=50)
    _, lev365 = vol_target(w, prices, 0.05, periods=365, max_leverage=50)
    # more bars per year means higher annualised vol, so less leverage for the same target
    assert lev365.iloc[100:].mean() < lev252.iloc[100:].mean()


def test_kill_switch_halts_and_resumes():
    idx = pd.bdate_range("2021-01-01", periods=120)
    falling = 100 * np.cumprod(np.r_[1, np.full(59, 0.99), np.full(60, 1.002)])
    prices = pd.DataFrame({"A": falling, "B": 50.0}, index=idx)
    w = pd.DataFrame({"A": 1.0, "B": 0.0}, index=idx)
    out, halted = kill_switch(w, prices, dd_limit=0.05, cooldown=10)
    assert halted.sum() >= 10
    assert (out.loc[halted, "A"] == 0).all()
    assert (out.loc[~halted, "A"] == 1.0).all()
    assert out["A"].iloc[-1] == 1.0  # trades again after the cooldown
    none, h2 = kill_switch(w, prices, dd_limit=0.99, cooldown=10)
    assert h2.sum() == 0 and (none["A"] == 1.0).all()


def test_apply_overlays_reports_diagnostics(setup):
    prices, w = setup
    cfg = RiskConfig(vol_target=0.06, kill_drawdown=0.03, beta_neutral=True)
    out, diag = apply_overlays(w, prices, cfg)
    assert {"avg_vol_target_leverage", "halted_days"} <= set(diag)
    assert out.shape == w.shape
    assert not RiskConfig().active and cfg.active
