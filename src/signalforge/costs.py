"""A more realistic transaction-cost model.

Per day, per asset, as a fraction of capital:

* **half-spread**: ``|trade| * half_spread_bps``
* **commission**: ``|trade| * commission_bps``
* **market impact** (square-root law): ``|trade| * Y * sigma * sqrt(participation)`` where
  ``participation = traded dollars / average daily dollar volume`` and ``sigma`` is the
  trailing daily volatility, both known the day *before* the trade
* **borrow**: ``short notional * borrow_bps_annual / 252`` on shorts held

Impact is why capacity matters: the same strategy gets more expensive as capital grows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    half_spread_bps: float = 2.0
    commission_bps: float = 0.5
    impact_coef: float = 0.1  # "Y" in the square-root law; 0.1 to 1 is a typical range
    borrow_bps_annual: float = 30.0  # also used as the funding/carry cost of shorts
    buy_tax_bps: float = 0.0  # levies on purchases only (e.g. stamp duty)
    sell_tax_bps: float = 0.0  # levies on sales only (e.g. securities transaction tax)
    periods_per_year: int = 252  # 365 for markets that trade every day
    capital: float = 1_000_000.0
    default_adv_usd: float = 50_000_000.0  # used when no volume data is supplied
    adv_window: int = 20
    vol_window: int = 21
    max_participation: float = (
        0.25  # flag (not cap): trades above this share of ADV are unrealistic
    )


def _adv(prices: pd.DataFrame, held: pd.DataFrame, model: CostModel, volume) -> pd.DataFrame:
    """Average daily dollar volume known the day before each trade."""
    if volume is not None:
        adv = (prices * volume).rolling(model.adv_window).mean().shift(1).reindex(held.index)
        return adv.reindex(columns=held.columns).fillna(model.default_adv_usd)
    return pd.DataFrame(model.default_adv_usd, index=held.index, columns=held.columns)


def participation(
    prices: pd.DataFrame,
    held: pd.DataFrame,
    model: CostModel,
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Each trade as a fraction of that asset's average daily dollar volume."""
    signed = held.diff()
    signed.iloc[0] = held.iloc[0]
    return signed.abs() * model.capital / _adv(prices, held, model, volume)


def cost_breakdown(
    prices: pd.DataFrame,
    held: pd.DataFrame,
    model: CostModel,
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Daily cost components (fractions of capital). ``held`` = weights held during each day."""
    signed = held.diff()
    signed.iloc[0] = held.iloc[0]
    trades = signed.abs()
    buys = signed.clip(lower=0)
    sells = (-signed).clip(lower=0)

    sigma = prices.pct_change().rolling(model.vol_window).std().shift(1).reindex(held.index)
    sigma_values = sigma.to_numpy()
    fallback = float(np.nanmedian(sigma_values)) if np.isfinite(sigma_values).any() else 0.02
    sigma = sigma.fillna(fallback)

    # Deliberately NOT clipped: beyond ``max_participation`` the square-root law is an
    # extrapolation, but cost must keep rising with size rather than flatten out.
    part = trades * model.capital / _adv(prices, held, model, volume)
    impact = (trades * model.impact_coef * sigma * np.sqrt(part)).sum(axis=1)

    out = pd.DataFrame(index=held.index)
    out["cost_spread"] = trades.sum(axis=1) * model.half_spread_bps / 1e4
    out["cost_commission"] = trades.sum(axis=1) * model.commission_bps / 1e4
    out["cost_impact"] = impact
    out["cost_taxes"] = (
        buys.sum(axis=1) * model.buy_tax_bps + sells.sum(axis=1) * model.sell_tax_bps
    ) / 1e4
    out["cost_borrow"] = (
        held.clip(upper=0).abs().sum(axis=1)
        * model.borrow_bps_annual
        / 1e4
        / model.periods_per_year
    )
    return out


def capacity_analysis(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    model: CostModel,
    capitals: list[float],
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Net Sharpe and annual cost drag as capital grows (market impact bites).

    ``pct_days_over_participation_cap`` is the share of days on which some trade exceeds
    ``model.max_participation`` of that asset's daily volume. Where it is large, the strategy
    cannot realistically be executed at that size, whatever the Sharpe column says.
    """
    from signalforge.backtest import run_backtest  # local import avoids a cycle
    from signalforge.metrics import sharpe

    held = weights.reindex(prices.index[prices.index >= weights.index.min()]).fillna(0.0)
    held = held.reindex(columns=prices.columns).fillna(0.0).shift(1).fillna(0.0)
    rows = []
    for cap in capitals:
        m = replace(model, capital=cap)
        bt = run_backtest(prices, weights, cost_model=m, volume=volume)
        over = (participation(prices, held, m, volume) > m.max_participation).any(axis=1)
        rows.append(
            {
                "capital": cap,
                "pct_days_over_participation_cap": float(over.mean()),
                "sharpe_net": sharpe(bt["net"], model.periods_per_year),
                "sharpe_gross": sharpe(bt["gross"], model.periods_per_year),
                "annual_cost_drag": float(bt["cost"].mean() * model.periods_per_year),
                "annual_impact_drag": float(bt["cost_impact"].mean() * model.periods_per_year),
            }
        )
    return pd.DataFrame(rows).set_index("capital")
