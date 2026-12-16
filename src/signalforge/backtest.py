"""Cross-sectional long/short portfolio construction and a cost-aware vectorised backtest.

Timing convention: scores/weights are formed at the close of day t from information up to t,
and earn the return of day t+1. Costs are charged on turnover when positions change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from signalforge.conformal import confidence_to_scale
from signalforge.costs import CostModel, cost_breakdown


def scores_to_weights(
    scores: pd.Series,
    top_frac: float = 0.3,
    mode: str = "quantile",
    long_only: bool = False,
) -> pd.DataFrame:
    """Convert (date, ticker) scores into a wide weight matrix with gross exposure 1.

    mode="quantile": equal-weight the top/bottom ``top_frac`` of names each day.
    mode="score":    weights proportional to the demeaned score.
    """
    wide = scores.unstack("ticker")
    if mode == "score":
        w = wide.sub(wide.mean(axis=1), axis=0)
        if long_only:
            w = w.clip(lower=0)
        gross = w.abs().sum(axis=1).replace(0, np.nan)
        return w.div(gross, axis=0).fillna(0.0)

    if mode != "quantile":
        raise ValueError("mode must be 'quantile' or 'score'")

    rank = wide.rank(axis=1, pct=True, method="first")
    n = wide.notna().sum(axis=1)
    k = np.maximum((n * top_frac).round(), 1)
    long_mask = rank.gt(1 - (k / n), axis=0) & wide.notna()
    short_mask = rank.le(k / n, axis=0) & wide.notna()

    long_side = 1.0 if long_only else 0.5
    w = long_mask.astype(float).div(k, axis=0) * long_side
    if not long_only:
        w = w - short_mask.astype(float).div(k, axis=0) * 0.5
    return w


def run_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = 5.0,
    cost_model: CostModel | None = None,
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Daily gross/net returns, turnover and equity curve for the given weights.

    Costs are a flat ``cost_bps`` per unit of turnover unless a ``CostModel`` is supplied, in
    which case spread, commission, square-root market impact and short borrow are charged and
    broken out in ``cost_*`` columns.
    """
    rets = prices.pct_change()
    start, end = weights.index.min(), weights.index.max()
    idx = prices.index[(prices.index >= start)]
    w = weights.reindex(idx).reindex(columns=prices.columns).fillna(0.0)
    held = w.shift(1).fillna(0.0)  # weights held *during* day t were set at t-1

    gross = (held * rets.reindex(idx)).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    parts = pd.DataFrame(index=idx)
    if cost_model is None:
        cost = turnover * cost_bps / 1e4
    else:
        parts = cost_breakdown(prices, held, cost_model, volume)
        cost = parts.sum(axis=1)
    net = gross - cost

    out = pd.DataFrame({"gross": gross, "cost": cost, "net": net, "turnover": turnover})
    for col in parts.columns:
        out[col] = parts[col]
    out = out[out.index <= end + pd.Timedelta(days=7)]
    out["equity"] = (1 + out["net"]).cumprod()
    out["drawdown"] = out["equity"] / out["equity"].cummax() - 1
    return out


def apply_confidence(
    weights: pd.DataFrame, confidence: pd.DataFrame, floor: float = 0.5
) -> pd.DataFrame:
    """Scale each position by its conformal confidence (long: conf_up, short: conf_down).

    Names whose confidence is at or below ``floor`` are dropped, so gross exposure shrinks
    when the model is unsure; the remainder stays in cash. Rows without calibration (a fold
    where it was impossible) keep their full size.
    """
    up = confidence["conf_up"].unstack("ticker").reindex_like(weights)
    down = confidence["conf_down"].unstack("ticker").reindex_like(weights)
    s_up = confidence_to_scale(up.fillna(1.0).to_numpy(), floor)
    s_down = confidence_to_scale(down.fillna(1.0).to_numpy(), floor)
    w = weights.to_numpy()
    scale = np.where(w > 0, s_up, np.where(w < 0, s_down, 0.0))
    return pd.DataFrame(w * scale, index=weights.index, columns=weights.columns)
