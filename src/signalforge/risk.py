"""Portfolio risk overlays applied to target weights before backtesting.

Order of application: sector neutrality -> beta neutrality -> volatility targeting ->
drawdown kill switch. Everything at date t uses only information available at the close of t.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class RiskConfig:
    vol_target: float | None = None  # annualised, e.g. 0.10
    vol_window: int = 21
    max_leverage: float = 2.0
    kill_drawdown: float | None = None  # e.g. 0.08 halts trading after an 8% drawdown
    kill_cooldown: int = 20  # trading days flat before resuming
    beta_neutral: bool = False
    beta_window: int = 63
    sectors: dict[str, str] | None = field(default=None)

    @property
    def active(self) -> bool:
        return bool(self.vol_target or self.kill_drawdown or self.beta_neutral or self.sectors)


def _restore_gross(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    g_new = new.abs().sum(axis=1).replace(0, np.nan)
    g_old = old.abs().sum(axis=1)
    return new.mul(g_old / g_new, axis=0).fillna(0.0)


def sector_neutralize(weights: pd.DataFrame, sectors: dict[str, str]) -> pd.DataFrame:
    """Remove net exposure inside each sector (sectors with one name are left alone)."""
    out = weights.copy()
    groups: dict[str, list[str]] = {}
    for ticker in weights.columns:
        groups.setdefault(sectors.get(ticker, f"_solo_{ticker}"), []).append(ticker)
    for cols in groups.values():
        if len(cols) >= 2:
            out[cols] = weights[cols].sub(weights[cols].mean(axis=1), axis=0)
    return _restore_gross(out, weights)


def rolling_betas(prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Rolling beta of each asset to the equal-weight universe return."""
    rets = prices.pct_change()
    mkt = rets.mean(axis=1)
    beta = rets.rolling(window).cov(mkt).div(mkt.rolling(window).var(), axis=0)
    return beta


def beta_neutralize(weights: pd.DataFrame, prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Project weights so portfolio beta to the equal-weight universe is zero each day."""
    beta = rolling_betas(prices, window).reindex(weights.index).reindex(columns=weights.columns)
    b = beta.fillna(1.0).to_numpy()
    w = weights.to_numpy()
    denom = (b * b).sum(axis=1)
    denom[denom == 0] = np.nan
    adj = w - b * ((w * b).sum(axis=1) / denom)[:, None]
    new = pd.DataFrame(adj, index=weights.index, columns=weights.columns).fillna(0.0)
    return _restore_gross(new, weights)


def vol_target(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    target: float,
    window: int = 21,
    max_leverage: float = 2.0,
    periods: int = 252,
) -> tuple[pd.DataFrame, pd.Series]:
    """Scale the whole book so trailing realised volatility tracks ``target`` (annualised)."""
    rets = prices.pct_change().reindex(weights.index)
    base = (weights.shift(1).fillna(0.0) * rets).sum(axis=1)
    realised = base.rolling(window).std() * np.sqrt(periods)
    lev = (target / realised.replace(0, np.nan)).clip(upper=max_leverage).fillna(1.0)
    return weights.mul(lev, axis=0), lev


def kill_switch(
    weights: pd.DataFrame, prices: pd.DataFrame, dd_limit: float, cooldown: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Go flat for ``cooldown`` days after a drawdown beyond ``dd_limit``.

    The trigger tracks the gross equity of the weights actually held (before trading costs).
    After the cooldown the high-water mark resets, so the strategy gets a fresh start.
    """
    rets = prices.pct_change().reindex(weights.index).fillna(0.0).to_numpy()
    target = weights.to_numpy()
    out = target.copy()
    n = len(weights)
    halted = np.zeros(n, dtype=bool)
    equity = peak = 1.0
    halt_until = -1
    for t in range(n):
        held = out[t - 1] if t > 0 else np.zeros(target.shape[1])
        equity *= 1.0 + float(held @ rets[t])
        peak = max(peak, equity)
        if t <= halt_until:
            out[t] = 0.0
            halted[t] = True
            if t == halt_until:
                peak = equity
        elif equity / peak - 1.0 < -dd_limit:
            halt_until = t + cooldown
            out[t] = 0.0
            halted[t] = True
    res = pd.DataFrame(out, index=weights.index, columns=weights.columns)
    return res, pd.Series(halted, index=weights.index, name="halted")


def apply_overlays(
    weights: pd.DataFrame, prices: pd.DataFrame, cfg: RiskConfig, periods: int = 252
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply the configured overlays and return (weights, diagnostics)."""
    diag: dict[str, float] = {}
    w = weights
    if cfg.sectors:
        w = sector_neutralize(w, cfg.sectors)
    if cfg.beta_neutral:
        w = beta_neutralize(w, prices, cfg.beta_window)
    if cfg.vol_target:
        w, lev = vol_target(w, prices, cfg.vol_target, cfg.vol_window, cfg.max_leverage, periods)
        diag["avg_vol_target_leverage"] = float(lev.mean())
    if cfg.kill_drawdown:
        w, halted = kill_switch(w, prices, cfg.kill_drawdown, cfg.kill_cooldown)
        diag["halted_days"] = int(halted.sum())
    return w, diag
