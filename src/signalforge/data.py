"""Price sources: an offline synthetic generator, CSV files, and (optionally) Yahoo Finance.

All loaders return a *wide* DataFrame: index = business dates, columns = tickers,
values = adjusted close prices.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_prices(
    n_assets: int = 12,
    n_days: int = 1500,
    seed: int = 7,
    start: str = "2018-01-01",
) -> pd.DataFrame:
    """Generate reproducible prices with a *weak* planted structure.

    Each asset has a slowly mean-reverting latent drift (so momentum carries a little
    information), a shared market factor, and stochastic volatility. It is only meant for
    demos and tests: results on this data say nothing about real markets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)

    market = rng.normal(0.0003, 0.008, n_days)
    prices = {}
    for i in range(n_assets):
        drift = np.zeros(n_days)
        log_vol = np.zeros(n_days)
        for t in range(1, n_days):
            drift[t] = 0.985 * drift[t - 1] + rng.normal(0, 0.00025)
            log_vol[t] = 0.97 * log_vol[t - 1] + rng.normal(0, 0.10)
        vol = 0.011 * np.exp(0.5 * log_vol)
        beta = rng.uniform(0.6, 1.4)
        rets = drift + beta * market + vol * rng.standard_normal(n_days)
        prices[f"SYN{i + 1:02d}"] = 100 * np.exp(np.cumsum(rets))
    return pd.DataFrame(prices, index=dates)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load prices from a CSV.

    Accepts either wide format (a ``date`` column plus one column per ticker) or long
    format (columns ``date``, ``ticker``, ``close``).
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "date" not in cols:
        raise ValueError("CSV needs a 'date' column")
    date_col = cols["date"]
    df[date_col] = pd.to_datetime(df[date_col])

    if {"ticker", "close"} <= set(cols):
        wide = df.pivot(index=date_col, columns=cols["ticker"], values=cols["close"])
    else:
        wide = df.set_index(date_col)
    wide = wide.sort_index().astype(float)
    wide.index.name = None
    wide.columns.name = None
    return wide


def load_yahoo(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted closes with yfinance (``pip install signalforge[yahoo]``)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install the optional extra: pip install 'signalforge[yahoo]'") from exc

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"] if "Close" in raw else raw
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.dropna(how="all").astype(float)
    close.index.name = None
    close.columns.name = None
    return close


def clean_prices(prices: pd.DataFrame, min_history: int = 300) -> pd.DataFrame:
    """Drop thin columns, forward-fill short gaps, and drop remaining all-NaN rows."""
    prices = prices.sort_index()
    prices = prices.loc[:, prices.notna().sum() >= min_history]
    prices = prices.ffill(limit=3).dropna(how="all")
    if prices.shape[1] < 3:
        raise ValueError("Need at least 3 tickers with enough history for cross-sectional signals")
    return prices
