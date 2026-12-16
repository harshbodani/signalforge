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
    freq: str = "B",
    daily_vol: float = 0.011,
) -> pd.DataFrame:
    """Generate reproducible prices with a *weak* planted structure.

    ``freq="B"`` gives weekday bars; ``freq="D"`` gives every-day bars for 24/7 markets such as
    crypto. ``daily_vol`` scales volatility (about 0.03 is crypto-like).

    Each asset has a slowly mean-reverting latent drift (so momentum carries a little
    information), a shared market factor, and stochastic volatility. It is only meant for
    demos and tests: results on this data say nothing about real markets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq=freq)

    market = rng.normal(0.0003, 0.8 * daily_vol, n_days)
    prices = {}
    for i in range(n_assets):
        drift = np.zeros(n_days)
        log_vol = np.zeros(n_days)
        for t in range(1, n_days):
            drift[t] = 0.985 * drift[t - 1] + rng.normal(0, 0.00025)
            log_vol[t] = 0.97 * log_vol[t - 1] + rng.normal(0, 0.10)
        vol = daily_vol * np.exp(0.5 * log_vol)
        beta = rng.uniform(0.6, 1.4)
        rets = drift + beta * market + vol * rng.standard_normal(n_days)
        prices[f"SYN{i + 1:02d}"] = 100 * np.exp(np.cumsum(rets))
    return pd.DataFrame(prices, index=dates)


def load_csv_market(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Like ``load_csv`` but also returns share volume when a long-format CSV has a
    ``volume`` column (columns: date, ticker, close, volume). Otherwise volume is None."""
    prices = load_csv(path)
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if {"ticker", "close", "volume"} <= set(cols):
        df[cols["date"]] = pd.to_datetime(df[cols["date"]])
        vol = df.pivot(index=cols["date"], columns=cols["ticker"], values=cols["volume"])
        vol = vol.sort_index().astype(float).reindex(prices.index)
        vol.index.name = None
        vol.columns.name = None
        return prices, vol
    return prices, None


def make_synthetic_volume(prices: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Share volume with realistic structure: persistent per-asset level, spikes on big moves."""
    rng = np.random.default_rng(seed + 1)
    rets = prices.pct_change().abs().fillna(0.0)
    base_usd = rng.lognormal(mean=np.log(40e6), sigma=0.6, size=prices.shape[1])
    noise = rng.lognormal(mean=0.0, sigma=0.25, size=prices.shape)
    usd = base_usd[None, :] * noise * (1 + 25 * rets.to_numpy())
    return pd.DataFrame(usd / prices.to_numpy(), index=prices.index, columns=prices.columns)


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


def load_yahoo(
    tickers: list[str], start: str, end: str | None = None, market: str | None = None
) -> pd.DataFrame:
    """Download adjusted closes with yfinance (``pip install signalforge[yahoo]``).

    With ``market="india_equity"`` bare tickers like ``RELIANCE`` become ``RELIANCE.NS``.
    """
    return load_yahoo_market(tickers, start, end, market)[0]


def load_yahoo_market(
    tickers: list[str], start: str, end: str | None = None, market: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Download (adjusted closes, share volume) with yfinance."""
    if market is not None:
        from signalforge.markets import get_market

        spec = get_market(market)
        tickers = [spec.normalize_ticker(t) for t in tickers]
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

    volume = None
    if "Volume" in raw:
        volume = raw["Volume"]
        if isinstance(volume, pd.Series):
            volume = volume.to_frame(tickers[0])
        volume = volume.reindex(close.index).astype(float)
        volume.index.name = None
        volume.columns.name = None
    return close, volume


def clean_prices(
    prices: pd.DataFrame, min_history: int = 300, align_business_days: bool = False
) -> pd.DataFrame:
    """Drop thin columns, forward-fill short gaps, and drop remaining all-NaN rows.

    ``align_business_days=True`` re-indexes to weekdays. Use it for universes that mix
    markets with different calendars (for example US stocks with a 24/7 crypto asset, or
    several countries with different holidays): weekend crypto moves are folded into Monday and
    holidays carry the last price forward, so every asset shares one clock.
    """
    prices = prices.sort_index()
    if align_business_days:
        prices = prices.reindex(pd.bdate_range(prices.index.min(), prices.index.max()))
        prices = prices.ffill(limit=5)
    prices = prices.loc[:, prices.notna().sum() >= min_history]
    prices = prices.ffill(limit=3).dropna(how="all")
    if prices.shape[1] < 3:
        raise ValueError("Need at least 3 tickers with enough history for cross-sectional signals")
    return prices
