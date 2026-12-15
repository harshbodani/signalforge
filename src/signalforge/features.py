"""Price-based features. Every feature at date t uses data up to and including t only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_long(wide: pd.DataFrame, name: str) -> pd.Series:
    """Wide (date x ticker) -> Series indexed by (date, ticker). Avoids DataFrame.stack quirks."""
    df = wide.copy()
    df.index.name = "date"
    df.columns.name = "ticker"
    long = df.reset_index().melt(id_vars="date", var_name="ticker", value_name=name)
    return long.set_index(["date", "ticker"])[name].sort_index()


def _rsi(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = prices.diff()
    up = delta.clip(lower=0).rolling(window).mean()
    down = (-delta.clip(upper=0)).rolling(window).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Return a (date, ticker)-indexed feature frame."""
    ret1 = prices.pct_change()
    vol21 = ret1.rolling(21).std()
    vol63 = ret1.rolling(63).std()

    wide: dict[str, pd.DataFrame] = {
        "mom_5": prices.pct_change(5),
        "mom_21": prices.pct_change(21),
        "mom_63": prices.pct_change(63),
        "mom_126": prices.pct_change(126),
        "vol_21": vol21,
        "vol_63": vol63,
        "vol_ratio": vol21 / vol63,
        "rsi_14": _rsi(prices, 14),
        "ma_gap_50": prices / prices.rolling(50).mean() - 1,
        "zscore_20": (prices - prices.rolling(20).mean()) / prices.rolling(20).std(),
    }
    # Cross-sectional ranks help the model compare assets on the same day.
    wide["xs_mom_21"] = wide["mom_21"].rank(axis=1, pct=True)
    wide["xs_mom_63"] = wide["mom_63"].rank(axis=1, pct=True)
    wide["xs_vol_21"] = vol21.rank(axis=1, pct=True)

    feats = pd.concat({name: to_long(w, name) for name, w in wide.items()}, axis=1)
    return feats.replace([np.inf, -np.inf], np.nan)
