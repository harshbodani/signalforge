"""Triple-barrier labelling with volatility-scaled barriers.

For every (date t, ticker) we look forward up to ``horizon`` days and record which barrier
is touched first: upper (+), lower (-), or the time limit. We also keep ``t1``, the date the
label is resolved, which the purged cross-validator needs to avoid leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from signalforge.features import to_long


def triple_barrier_labels(
    prices: pd.DataFrame,
    horizon: int = 10,
    barrier_mult: float = 1.0,
    vol_window: int = 21,
) -> pd.DataFrame:
    """Label each (date, ticker).

    Columns:
        side: +1 upper barrier first, -1 lower barrier first, 0 time limit
        ret:  log return from t to the exit
        t1:   date the label is resolved
        y:    1 if ``ret`` > 0 else 0 (the binary classification target)
    """
    log_p = np.log(prices)
    daily_vol = prices.pct_change().rolling(vol_window).std()
    dates = prices.index.to_numpy()
    n = len(prices)

    parts = []
    for ticker in prices.columns:
        lp = log_p[ticker].to_numpy()
        width = (barrier_mult * daily_vol[ticker] * np.sqrt(horizon)).to_numpy()

        paths = np.full((n, horizon), np.nan)
        for k in range(1, horizon + 1):
            paths[: n - k, k - 1] = lp[k:] - lp[: n - k]

        with np.errstate(invalid="ignore"):
            up = paths >= width[:, None]
            dn = paths <= -width[:, None]
        first_up = np.where(up.any(axis=1), up.argmax(axis=1), horizon)
        first_dn = np.where(dn.any(axis=1), dn.argmax(axis=1), horizon)

        exit_idx = np.minimum(np.minimum(first_up, first_dn), horizon - 1)
        side = np.where(first_up < first_dn, 1, np.where(first_dn < first_up, -1, 0))
        ret = paths[np.arange(n), exit_idx]
        t1_pos = np.arange(n) + exit_idx + 1

        # Only the final `horizon` rows lack a full forward window; drop them.
        valid = (np.arange(n) < n - horizon) & ~np.isnan(width) & ~np.isnan(ret)
        t1 = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        t1[valid] = dates[t1_pos[valid]]

        frame = pd.DataFrame(
            {"side": side, "ret": ret, "t1": t1},
            index=prices.index,
            columns=["side", "ret", "t1"],
        )[valid]
        frame.columns.name = None
        frame["ticker"] = ticker
        parts.append(frame)

    out = pd.concat(parts)
    out.index.name = "date"
    out = out.reset_index().set_index(["date", "ticker"]).sort_index()
    out["y"] = (out["ret"] > 0).astype(int)
    return out


def forward_returns(prices: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Next-``horizon``-day simple returns, indexed by (date, ticker). For diagnostics (IC)."""
    fwd = prices.pct_change(horizon).shift(-horizon)
    return to_long(fwd, "fwd_ret")
