"""Performance statistics, including the Probabilistic and Deflated Sharpe Ratios.

References: Bailey & López de Prado (2012) "The Sharpe Ratio Efficient Frontier" and
(2014) "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and
Non-Normality".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(returns: pd.Series, periods: int = 252) -> float:
    r = returns.dropna()
    sd = r.std(ddof=1)
    return float(np.sqrt(periods) * r.mean() / sd) if len(r) > 2 and sd > 0 else float("nan")


def max_drawdown(returns: pd.Series) -> float:
    eq = (1 + returns.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def probabilistic_sharpe(returns: pd.Series, benchmark_sr: float = 0.0) -> float:
    """P(true SR > benchmark_sr). All Sharpe values here are per-period (not annualised)."""
    r = returns.dropna()
    t = len(r)
    sd = r.std(ddof=1)
    if t < 10 or sd == 0:
        return float("nan")
    sr = r.mean() / sd
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - benchmark_sr) * np.sqrt(t - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` skill-less strategies."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(
    returns: pd.Series, n_trials: int = 1, sr_variance: float | None = None
) -> float:
    """P(true SR > 0) after accounting for how many strategies were tried.

    ``sr_variance`` is the variance of per-period Sharpe ratios across your trials. If you do
    not track it, the sampling variance of one Sharpe estimate, 1/(T-1), is used, which is a
    reasonable but rough default. Be honest about ``n_trials``: every model, label, feature
    set or parameter you tried and looked at counts.
    """
    r = returns.dropna()
    t = len(r)
    if t < 10:
        return float("nan")
    var = sr_variance if sr_variance is not None else 1.0 / (t - 1)
    benchmark = expected_max_sharpe(n_trials, var)
    return probabilistic_sharpe(r, benchmark_sr=benchmark)


def information_coefficient(scores: pd.Series, fwd_ret: pd.Series) -> pd.Series:
    """Daily Spearman rank correlation between scores and forward returns."""
    df = pd.concat([scores.rename("s"), fwd_ret.rename("r")], axis=1).dropna()
    return df.groupby(level="date").apply(
        lambda g: g["s"].corr(g["r"], method="spearman") if len(g) > 2 else np.nan
    )


def performance_summary(
    bt: pd.DataFrame, n_trials: int = 1, periods: int = 252
) -> dict[str, float]:
    net, gross = bt["net"], bt["gross"]
    years = max(len(net) / periods, 1e-9)
    total = float((1 + net).prod() - 1)
    return {
        "days": int(len(net)),
        "total_return": total,
        "cagr": float((1 + total) ** (1 / years) - 1),
        "ann_vol": float(net.std(ddof=1) * np.sqrt(periods)),
        "sharpe_net": sharpe(net, periods),
        "sharpe_gross": sharpe(gross, periods),
        "max_drawdown": max_drawdown(net),
        "avg_daily_turnover": float(bt["turnover"].mean()),
        "hit_rate": float((net > 0).mean()),
        "psr_vs_zero": probabilistic_sharpe(net, 0.0),
        "deflated_sharpe": deflated_sharpe(net, n_trials=n_trials),
        "n_trials_assumed": int(n_trials),
    }


def effective_trials(n_manual: int = 1, n_tuning: int = 1, n_models: int = 1) -> int:
    """Number of strategy variants to charge against the Deflated Sharpe.

    Multiplies the variants you tried by hand, the hyper-parameter configurations the tuner
    evaluated, and the number of model families compared. This is deliberately conservative:
    nested tuning keeps the out-of-sample estimate clean, but a reader of the result still
    cannot tell which choices were informed by looking at it.
    """
    return int(max(n_manual, 1) * max(n_tuning, 1) * max(n_models, 1))
