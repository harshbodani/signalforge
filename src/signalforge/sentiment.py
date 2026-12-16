"""News sentiment features, aligned so they cannot leak the future.

Pipeline: headlines -> per-headline score in [-1, 1] -> assign each headline to the *first
bar whose close it precedes* -> aggregate per (bar, ticker) -> decayed rolling features.

Timing is the whole game. A headline published after the market closes on Tuesday must first
influence Wednesday's features, not Tuesday's: a model that reads it on Tuesday would be
trading on information that did not exist yet. ``assign_bar_dates`` enforces this using each
market's ``close_time`` (see ``MarketSpec``), and the tests pin it down.

Scorers:

* ``LexiconScorer``: a small, original, dependency-free finance word list with negation and
  intensifier handling. English only, crude on purpose, and good enough to exercise the whole
  pipeline offline. Swap in your own lists with ``LexiconScorer(positive=..., negative=...)``,
  for example the Loughran-McDonald finance dictionary (check its license for your use).
* ``TransformerScorer``: wraps a Hugging Face text-classification model such as FinBERT
  (``pip install signalforge[nlp]``). It downloads a model and is not exercised by the offline
  tests beyond a stub.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from signalforge.features import to_long

_POSITIVE = """beat beats surge surges soar soars jump jumps rally rallies record strong strength
growth upgrade upgraded upgrades outperform raises raised raise profit profits gain gains boost
boosts approval approved approves expand expands expansion win wins won buyback dividend
optimistic bullish recovery rebound rebounds exceed exceeds exceeded tops robust improve
improved improves breakthrough accelerates""".split()

_NEGATIVE = """miss misses missed plunge plunges plunged fall falls fell drop drops dropped slump
slumps weak weakness decline declines declined downgrade downgraded downgrades underperform cut
cuts loss losses lawsuit probe investigation recall fraud default bankruptcy layoffs warning
warns warned bearish concern concerns risk risks delay delays delayed fine fined penalty halt
halted resigns resigned slashes shortfall disappoint disappoints disappointing""".split()

_NEGATORS = {"not", "no", "never", "without", "neither", "nor", "fails", "failed", "unable"}
_INTENSIFIERS = {"sharply", "significantly", "strongly", "massively", "heavily", "steeply"}
_TOKEN = re.compile(r"[a-z']+")


class LexiconScorer:
    """score = (pos - neg) / (pos + neg), in [-1, 1]; 0 when no lexicon word appears."""

    def __init__(
        self, positive: Iterable[str] | None = None, negative: Iterable[str] | None = None
    ) -> None:
        self.positive = set(positive if positive is not None else _POSITIVE)
        self.negative = set(negative if negative is not None else _NEGATIVE)

    def score_one(self, text: str) -> float:
        tokens = _TOKEN.findall(str(text).lower())
        pos = neg = 0.0
        for i, tok in enumerate(tokens):
            if tok in self.positive:
                sign = 1.0
            elif tok in self.negative:
                sign = -1.0
            else:
                continue
            window = tokens[max(0, i - 3) : i]
            if any(w in _NEGATORS for w in window):
                sign = -sign
            weight = 1.5 if any(w in _INTENSIFIERS for w in window) else 1.0
            if sign > 0:
                pos += weight
            else:
                neg += weight
        total = pos + neg
        return 0.0 if total == 0 else float((pos - neg) / total)

    def score(self, texts: Iterable[str]) -> np.ndarray:
        return np.array([self.score_one(t) for t in texts], dtype=float)


class TransformerScorer:
    """P(positive) - P(negative) from a Hugging Face text-classification model (FinBERT)."""

    def __init__(
        self,
        model: str = "ProsusAI/finbert",
        pipeline_fn: Callable | None = None,
        batch_size: int = 32,
    ) -> None:
        self.batch_size = batch_size
        if pipeline_fn is None:  # pragma: no cover - needs a model download
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise ImportError("Install the nlp extra: pip install 'signalforge[nlp]'") from exc
            pipeline_fn = pipeline("text-classification", model=model, top_k=None, truncation=True)
        self._pipe = pipeline_fn

    def score(self, texts: Iterable[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        out = []
        for i in range(0, len(texts), self.batch_size):
            for probs in self._pipe(texts[i : i + self.batch_size]):
                p = {d["label"].lower(): float(d["score"]) for d in probs}
                out.append(p.get("positive", 0.0) - p.get("negative", 0.0))
        return np.array(out, dtype=float)


def _close_offset(close_time: str) -> pd.Timedelta:
    """ "16:00" -> 16 hours; "24:00" means the bar covers the whole calendar day."""
    if close_time.strip() == "24:00":
        return pd.Timedelta(days=1)
    parts = close_time.strip().split(":")
    return pd.Timedelta(hours=int(parts[0]), minutes=int(parts[1]) if len(parts) > 1 else 0)


def assign_bar_dates(
    timestamps: pd.Series,
    bar_index: pd.DatetimeIndex,
    close_time: str = "16:00",
    tz: str | None = None,
) -> pd.Series:
    """Map each timestamp to the first bar whose close it is at or before.

    ``timestamps`` must be in the exchange's local time (naive), or tz-aware together with
    ``tz`` naming the exchange's time zone. Headlines at or after ``close_time`` roll to the
    next calendar day; the result is then snapped forward to the next bar in ``bar_index``,
    which handles weekends and holidays. Headlines after the last bar are dropped.
    """
    ts = pd.to_datetime(timestamps)
    if ts.dt.tz is not None:
        if tz is None:
            raise ValueError("Timestamps are tz-aware: pass tz= (the exchange time zone)")
        ts = ts.dt.tz_convert(tz).dt.tz_localize(None)
    time_of_day = ts - ts.dt.normalize()
    rolls = (time_of_day >= _close_offset(close_time)).astype(int)
    day = ts.dt.normalize() + pd.to_timedelta(rolls, unit="D")
    pos = bar_index.searchsorted(pd.DatetimeIndex(day), side="left")
    keep = pos < len(bar_index)
    return pd.Series(bar_index[pos[keep]], index=ts.index[keep], name="bar")


def build_sentiment_features(
    news: pd.DataFrame,
    prices: pd.DataFrame,
    scorer: LexiconScorer | TransformerScorer | None = None,
    close_time: str = "16:00",
    half_life: float = 3.0,
    tz: str | None = None,
) -> pd.DataFrame:
    """Return a (date, ticker)-indexed frame over the full price grid.

    ``news`` needs ``timestamp`` and ``ticker`` plus either ``headline``/``text`` or a
    precomputed ``sentiment`` column in [-1, 1]. Days without news score 0 with count 0.
    Rows for tickers not in ``prices`` are ignored.
    """
    cols = {c.lower(): c for c in news.columns}
    if "timestamp" not in cols or "ticker" not in cols:
        raise ValueError("news needs 'timestamp' and 'ticker' columns")
    df = news.rename(columns={cols["timestamp"]: "timestamp", cols["ticker"]: "ticker"}).copy()
    df["ticker"] = df["ticker"].astype(str)
    df = df[df["ticker"].isin(prices.columns)]

    if "sentiment" in cols:
        df["sent"] = df[cols["sentiment"]].astype(float).clip(-1, 1)
    else:
        text_col = cols.get("headline") or cols.get("text")
        if text_col is None:
            raise ValueError("news needs a 'headline'/'text' column or a 'sentiment' column")
        df["sent"] = (scorer or LexiconScorer()).score(df[text_col].fillna(""))

    df["bar"] = assign_bar_dates(df["timestamp"], prices.index, close_time, tz)
    df = df.dropna(subset=["bar"])
    grouped = df.groupby(["bar", "ticker"])["sent"].agg(["sum", "count"])

    total = grouped["sum"].unstack("ticker").reindex(index=prices.index, columns=prices.columns)
    count = grouped["count"].unstack("ticker").reindex(index=prices.index, columns=prices.columns)
    total, count = total.fillna(0.0), count.fillna(0.0)

    def ratio(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
        return (num / den.where(den > 1e-9)).fillna(0.0)

    ewm_sent = ratio(
        total.ewm(halflife=half_life, adjust=False).mean(),
        count.ewm(halflife=half_life, adjust=False).mean(),
    )
    slow_sent = ratio(
        total.rolling(21, min_periods=1).sum(), count.rolling(21, min_periods=1).sum()
    )

    wide = {
        "news_count": np.log1p(count),
        "news_sent_1d": ratio(total, count),
        "news_sent_ewm": ewm_sent,
        "news_sent_21d": slow_sent,
        "news_sent_surprise": ewm_sent - slow_sent,
        "news_xs_sent_ewm": ewm_sent.rank(axis=1, pct=True),
    }
    feats = pd.concat({k: to_long(v, k) for k, v in wide.items()}, axis=1)
    return feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ------------------------------------------------------------------ synthetic demo news

_POS_TEMPLATES = (
    "{t} beats estimates and raises full-year guidance",
    "{t} shares surge on record profit",
    "{t} wins approval as analysts upgrade the stock",
    "{t} announces buyback as demand remains strong",
)
_NEG_TEMPLATES = (
    "{t} misses estimates and cuts outlook",
    "{t} shares plunge amid investigation and lawsuit",
    "{t} warns of weak demand as analysts downgrade",
    "{t} faces recall and delay, shares fall",
)
_NEUTRAL_TEMPLATES = (
    "{t} schedules annual shareholder meeting",
    "{t} appoints new regional head",
    "{t} to present at industry conference next month",
)


def make_synthetic_news(
    prices: pd.DataFrame,
    seed: int = 0,
    news_prob: float = 0.12,
    horizon: int = 5,
    strength: float = 0.8,
) -> pd.DataFrame:
    """Reproducible fake headlines that are *deliberately weakly informative*.

    The tone of a headline is drawn using the stock's volatility-scaled return over the next
    ``horizon`` bars, i.e. news that anticipates a move. It is for demos and tests only: real
    news is far noisier. Timestamps fall between 07:00 and 21:00, so some land after the close
    and exercise the alignment logic.
    """
    rng = np.random.default_rng(seed)
    logp = np.log(prices)
    fwd = logp.shift(-horizon) - logp
    z = fwd / (prices.pct_change().rolling(21).std() * np.sqrt(horizon))
    rows = []
    for ticker in prices.columns:
        zt = z[ticker]
        for date in prices.index[:-horizon]:
            zv = zt.loc[date]
            if np.isnan(zv) or rng.random() > news_prob:
                continue
            u = rng.random()
            p_pos = 1.0 / (1.0 + np.exp(-strength * zv))
            if u < 0.25:
                text = rng.choice(_NEUTRAL_TEMPLATES)
            elif rng.random() < p_pos:
                text = rng.choice(_POS_TEMPLATES)
            else:
                text = rng.choice(_NEG_TEMPLATES)
            minutes = int(rng.integers(7 * 60, 21 * 60))
            rows.append(
                {
                    "timestamp": date + pd.Timedelta(minutes=minutes),
                    "ticker": ticker,
                    "headline": text.format(t=ticker),
                }
            )
    return pd.DataFrame(rows)
