"""The end-to-end research pipeline: prices -> features/labels -> OOF model -> backtest."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from signalforge.backtest import run_backtest, scores_to_weights
from signalforge.cv import PurgedWalkForward
from signalforge.data import clean_prices
from signalforge.features import build_features
from signalforge.labels import forward_returns, triple_barrier_labels
from signalforge.metrics import information_coefficient, performance_summary
from signalforge.model import make_model, oof_predictions


@dataclass
class PipelineConfig:
    # labels
    horizon: int = 10
    barrier_mult: float = 1.0
    # cross-validation
    n_splits: int = 5
    min_train_days: int = 252
    embargo_days: int = 5
    # portfolio
    top_frac: float = 0.3
    weight_mode: str = "quantile"
    long_only: bool = False
    # costs
    cost_bps: float = 5.0
    # honesty about search: how many variants did you try before this one?
    n_trials: int = 1
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PipelineResult:
    config: PipelineConfig
    prices: pd.DataFrame
    scores: pd.Series
    weights: pd.DataFrame
    backtest: pd.DataFrame
    summary: dict
    fold_table: pd.DataFrame
    importance: pd.DataFrame
    ic: pd.Series


def run_pipeline(prices: pd.DataFrame, cfg: PipelineConfig | None = None) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    prices = clean_prices(prices)

    feats = build_features(prices)
    labels = triple_barrier_labels(prices, cfg.horizon, cfg.barrier_mult)

    data = feats.join(labels[["y", "t1"]], how="inner").dropna()
    if data.empty:
        raise ValueError("No usable rows after joining features and labels")
    X = data[feats.columns]
    y = data["y"].astype(int)
    t1 = data["t1"]

    cv = PurgedWalkForward(cfg.n_splits, cfg.min_train_days, cfg.embargo_days)
    oof = oof_predictions(X, y, t1, cv, model_factory=lambda: make_model(cfg.seed), seed=cfg.seed)
    if oof.scores.empty:
        raise ValueError("Model produced no out-of-fold scores; supply more history")

    weights = scores_to_weights(
        oof.scores, top_frac=cfg.top_frac, mode=cfg.weight_mode, long_only=cfg.long_only
    )
    bt = run_backtest(prices, weights, cost_bps=cfg.cost_bps)
    summary = performance_summary(bt, n_trials=cfg.n_trials)

    ic = information_coefficient(oof.scores, forward_returns(prices, cfg.horizon))
    summary["mean_ic"] = float(ic.mean())
    summary["ic_ir"] = float(ic.mean() / ic.std()) if ic.std() and ic.std() > 0 else float("nan")
    summary["mean_auc"] = float(oof.fold_table["auc"].mean())

    return PipelineResult(
        config=cfg,
        prices=prices,
        scores=oof.scores,
        weights=weights,
        backtest=bt,
        summary=summary,
        fold_table=oof.fold_table,
        importance=oof.importance,
        ic=ic,
    )
