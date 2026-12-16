"""The end-to-end research pipeline: prices -> features/labels -> OOF model -> backtest."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import pandas as pd

from signalforge.backtest import apply_confidence, run_backtest, scores_to_weights
from signalforge.costs import CostModel
from signalforge.cv import PurgedWalkForward
from signalforge.data import clean_prices
from signalforge.features import build_features
from signalforge.labels import forward_returns, triple_barrier_labels
from signalforge.markets import MarketSpec, get_market
from signalforge.metrics import effective_trials, information_coefficient, performance_summary
from signalforge.model import default_fitter, oof_predictions
from signalforge.risk import RiskConfig, apply_overlays


@dataclass
class PipelineConfig:
    # labels
    horizon: int = 10
    barrier_mult: float = 1.0
    # cross-validation
    n_splits: int = 5
    min_train_days: int = 252
    embargo_days: int = 5
    # market: "us_equity", "india_equity", "crypto_spot", ... (see signalforge.markets).
    # Sets annualisation, long-only where shorting is unavailable, and default costs.
    market: str | MarketSpec | None = None
    periods_per_year: int | None = None  # overrides the market's value
    align_business_days: bool = False  # for universes that mix calendars
    # portfolio
    top_frac: float = 0.3
    weight_mode: str = "quantile"
    rebalance_every: int = 1  # trade only every k bars; cuts turnover (and taxes) by ~k
    long_only: bool = False
    # model
    model: str = "gbm"  # "gbm" or "logit"
    tune: bool = False  # nested walk-forward Optuna tuning (pip install signalforge[tune])
    tune_trials: int = 12  # configurations tried per outer fold; charged to the Deflated Sharpe
    conformal: bool = False  # size positions by conformal confidence
    conformal_alpha: float = 0.2
    conformal_cal_frac: float = 0.2
    conformal_floor: float = 0.5
    # costs: flat bps unless a CostModel is supplied
    cost_bps: float = 5.0
    cost_model: CostModel | None = None
    # risk overlays (vol target, kill switch, beta/sector neutrality)
    risk: RiskConfig | None = None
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
    confidence: pd.DataFrame | None = None


def run_pipeline(
    prices: pd.DataFrame,
    cfg: PipelineConfig | None = None,
    volume: pd.DataFrame | None = None,
    extra_features: pd.DataFrame | None = None,
) -> PipelineResult:
    """Run the full research pipeline.

    ``extra_features`` is an optional (date, ticker)-indexed frame (for example from
    ``sentiment.build_sentiment_features``) joined to the price features. Missing rows are
    filled with 0, so supply features that are already aligned to the bar they are known at.
    """
    cfg = cfg or PipelineConfig()
    spec = get_market(cfg.market)
    periods = cfg.periods_per_year or (spec.periods_per_year if spec else 252)
    long_only = cfg.long_only or bool(spec and not spec.can_short)
    cost_model = cfg.cost_model or (spec.cost_model() if spec else None)
    risk = cfg.risk
    if risk is not None and long_only:
        if risk.beta_neutral or risk.sectors:
            raise ValueError(
                "Beta/sector neutrality creates short positions, which are not available "
                f"here (market={spec.name if spec else 'generic'}, long_only=True)"
            )
        if spec is not None and not spec.can_short and risk.max_leverage > 1.0:
            risk = replace(risk, max_leverage=1.0)  # cash/spot markets are unlevered
    prices = clean_prices(prices, align_business_days=cfg.align_business_days)

    feats = build_features(prices)
    if extra_features is not None:
        extra = extra_features.reindex(feats.index).fillna(0.0)
        feats = feats.join(
            extra.add_prefix("x_") if extra.columns.intersection(feats.columns).any() else extra
        )
    labels = triple_barrier_labels(prices, cfg.horizon, cfg.barrier_mult)

    data = feats.join(labels[["y", "t1"]], how="inner").dropna()
    if data.empty:
        raise ValueError("No usable rows after joining features and labels")
    X = data[feats.columns]
    y = data["y"].astype(int)
    t1 = data["t1"]

    cv = PurgedWalkForward(cfg.n_splits, cfg.min_train_days, cfg.embargo_days)
    if cfg.tune:
        from signalforge.tuning import TunedFitter

        fitter = TunedFitter(cfg.model, cfg.tune_trials, cfg.seed)
    else:
        fitter = default_fitter(cfg.model, cfg.seed)
    oof = oof_predictions(
        X,
        y,
        t1,
        cv,
        fitter=fitter,
        seed=cfg.seed,
        conformal=cfg.conformal,
        cal_frac=cfg.conformal_cal_frac,
        alpha=cfg.conformal_alpha,
    )
    if oof.scores.empty:
        raise ValueError("Model produced no out-of-fold scores; supply more history")

    weights = scores_to_weights(
        oof.scores, top_frac=cfg.top_frac, mode=cfg.weight_mode, long_only=long_only
    )
    if cfg.conformal and oof.confidence is not None:
        weights = apply_confidence(weights, oof.confidence, cfg.conformal_floor)
    if cfg.rebalance_every > 1:
        weights = weights.iloc[:: cfg.rebalance_every].reindex(weights.index).ffill()
    risk_diag: dict[str, float] = {}
    if risk is not None and risk.active:
        weights, risk_diag = apply_overlays(weights, prices, risk, periods)
    bt = run_backtest(prices, weights, cost_bps=cfg.cost_bps, cost_model=cost_model, volume=volume)
    trials_charged = effective_trials(cfg.n_trials, cfg.tune_trials if cfg.tune else 1)
    summary = performance_summary(bt, n_trials=trials_charged, periods=periods)
    summary["n_trials_manual"] = cfg.n_trials
    summary["n_trials_tuning"] = cfg.tune_trials if cfg.tune else 1
    summary["market"] = spec.name if spec else "generic"
    summary["periods_per_year"] = periods
    summary["long_only"] = long_only

    ic = information_coefficient(oof.scores, forward_returns(prices, cfg.horizon))
    summary["mean_ic"] = float(ic.mean())
    summary["ic_ir"] = float(ic.mean() / ic.std()) if ic.std() and ic.std() > 0 else float("nan")
    summary["mean_auc"] = float(oof.fold_table["auc"].mean())
    summary["avg_gross_exposure"] = float(weights.abs().sum(axis=1).mean())
    summary["annual_cost_drag"] = float(bt["cost"].mean() * periods)
    for col in ("cost_spread", "cost_commission", "cost_impact", "cost_taxes", "cost_borrow"):
        if col in bt:
            summary[f"annual_{col}"] = float(bt[col].mean() * periods)
    summary.update(risk_diag)
    if "coverage" in oof.fold_table:
        summary["conformal_coverage"] = float(oof.fold_table["coverage"].mean())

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
        confidence=oof.confidence,
    )
