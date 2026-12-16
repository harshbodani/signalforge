"""Nested walk-forward hyper-parameter tuning with Optuna.

For every *outer* walk-forward fold, the tuner sees only that fold's training rows. It runs an
Optuna study whose objective is the mean AUC over an *inner* purged walk-forward split of those
rows, then refits the best configuration on all of them. The outer test block is never touched,
so the out-of-fold estimate stays honest.

Honesty about search: tuning is still a search. Even with nested validation, a reader of the
final Sharpe cannot tell how many configurations were considered, so the pipeline multiplies
``tune_trials`` into the trial count that the Deflated Sharpe Ratio is charged for
(see ``metrics.effective_trials``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from signalforge.cv import PurgedWalkForward
from signalforge.model import make_logit, make_model


def _suggest(trial, model: str) -> dict:
    if model == "gbm":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_iter": trial.suggest_int("max_iter", 50, 300, step=25),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 50, 400, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 10.0, log=True),
        }
    if model == "logit":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    raise ValueError(f"Tuning is not defined for model {model!r}")


def _build(model: str, params: dict, seed: int):
    return make_model(seed, **params) if model == "gbm" else make_logit(seed, **params)


@dataclass
class TunedFitter:
    """A fitter (see ``model.Fitter``) that tunes before fitting."""

    model: str = "gbm"
    n_trials: int = 12
    seed: int = 0
    inner_splits: int = 3
    embargo_days: int = 5
    min_inner_test_days: int = 20  # below this, AUC is noise: fall back to default parameters
    history: list[dict] = field(default_factory=list)  # one record per outer fold

    def __call__(self, X: pd.DataFrame, y: pd.Series, t1: pd.Series):
        try:
            import optuna
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install the tuning extra: pip install 'signalforge[tune]'") from exc
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        n_dates = X.index.get_level_values("date").nunique()
        cv = PurgedWalkForward(self.inner_splits, max(60, n_dates // 3), self.embargo_days)
        try:
            raw_folds = list(cv.split(X.index, t1.to_numpy()))
        except ValueError:
            raw_folds = []
        dates = X.index.get_level_values("date")
        folds = [
            (tr, te)
            for tr, te in raw_folds
            if len(tr) > 50
            and dates[te].nunique() >= self.min_inner_test_days
            and y.iloc[tr].nunique() == 2
            and y.iloc[te].nunique() == 2
        ]
        if len(folds) < len(raw_folds):  # a partial set of inner folds would bias the search
            folds = []

        if not folds:  # too little data to tune honestly: fall back to defaults
            est = _build(self.model, {}, self.seed).fit(X, y)
            est.best_params_ = {}
            est.best_score_ = float("nan")
            self.history.append({"tuned": False, "trials": 0})
            return est

        def objective(trial) -> float:
            params = _suggest(trial, self.model)
            aucs = []
            for tr, te in folds:
                est = _build(self.model, params, self.seed).fit(X.iloc[tr], y.iloc[tr])
                aucs.append(roc_auc_score(y.iloc[te], est.predict_proba(X.iloc[te])[:, 1]))
            return float(np.mean(aucs))

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed)
        )
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        est = _build(self.model, study.best_params, self.seed).fit(X, y)
        est.best_params_ = dict(study.best_params)
        est.best_score_ = float(study.best_value)
        self.history.append({"tuned": True, "trials": self.n_trials, "inner_auc": est.best_score_})
        return est
