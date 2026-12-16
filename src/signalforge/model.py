"""Models and out-of-fold (OOF) prediction.

Two model families are provided so you can always ask "does the fancy model beat the
baseline?":

* ``logit``: standardised, L2-regularised logistic regression
* ``gbm``:   shallow, regularised histogram gradient boosting
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signalforge.conformal import MondrianConformal
from signalforge.cv import PurgedWalkForward

DEFAULT_GBM_PARAMS = {
    "max_depth": 3,
    "learning_rate": 0.05,
    "max_iter": 150,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
}


def make_model(seed: int = 0, **params) -> HistGradientBoostingClassifier:
    """Shallow, regularised boosting: finance data is noisy, so keep capacity low."""
    merged = {**DEFAULT_GBM_PARAMS, **params}
    return HistGradientBoostingClassifier(random_state=seed, **merged)


def make_logit(seed: int = 0, C: float = 0.05):
    """The baseline every fancier model must beat."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500, random_state=seed))


MODELS: dict[str, Callable] = {"gbm": make_model, "logit": make_logit}

Fitter = Callable[[pd.DataFrame, pd.Series, pd.Series], object]


def default_fitter(model: str = "gbm", seed: int = 0) -> Fitter:
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose from {sorted(MODELS)}")

    def fit(X: pd.DataFrame, y: pd.Series, t1: pd.Series):
        est = MODELS[model](seed)
        est.fit(X, y)
        return est

    return fit


@dataclass
class OOFResult:
    scores: pd.Series  # P(y=1) for test rows only, indexed by (date, ticker)
    fold_table: pd.DataFrame  # per-fold AUC / sample counts / date range / coverage
    importance: pd.DataFrame  # permutation importance on the last fold
    confidence: pd.DataFrame | None = None  # conf_up / conf_down when conformal is on


def oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    cv: PurgedWalkForward,
    fitter: Fitter | None = None,
    seed: int = 0,
    conformal: bool = False,
    cal_frac: float = 0.2,
    alpha: float = 0.2,
    importance_repeats: int = 3,
) -> OOFResult:
    """Train on each purged walk-forward fold and score its test block.

    With ``conformal=True`` the most recent ``cal_frac`` of each training window is held out
    (and the model is fitted on the older part, purged against the calibration start) to
    calibrate class-conditional conformal p-values.
    """
    fitter = fitter or default_fitter("gbm", seed)
    dates = pd.DatetimeIndex(X.index.get_level_values("date"))
    label_end = pd.DatetimeIndex(t1.to_numpy())

    scores = pd.Series(np.nan, index=X.index, name="score")
    conf = pd.DataFrame(np.nan, index=X.index, columns=["conf_up", "conf_down"])
    rows = []
    last = None

    for k, (tr, te) in enumerate(cv.split(X.index, t1.to_numpy())):
        if len(tr) == 0 or len(te) == 0 or y.iloc[tr].nunique() < 2:
            continue

        fit_idx, cal_idx = tr, None
        if conformal:
            tr_dates = np.sort(dates[tr].unique())
            cut = tr_dates[int(len(tr_dates) * (1 - cal_frac))]
            fit_idx = tr[(dates[tr] < cut) & (label_end[tr] < cut)]
            cal_idx = tr[dates[tr] >= cut]
            if len(fit_idx) == 0 or y.iloc[fit_idx].nunique() < 2:
                continue

        model = fitter(X.iloc[fit_idx], y.iloc[fit_idx], t1.iloc[fit_idx])
        proba = model.predict_proba(X.iloc[te])[:, 1]
        scores.iloc[te] = proba

        row = {
            "fold": k + 1,
            "train_rows": len(fit_idx),
            "test_rows": len(te),
            "test_start": dates[te].min().date(),
            "test_end": dates[te].max().date(),
            "auc": roc_auc_score(y.iloc[te], proba) if y.iloc[te].nunique() > 1 else np.nan,
        }
        params = getattr(model, "best_params_", None)
        if params:
            row["params"] = str(params)
        inner = getattr(model, "best_score_", None)
        if inner is not None and not np.isnan(inner):
            row["inner_auc"] = float(inner)

        if conformal and cal_idx is not None:
            try:
                cp = MondrianConformal().fit(
                    model.predict_proba(X.iloc[cal_idx])[:, 1], y.iloc[cal_idx].to_numpy()
                )
            except ValueError:
                cp = None
            if cp is not None:
                up, down = cp.confidence(proba)
                conf.iloc[te, 0] = up
                conf.iloc[te, 1] = down
                sets = cp.prediction_sets(proba, alpha)
                truth = y.iloc[te].to_numpy()
                row["coverage"] = float(sets[np.arange(len(te)), truth].mean())
                row["avg_set_size"] = float(sets.sum(axis=1).mean())
        rows.append(row)
        last = (model, te)

    importance = pd.DataFrame(columns=["feature", "importance"])
    if last is not None:
        model, te = last
        sample = te if len(te) <= 4000 else np.random.default_rng(seed).choice(te, 4000, False)
        pi = permutation_importance(
            model,
            X.iloc[sample],
            y.iloc[sample],
            n_repeats=importance_repeats,
            scoring="roc_auc",
            random_state=seed,
        )
        importance = (
            pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    scored = scores.dropna()
    confidence = conf.loc[scored.index].dropna() if conformal else None
    return OOFResult(
        scores=scored,
        fold_table=pd.DataFrame(rows),
        importance=importance,
        confidence=confidence if confidence is not None and len(confidence) else None,
    )
