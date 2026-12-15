"""Gradient-boosted classifier and out-of-fold (OOF) prediction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from signalforge.cv import PurgedWalkForward


def make_model(seed: int = 0) -> HistGradientBoostingClassifier:
    """Shallow, regularised boosting: finance data is noisy, so keep capacity low."""
    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=seed,
    )


@dataclass
class OOFResult:
    scores: pd.Series  # P(y=1) for test rows only, indexed by (date, ticker)
    fold_table: pd.DataFrame  # per-fold AUC / sample counts / date range
    importance: pd.DataFrame  # permutation importance on the last fold


def oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    cv: PurgedWalkForward,
    model_factory: Callable[[], HistGradientBoostingClassifier] = make_model,
    importance_repeats: int = 3,
    seed: int = 0,
) -> OOFResult:
    """Train on each purged walk-forward fold and score its test block."""
    scores = pd.Series(np.nan, index=X.index, name="score")
    rows = []
    last = None

    for k, (tr, te) in enumerate(cv.split(X.index, t1.to_numpy())):
        if len(tr) == 0 or len(te) == 0 or y.iloc[tr].nunique() < 2:
            continue
        model = model_factory()
        model.fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[te])[:, 1]
        scores.iloc[te] = proba

        auc = roc_auc_score(y.iloc[te], proba) if y.iloc[te].nunique() > 1 else np.nan
        dates = X.index.get_level_values("date")
        rows.append(
            {
                "fold": k + 1,
                "train_rows": len(tr),
                "test_rows": len(te),
                "test_start": dates[te].min().date(),
                "test_end": dates[te].max().date(),
                "auc": auc,
            }
        )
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

    return OOFResult(scores=scores.dropna(), fold_table=pd.DataFrame(rows), importance=importance)
