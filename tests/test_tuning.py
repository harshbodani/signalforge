import numpy as np
import pandas as pd
import pytest

pytest.importorskip("optuna")

from signalforge import PipelineConfig, run_pipeline  # noqa: E402
from signalforge.cv import PurgedWalkForward  # noqa: E402
from signalforge.data import make_synthetic_prices  # noqa: E402
from signalforge.features import build_features  # noqa: E402
from signalforge.labels import triple_barrier_labels  # noqa: E402
from signalforge.metrics import effective_trials  # noqa: E402
from signalforge.model import oof_predictions  # noqa: E402
from signalforge.tuning import TunedFitter  # noqa: E402


@pytest.fixture(scope="module")
def dataset():
    prices = make_synthetic_prices(n_assets=8, n_days=900, seed=11)
    data = (
        build_features(prices)
        .join(triple_barrier_labels(prices, 10)[["y", "t1"]], how="inner")
        .dropna()
    )
    X = data.drop(columns=["y", "t1"])
    return prices, X, data["y"].astype(int), data["t1"]


def test_tuner_never_sees_the_outer_test_block(dataset):
    _, X, y, t1 = dataset
    inner = TunedFitter("gbm", n_trials=2, seed=0)
    seen = []

    def spy(Xtr, ytr, t1tr):
        seen.append((Xtr.index.get_level_values("date").max(), pd.DatetimeIndex(t1tr).max()))
        return inner(Xtr, ytr, t1tr)

    cv = PurgedWalkForward(n_splits=3, min_train_days=300, embargo_days=5)
    res = oof_predictions(X, y, t1, cv, fitter=spy, importance_repeats=1)
    starts = pd.to_datetime(res.fold_table["test_start"])
    assert len(seen) == len(starts) == 3
    for (last_row, last_label_end), test_start in zip(seen, starts, strict=True):
        assert last_row < test_start
        assert last_label_end < test_start  # even the label horizons stay out of the test block


def test_tuned_params_lie_in_the_search_space_and_are_reproducible(dataset):
    _, X, y, t1 = dataset
    cut = X.index.get_level_values("date").unique()[500]
    mask = X.index.get_level_values("date") < cut
    a = TunedFitter("gbm", n_trials=4, seed=3)(X[mask], y[mask], t1[mask])
    b = TunedFitter("gbm", n_trials=4, seed=3)(X[mask], y[mask], t1[mask])
    assert a.best_params_ == b.best_params_
    p = a.best_params_
    assert 2 <= p["max_depth"] <= 5 and 0.01 <= p["learning_rate"] <= 0.2
    assert 50 <= p["min_samples_leaf"] <= 400
    assert 0.0 < a.best_score_ <= 1.0
    proba = a.predict_proba(X[mask].iloc[:20])
    assert proba.shape == (20, 2)


def test_logit_tuning_works(dataset):
    _, X, y, t1 = dataset
    mask = X.index.get_level_values("date") < X.index.get_level_values("date").unique()[500]
    est = TunedFitter("logit", n_trials=3, seed=0)(X[mask], y[mask], t1[mask])
    assert 1e-3 <= est.best_params_["C"] <= 10.0


def test_tiny_training_window_falls_back_to_defaults(dataset):
    _, X, y, t1 = dataset
    mask = X.index.get_level_values("date") < X.index.get_level_values("date").unique()[70]
    fitter = TunedFitter("gbm", n_trials=3)
    est = fitter(X[mask], y[mask], t1[mask])
    assert est.best_params_ == {} and fitter.history[-1]["tuned"] is False


def test_tuning_trials_are_charged_to_the_deflated_sharpe(dataset):
    prices, *_ = dataset
    base = dict(n_splits=3, min_train_days=300, model="logit", n_trials=2)
    plain = run_pipeline(prices, PipelineConfig(**base))
    tuned = run_pipeline(prices, PipelineConfig(tune=True, tune_trials=5, **base))
    assert plain.summary["n_trials_assumed"] == 2
    assert tuned.summary["n_trials_assumed"] == effective_trials(2, 5) == 10
    assert tuned.summary["n_trials_tuning"] == 5 and tuned.summary["n_trials_manual"] == 2
    assert {"params", "inner_auc"} <= set(tuned.fold_table.columns)
    # same returns would score no better once more trials are charged
    assert tuned.summary["deflated_sharpe"] <= tuned.summary["psr_vs_zero"] + 1e-12
    assert np.isfinite(tuned.summary["sharpe_net"])
