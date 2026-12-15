import numpy as np
import pandas as pd
import pytest

from signalforge import PipelineConfig, run_pipeline
from signalforge.backtest import apply_confidence, scores_to_weights
from signalforge.compare import compare_models, fold_pivot
from signalforge.conformal import MondrianConformal, confidence_to_scale
from signalforge.data import make_synthetic_prices
from signalforge.metrics import effective_trials


@pytest.fixture(scope="module")
def prices():
    return make_synthetic_prices(n_assets=8, n_days=900, seed=11)


def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 6000)
    y = (rng.random(6000) < p).astype(int)  # perfectly calibrated probabilities
    cp = MondrianConformal().fit(p[:3000], y[:3000])
    sets = cp.prediction_sets(p[3000:], alpha=0.2)
    coverage = sets[np.arange(3000), y[3000:]].mean()
    assert 0.77 <= coverage <= 0.88
    for c in (0, 1):  # class-conditional coverage
        m = y[3000:] == c
        assert sets[m, c].mean() >= 0.77


def test_conformal_confidence_is_monotone_in_probability():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p).astype(int)
    cp = MondrianConformal().fit(p, y)
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    up, down = cp.confidence(grid)
    assert np.all(np.diff(up) >= 0) and np.all(np.diff(down) <= 0)
    assert np.all((up >= 0) & (up <= 1))


def test_conformal_needs_enough_calibration_data():
    with pytest.raises(ValueError):
        MondrianConformal().fit(np.array([0.4, 0.6, 0.5]), np.array([0, 1, 1]))


def test_confidence_to_scale_bounds():
    s = confidence_to_scale(np.array([0.0, 0.5, 0.75, 1.0]), floor=0.5)
    assert list(s) == [0.0, 0.0, 0.5, 1.0]


def test_apply_confidence_drops_unsure_names(prices):
    idx = pd.MultiIndex.from_product(
        [prices.index[300:310], prices.columns], names=["date", "ticker"]
    )
    rng = np.random.default_rng(3)
    w = scores_to_weights(pd.Series(rng.random(len(idx)), index=idx), top_frac=0.25)
    conf = pd.DataFrame({"conf_up": 0.4, "conf_down": 0.4}, index=idx)
    assert np.allclose(apply_confidence(w, conf, floor=0.5).to_numpy(), 0.0)
    conf[:] = 1.0
    assert np.allclose(apply_confidence(w, conf, floor=0.5).to_numpy(), w.to_numpy())


def test_pipeline_with_conformal_sizing(prices):
    cfg = PipelineConfig(n_splits=3, min_train_days=300, conformal=True)
    res = run_pipeline(prices, cfg)
    assert res.confidence is not None
    assert ((res.confidence >= 0) & (res.confidence <= 1)).all().all()
    assert {"coverage", "avg_set_size"} <= set(res.fold_table.columns)
    assert res.summary["avg_gross_exposure"] < 1.0
    assert 0.5 < res.summary["conformal_coverage"] <= 1.0


def test_compare_models_table_and_trial_charge(prices):
    cfg = PipelineConfig(n_splits=3, min_train_days=300, n_trials=2)
    comp = compare_models(prices, cfg, models=("logit", "gbm"))
    assert list(comp.summary.index) == ["logit", "gbm"]
    assert comp.n_trials_charged == effective_trials(2, 1, 2) == 4
    assert comp.results["gbm"].summary["n_trials_assumed"] == 4
    assert fold_pivot(comp, "auc").shape == (3, 2)
    assert fold_pivot(comp, "sharpe_net").notna().all().all()


def test_unknown_model_is_rejected(prices):
    with pytest.raises(ValueError):
        run_pipeline(prices, PipelineConfig(model="nope", n_splits=3, min_train_days=300))
