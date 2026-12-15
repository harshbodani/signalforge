import numpy as np
import pandas as pd
import pytest

from signalforge.backtest import run_backtest, scores_to_weights
from signalforge.cv import PurgedWalkForward
from signalforge.data import clean_prices, load_csv, make_synthetic_prices
from signalforge.features import build_features
from signalforge.labels import triple_barrier_labels
from signalforge.metrics import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe


@pytest.fixture(scope="module")
def prices():
    return make_synthetic_prices(n_assets=6, n_days=700, seed=3)


def test_synthetic_prices_are_reproducible_and_positive(prices):
    again = make_synthetic_prices(n_assets=6, n_days=700, seed=3)
    pd.testing.assert_frame_equal(prices, again)
    assert (prices > 0).all().all()


def test_features_use_only_past_data(prices):
    """Changing future prices must not change features computed for earlier dates."""
    cut = prices.index[400]
    base = build_features(prices)
    altered = prices.copy()
    altered.loc[altered.index > cut] *= 1.7
    new = build_features(altered)
    # cross-sectional rank features are per-date, so they are also safe
    before = base.loc[base.index.get_level_values("date") <= cut]
    after = new.loc[new.index.get_level_values("date") <= cut]
    pd.testing.assert_frame_equal(before, after)


def test_labels_resolve_after_they_start(prices):
    labels = triple_barrier_labels(prices, horizon=10)
    dates = labels.index.get_level_values("date")
    assert (pd.DatetimeIndex(labels["t1"]) > dates).all()
    assert set(labels["side"].unique()) <= {-1, 0, 1}
    assert set(labels["y"].unique()) <= {0, 1}
    # no label may look beyond the horizon in business days
    gap = (pd.DatetimeIndex(labels["t1"]) - dates).days
    assert gap.max() <= 10 * 7 / 5 + 4


def test_labels_hit_upper_barrier_on_a_known_path():
    idx = pd.bdate_range("2020-01-01", periods=60)
    # tiny noise then a big jump up on day 40
    p = np.full(60, 100.0)
    p += np.linspace(0, 0.5, 60) * np.where(np.arange(60) % 2 == 0, 1, -1)
    p[40:] *= 1.2
    df = pd.DataFrame({"A": p}, index=idx)
    lab = triple_barrier_labels(df, horizon=10, barrier_mult=1.0, vol_window=21)
    row = lab.xs("A", level="ticker").loc[idx[35]]
    assert row["side"] == 1 and row["y"] == 1


def test_purged_cv_has_no_overlap_or_leakage(prices):
    feats = build_features(prices)
    labels = triple_barrier_labels(prices, horizon=10)
    data = feats.join(labels[["y", "t1"]], how="inner").dropna()
    cv = PurgedWalkForward(n_splits=4, min_train_days=200, embargo_days=5)
    dates = pd.DatetimeIndex(data.index.get_level_values("date"))
    t1 = pd.DatetimeIndex(data["t1"])
    n_folds = 0
    for tr, te in cv.split(data.index, data["t1"].to_numpy()):
        n_folds += 1
        assert len(np.intersect1d(tr, te)) == 0
        test_start = dates[te].min()
        assert dates[tr].max() < test_start  # walk-forward
        assert t1[tr].max() < test_start  # purged: no label peeks into the test block
    assert n_folds == 4


def test_cv_rejects_too_little_history():
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=50), ["A"]], names=["date", "ticker"]
    )
    with pytest.raises(ValueError):
        list(PurgedWalkForward(5, 252, 5).split(idx, np.array(idx.get_level_values("date"))))


def test_weights_have_unit_gross_and_zero_net(prices):
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product(
        [prices.index[100:120], prices.columns], names=["date", "ticker"]
    )
    scores = pd.Series(rng.random(len(idx)), index=idx)
    w = scores_to_weights(scores, top_frac=0.34)
    assert np.allclose(w.abs().sum(axis=1), 1.0)
    assert np.allclose(w.sum(axis=1), 0.0)
    lo = scores_to_weights(scores, top_frac=0.34, long_only=True)
    assert (lo >= 0).all().all() and np.allclose(lo.sum(axis=1), 1.0)


def test_costs_reduce_net_returns(prices):
    rng = np.random.default_rng(1)
    idx = pd.MultiIndex.from_product(
        [prices.index[100:300], prices.columns], names=["date", "ticker"]
    )
    w = scores_to_weights(pd.Series(rng.random(len(idx)), index=idx), top_frac=0.34)
    free = run_backtest(prices, w, cost_bps=0)
    paid = run_backtest(prices, w, cost_bps=20)
    assert paid["net"].sum() < free["net"].sum()
    assert np.allclose(free["net"], free["gross"])


def test_backtest_does_not_trade_on_same_day_information(prices):
    """A weight set on day t must not earn day t's own return."""
    day = prices.index[150]
    w = pd.DataFrame(0.0, index=prices.index[100:200], columns=prices.columns)
    w.loc[day, prices.columns[0]] = 1.0
    bt = run_backtest(prices, w, cost_bps=0)
    assert bt.loc[day, "gross"] == pytest.approx(0.0)
    nxt = prices.index[151]
    expected = prices[prices.columns[0]].pct_change().loc[nxt]
    assert bt.loc[nxt, "gross"] == pytest.approx(expected)


def test_deflated_sharpe_gets_stricter_with_more_trials():
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0.0006, 0.01, 1000))
    one = deflated_sharpe(r, n_trials=1)
    many = deflated_sharpe(r, n_trials=500)
    assert many < one
    assert 0 <= many <= 1 and 0 <= one <= 1
    assert expected_max_sharpe(100, 0.001) > expected_max_sharpe(10, 0.001) > 0


def test_probabilistic_sharpe_extremes():
    rng = np.random.default_rng(2)
    good = pd.Series(rng.normal(0.003, 0.005, 800))
    bad = pd.Series(rng.normal(-0.003, 0.005, 800))
    assert probabilistic_sharpe(good) > 0.99
    assert probabilistic_sharpe(bad) < 0.01


def test_load_csv_wide_and_long(tmp_path, prices):
    wide = prices.iloc[:50].copy()
    p1 = tmp_path / "wide.csv"
    wide.rename_axis("Date").to_csv(p1)
    pd.testing.assert_frame_equal(load_csv(p1), wide, check_freq=False, atol=1e-9)

    long = (
        wide.rename_axis("date")
        .reset_index()
        .melt(id_vars="date", var_name="ticker", value_name="close")
    )
    p2 = tmp_path / "long.csv"
    long.to_csv(p2, index=False)
    got = load_csv(p2)
    assert got.shape == wide.shape


def test_clean_prices_needs_enough_tickers():
    p = make_synthetic_prices(n_assets=2, n_days=400)
    with pytest.raises(ValueError):
        clean_prices(p)
