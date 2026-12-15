import json

import pandas as pd

from signalforge import PipelineConfig, run_pipeline
from signalforge.cli import main
from signalforge.data import make_synthetic_prices
from signalforge.export import export_all, latest_signals, watchlist


def _small():
    prices = make_synthetic_prices(n_assets=8, n_days=900, seed=11)
    cfg = PipelineConfig(n_splits=3, min_train_days=300, n_trials=5)
    return run_pipeline(prices, cfg)


def test_pipeline_end_to_end_and_exports(tmp_path):
    res = _small()
    assert not res.scores.empty
    assert res.scores.between(0, 1).all()
    assert len(res.fold_table) == 3
    assert {"sharpe_net", "deflated_sharpe", "mean_auc", "mean_ic"} <= set(res.summary)
    # all scored dates must be inside the walk-forward test region (after min_train_days)
    first_scored = res.scores.index.get_level_values("date").min()
    assert first_scored >= res.prices.index[299]

    sig = latest_signals(res)
    assert set(sig["side"]) <= {"LONG", "SHORT", "FLAT"}
    wl = watchlist(res)
    assert list(wl.columns) == ["Symbol", "Side", "Score", "Weight"]
    assert (wl["Side"] != "FLAT").all()

    paths = export_all(res, tmp_path)
    assert all(p.exists() for p in paths.values())
    payload = json.loads(paths["summary"].read_text())
    assert payload["config"]["n_trials"] == 5
    assert "Deflated Sharpe" in paths["report"].read_text()
    assert pd.read_csv(paths["watchlist"]).shape[1] == 4


def test_pipeline_is_deterministic():
    a, b = _small(), _small()
    pd.testing.assert_series_equal(a.scores, b.scores)


def test_cli_demo(tmp_path, capsys):
    code = main(["demo", "--out", str(tmp_path / "o"), "--splits", "3"])
    assert code == 0
    assert (tmp_path / "o" / "watchlist.csv").exists()
    assert "Net Sharpe" in capsys.readouterr().out
