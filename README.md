# signalforge

**Leakage-safe ML signal research, from prices to exportable signals.**
Triple-barrier labels, purged walk-forward validation, gradient boosting, a cost-aware
backtest, the Deflated Sharpe Ratio, and a dashboard, in a small, tested Python package.

[![CI](https://github.com/harshbodani/signalforge/actions/workflows/ci.yml/badge.svg)](https://github.com/harshbodani/signalforge/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> Research tooling, not investment advice. Backtests, especially on synthetic data, say
> nothing about future returns.

## Why this exists

Most "ML for trading" demos fail for boring reasons: labels that overlap in time, cross-validation
that peeks at the future, costs that are ignored, and dozens of tried variants reported as if
only one existed. signalforge is a compact reference pipeline that builds those protections in:

| Problem | What signalforge does |
|---|---|
| Overlapping labels leak across train/test | Triple-barrier labels record when each label resolves (`t1`); the cross-validator **purges** any training row whose label is unresolved at the test start, and adds an **embargo** |
| K-fold shuffles the future into training | **Expanding-window walk-forward** only: training is always strictly before testing |
| Look-ahead in the backtest | Weights set at the close of day *t* earn day *t+1*'s return (tested) |
| Free trading | Turnover-based cost model (`--cost-bps`), gross vs net Sharpe reported side by side |
| Selection bias from trying many things | **Deflated Sharpe Ratio** with an explicit `--trials` count |
| Black-box model | Permutation importance, per-fold AUC, rolling information coefficient |

## Quick start

```bash
git clone https://github.com/harshbodani/signalforge.git
cd signalforge
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"

signalforge demo                       # offline, synthetic prices, writes ./outputs
streamlit run app/dashboard.py         # interactive dashboard
pytest                                 # 16 tests
```

Use your own data:

```bash
# wide CSV (date + one column per ticker) or long CSV (date, ticker, close)
signalforge run --source csv --csv prices.csv --horizon 10 --cost-bps 5 --trials 8

# Yahoo Finance (pip install -e ".[yahoo]")
signalforge run --source yahoo --tickers AAPL MSFT GOOGL AMZN META NVDA JPM XOM --start 2015-01-01
```

Or from Python:

```python
from signalforge import PipelineConfig, run_pipeline
from signalforge.data import load_csv

res = run_pipeline(load_csv("prices.csv"), PipelineConfig(horizon=10, cost_bps=5, n_trials=8))
print(res.summary["sharpe_net"], res.summary["deflated_sharpe"])
```

## Pipeline

```mermaid
flowchart LR
    A[Prices<br/>CSV / Yahoo / synthetic] --> B[Features<br/>momentum, vol, RSI, ranks]
    A --> C[Triple-barrier labels<br/>+ resolution date t1]
    B --> D[Purged walk-forward CV]
    C --> D
    D --> E[Gradient boosting<br/>out-of-fold scores]
    E --> F[Long/short weights]
    F --> G[Cost-aware backtest]
    G --> H[Sharpe, PSR, Deflated Sharpe]
    E --> I[Export: CSV / JSON / report.md]
    F --> I
    G --> J[Streamlit dashboard]
```

| Module | Role |
|---|---|
| `data.py` | synthetic generator, CSV and Yahoo loaders, cleaning |
| `features.py` | price features, each using only data up to day *t* |
| `labels.py` | volatility-scaled triple-barrier labels with `t1` |
| `cv.py` | `PurgedWalkForward` splitter |
| `model.py` | regularised `HistGradientBoostingClassifier`, OOF scoring, permutation importance |
| `backtest.py` | score to weight conversion and the vectorised backtest |
| `metrics.py` | Sharpe, drawdown, PSR, DSR, information coefficient |
| `export.py` | signals, watchlist, weights, backtest, `report.md` |
| `app/dashboard.py` | Streamlit UI |

## Outputs

`signalforge demo` (or any `run`) writes to `outputs/`:

* `signals_latest.csv`: most recent score, side and target weight per ticker
* `watchlist.csv`: `Symbol, Side, Score, Weight` for the long and short names
* `weights_history.csv`, `backtest_daily.csv`, `cv_folds.csv`
* `summary.json` (config and metrics) and `report.md` (a short tear sheet)

## Using the signals in other tools (e.g. Fincept Terminal)

The exports are plain CSV/JSON on purpose. A desktop terminal such as
[Fincept Terminal](https://github.com/Fincept-Corporation/FinceptTerminal) can be used to
explore the names the model flags, but **this project does not assume any particular import
schema**. Check the target tool's own documentation for what its watchlist or portfolio import
expects, then rename the columns in one place: `WATCHLIST_COLUMNS` in
[`src/signalforge/export.py`](src/signalforge/export.py).

signalforge is independent of Fincept and contains none of its code (see
[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) for why: the open edition is AGPL-3.0 and its name is
trademarked).

## Concept map to *Machine Learning for Trading*

The methodology follows ideas covered in Stefan Jansen's
[*Machine Learning for Trading*](https://github.com/stefan-jansen/machine-learning-for-trading)
(3rd edition), re-implemented here from scratch:

| signalforge | Topic in the book (chapter) |
|---|---|
| `labels.py` | Defining the learning task: triple-barrier labels (7) |
| `features.py` | Financial feature engineering (8) |
| `model.py` | Gradient boosting for tabular signals (12) |
| `cv.py`, `metrics.py` | Walk-forward validation, Deflated Sharpe, multiple-testing control (6, 7, 16) |
| `backtest.py` | Strategy simulation and portfolio construction (16, 17) |
| cost model | Transaction costs (18) |

The book and its repo go much deeper (nine case studies, deep learning, causal methods, RL,
live trading). Use this project as a compact scaffold, and that one to learn the material.

## Honest limitations

* The demo prices are synthetic with a **weak planted structure**; reported numbers prove only
  that the code works.
* Daily, close-only features, a single linear cost model, no market impact, no borrow costs,
  no survivorship-bias handling for ticker lists you supply.
* The Deflated Sharpe is only as honest as your `--trials` count. Count everything you looked at.
* Yahoo data is convenient, not institutional quality.

## Roadmap ideas

* Point-in-time fundamentals and alternative data features
* Conformal prediction for position sizing
* Event-driven backtest with order-level costs
* Paper-trading adapter via a broker API

## License

MIT. See [LICENSE](LICENSE) and [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).
