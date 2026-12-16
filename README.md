# signalforge

**Leakage-safe ML signal research for any market, from prices to exportable signals and paper orders.**
Triple-barrier labels, purged walk-forward validation, a logistic baseline next to gradient
boosting, conformal position sizing, a cost-and-tax model, risk overlays, Optuna tuning that is
charged to the Deflated Sharpe, news-sentiment features, an Alpaca paper-trading adapter and a
Streamlit dashboard, in a small, tested Python package.

[![CI](https://github.com/harshbodani/signalforge/actions/workflows/ci.yml/badge.svg)](https://github.com/harshbodani/signalforge/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> Research tooling, not investment advice. Backtests, and especially backtests on the built-in
> synthetic data, say nothing about future returns.

## Why this exists

Most "ML for trading" demos fail for boring reasons: labels that overlap in time, cross-validation
that peeks at the future, costs that are ignored, and dozens of tried variants reported as if
only one existed. signalforge builds those protections in.

| Problem | What signalforge does |
|---|---|
| Overlapping labels leak across train/test | Triple-barrier labels record when each label resolves (`t1`); the validator **purges** training rows whose label is unresolved at the test start and adds an **embargo** |
| K-fold shuffles the future into training | **Expanding-window walk-forward** only |
| Look-ahead in the backtest | Weights set at the close of bar *t* earn bar *t+1*'s return (tested) |
| Free trading | Half-spread, commission, square-root market impact, market-specific taxes, short borrow/funding; gross vs net Sharpe side by side |
| "Does boosting even help?" | `signalforge compare`: logistic baseline vs gradient boosting, fold by fold |
| Selection bias | **Deflated Sharpe Ratio**; Optuna trials and compared models are added to the trial count automatically |
| Over-sizing weak signals | **Mondrian conformal prediction** scales positions by confidence |
| Works only on US stocks | **Market presets**: calendars, shorting rules, taxes, costs (table below) |

## Quick start

```bash
git clone https://github.com/harshbodani/signalforge.git
cd signalforge
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]"            # or ".[dashboard,dev]" for a lighter install

signalforge markets                # list market presets
signalforge demo                   # offline synthetic prices, writes ./outputs
streamlit run app/dashboard.py     # interactive dashboard
pytest
```

## Any market

`--market` picks a preset. Everything downstream (annualisation, shorting, costs, taxes,
Yahoo ticker suffix, the news cut-off time) follows from it.

| Preset | Bars/yr | Shorting | Notes |
|---|---|---|---|
| `us_equity` | 252 | yes | NYSE/Nasdaq |
| `india_equity` | 250 | no (delivery) | NSE/BSE, `.NS`; sell-side STT and buy-side stamp duty |
| `uk_equity` | 252 | yes | LSE, `.L`; 0.5% stamp duty on purchases |
| `hk_equity` | 247 | yes | HKEX, `.HK`; stamp duty both sides |
| `jp_equity` | 245 | yes | TSE, `.T` |
| `crypto_spot` | 365 | no | 24/7 calendar, `-USD` |
| `crypto_perp` | 365 | yes | funding charged on shorts |
| `forex` | 260 | yes | `=X`, spread-dominated |
| `generic` | 252 | yes | neutral defaults |

Add your own with `signalforge.markets.register_market(MarketSpec(...))`, or override any
cost number with a `CostModel`.

**Check the numbers.** Tax and fee defaults are approximate and rates change. Verify them with
your broker before trusting a net result. A taxed market makes this matter: in the UK preset a
daily-rebalanced strategy can look fine gross and lose money net, and `--rebalance-every 10`
is the usual fix.

```bash
signalforge run --source yahoo --market india_equity --tickers RELIANCE TCS INFY HDFCBANK ITC ...
signalforge run --source yahoo --market uk_equity --tickers SHEL BP HSBA ULVR AZN ... --rebalance-every 10
signalforge run --source yahoo --market crypto_spot --tickers BTC ETH SOL ADA ...
signalforge run --source csv --csv prices.csv --market jp_equity   # wide or long CSV
```

Mixed calendars (for example stocks plus crypto) are aligned with `align_business_days`. A
long-format CSV with a `volume` column enables volume-based impact and capacity analysis.

## Features

```bash
signalforge run     --source csv --csv prices.csv --market us_equity \
                    --model gbm --conformal --tune --tune-trials 12 \
                    --vol-target 0.10 --kill-dd 0.08 --beta-neutral \
                    --rebalance-every 5 --news headlines.csv --trials 3
signalforge compare --synthetic --market us_equity     # logistic vs boosting
signalforge capacity --synthetic --capitals 1e6 1e8 1e9
signalforge orders  --signals outputs/signals_latest.csv --capital 100000    # dry run
```

- **Models**: HistGradientBoosting and a standardised logistic baseline, scored out of fold.
- **Conformal sizing**: class-conditional split-conformal p-values become a confidence in [floor, 1].
- **Costs**: `CostModel` with spread, commission, sqrt-law impact, buy/sell taxes, borrow.
  `capacity` shows how net Sharpe decays with capital and how often a trade would exceed a
  participation cap, which is a sign it could not be executed.
- **Risk overlays**: volatility target, drawdown kill switch, beta neutral, sector neutral.
  Long-only markets reject the neutrality overlays instead of silently ignoring them.
- **Tuning**: nested walk-forward Optuna (inner purged CV per outer fold). Trials are multiplied
  into the Deflated Sharpe.
- **News sentiment**: a transparent lexicon scorer (or FinBERT via `.[nlp]`). Headlines after
  the market close roll to the next bar so sentiment never leaks backwards.
- **Orders**: broker-agnostic order table with lot sizes, fractional shares and hard safety caps.

### Paper trading (Alpaca)

```bash
pip install -e ".[broker]"
export ALPACA_API_KEY_ID=...        # PAPER keys only
export ALPACA_API_SECRET_KEY=...
signalforge orders --signals outputs/signals_latest.csv --capital 100000 --submit
```

The adapter refuses any host other than `paper-api.alpaca.markets`, reads keys from the
environment, is a dry run unless `--submit` is given, never retries a failed order, and tags
orders so a re-run on the same day cannot double-submit. **It is tested against a fake HTTP
session, not against Alpaca's servers**, so try it on a paper account and read the output.
Alpaca is a US broker; for other markets use the order table directly.

## Dashboard

`streamlit run app/dashboard.py` exposes every option above, plus model comparison, costs and
capacity, and an order table (dry run only).

**Deploy free on Streamlit Community Cloud:** sign in at share.streamlit.io with GitHub,
choose *New app*, repository `harshbodani/signalforge`, branch `main`, main file
`app/dashboard.py`, and deploy. `requirements.txt` is already in the repo.

## Pipeline

```mermaid
flowchart LR
    A[Prices + volume<br/>CSV / Yahoo / synthetic] --> B[Features]
    N[News] --> S[Sentiment features] --> B
    A --> C[Triple-barrier labels + t1]
    B --> D[Purged walk-forward CV<br/>optional nested Optuna]
    C --> D
    D --> E[logit / GBM scores]
    E --> K[Conformal confidence]
    E --> F[Weights]
    K --> F
    F --> R[Risk overlays]
    R --> G[Backtest with costs and taxes]
    G --> H[Sharpe, PSR, Deflated Sharpe]
    E --> I[Export / orders]
    G --> J[Dashboard]
```

| Module | Role |
|---|---|
| `data` | CSV/Yahoo loaders, calendar alignment, synthetic data |
| `markets` | Market presets and ticker normalisation |
| `features`, `labels`, `cv` | Features, triple-barrier labels, purged walk-forward |
| `model`, `tuning`, `conformal` | Models, nested Optuna, conformal sizing |
| `costs`, `backtest`, `risk` | Cost/tax model, backtest, overlays |
| `metrics`, `compare` | Sharpe/PSR/DSR, model comparison |
| `sentiment` | Lexicon/FinBERT scoring, leak-safe alignment |
| `export`, `execution`, `cli` | Signals/watchlist, order planner and Alpaca paper adapter, CLI |

## What the synthetic experiments showed (and what they did not)

On the built-in synthetic prices (random with weak planted structure), the logistic baseline beat
boosting (mean AUC 0.544 vs 0.526), conformal sizing helped one model and hurt the other, and
Optuna tuning made boosting *worse* out of fold while the Deflated Sharpe fell sharply once the
trials were charged. That is the point of the project: the tooling shows when extra machinery does
not earn its keep. These runs say nothing about real markets. Run it on real data before
believing any of it.

## Limitations

- No survivorship-bias or corporate-action handling beyond Yahoo's adjusted closes.
- Cost and tax defaults are approximate and not tax advice.
- Impact uses a simple sqrt law and daily volume; it is not an execution simulator.
- Sentiment on real news depends on your headline source and timestamps.
- The Alpaca adapter is untested against the live paper API.

## Credits and licence

MIT licensed (see `LICENSE`). Methodology is inspired by the public ideas in
[Fincept Terminal](https://github.com/Fincept-Corporation/FinceptTerminal) and
[Machine Learning for Trading](https://github.com/stefan-jansen/machine-learning-for-trading);
no code was copied from either. See `ACKNOWLEDGEMENTS.md`.
