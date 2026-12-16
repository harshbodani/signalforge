"""Streamlit dashboard for signalforge.  Run:  streamlit run app/dashboard.py"""

from __future__ import annotations

import io
import sys
from pathlib import Path

# Lets the app run from a fresh clone (or Streamlit Cloud) without `pip install -e .`.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from signalforge.compare import compare_models, fold_pivot  # noqa: E402
from signalforge.costs import CostModel, capacity_analysis  # noqa: E402
from signalforge.data import (  # noqa: E402
    load_csv_market,
    make_synthetic_prices,
    make_synthetic_volume,
)
from signalforge.execution import SafetyError, plan_orders  # noqa: E402
from signalforge.export import latest_signals, report_markdown  # noqa: E402
from signalforge.markets import get_market, list_markets  # noqa: E402
from signalforge.metrics import effective_trials  # noqa: E402
from signalforge.pipeline import PipelineConfig, run_pipeline  # noqa: E402
from signalforge.risk import RiskConfig  # noqa: E402

try:
    import optuna  # noqa: F401

    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
try:
    import yfinance  # noqa: F401

    HAS_YAHOO = True
except ImportError:
    HAS_YAHOO = False

st.set_page_config(page_title="signalforge", page_icon="📈", layout="wide")
st.title("signalforge")
st.caption(
    "Leakage-safe ML signal research for any market: triple-barrier labels, purged walk-forward "
    "CV, conformal sizing, realistic costs and taxes, Deflated Sharpe. Research tool, not advice."
)

NO_MARKET = "none (flat cost)"
MARKET_NAMES = [NO_MARKET] + [m.name for m in list_markets()]

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Market")
    market_choice = st.selectbox(
        "Market preset",
        MARKET_NAMES,
        index=MARKET_NAMES.index("us_equity"),
        help="Sets bars per year, shorting rules, costs and taxes. Defaults are approximate.",
    )
    market = None if market_choice == NO_MARKET else market_choice
    spec = get_market(market)
    if spec is None:
        st.caption("252 bars/year, shorting allowed, flat cost in bps.")
    else:
        st.caption(spec.description)
    if spec is not None and not spec.can_short:
        st.caption("This market is long-only here: shorting and beta/sector neutrality are off.")

    st.header("Data")
    sources = ["Synthetic demo", "Upload CSV"] + (["Yahoo Finance"] if HAS_YAHOO else [])
    source = st.radio("Prices", sources, horizontal=True)
    uploaded, tickers_txt, start = None, "", "2015-01-01"
    if source == "Synthetic demo":
        n_assets = st.slider("Assets", 6, 30, 12)
        n_days = st.slider("Days", 800, 3000, 1500, step=100)
        seed = st.number_input("Seed", 0, 9999, 7)
    elif source == "Upload CSV":
        uploaded = st.file_uploader(
            "Wide CSV (date + a column per ticker) or long CSV (date, ticker, close[, volume])",
            "csv",
        )
    else:
        tickers_txt = st.text_input("Tickers (space separated)", "AAPL MSFT JPM XOM KO PFE")
        start = st.text_input("Start date", "2015-01-01")

    st.header("Labels & validation")
    horizon = st.slider("Horizon (bars)", 3, 30, 10)
    barrier = st.slider("Barrier width (x vol)", 0.5, 2.0, 1.0, 0.1)
    n_splits = st.slider("Walk-forward folds", 3, 8, 5)
    embargo = st.slider("Embargo (bars)", 0, 20, 5)

    st.header("Model")
    model = st.radio("Model", ["gbm", "logit"], horizontal=True)
    conformal = st.checkbox("Conformal confidence sizing", False)
    tune = st.checkbox("Tune with Optuna (nested walk-forward)", False, disabled=not HAS_OPTUNA)
    tune_trials = st.slider("Tuning trials", 4, 40, 12) if tune else 12
    news_mode = st.radio("News sentiment", ["Off", "Synthetic demo", "Upload CSV"], horizontal=True)
    news_file = (
        st.file_uploader("News CSV: timestamp, ticker, headline", "csv")
        if news_mode == "Upload CSV"
        else None
    )

    st.header("Portfolio, costs & risk")
    top_frac = st.slider("Top/bottom fraction", 0.1, 0.5, 0.3, 0.05)
    rebalance_every = st.slider("Rebalance every N bars", 1, 21, 1)
    cost_bps = st.slider(
        "Flat cost (bps/turnover, only when no market preset)", 0.0, 30.0, 5.0, 0.5
    )
    vol_target = st.slider("Volatility target (0 = off)", 0.0, 0.30, 0.0, 0.01)
    kill_dd = st.slider("Drawdown kill switch (0 = off)", 0.0, 0.30, 0.0, 0.01)
    can_short = spec.can_short if spec else True
    beta_neutral = st.checkbox("Beta neutral", False, disabled=not can_short)

    st.header("Honesty about search")
    n_trials = st.number_input(
        "Variants tried before this one",
        1,
        10_000,
        1,
        help="Used by the Deflated Sharpe Ratio. Count every variant you looked at. "
        "Tuning trials are added automatically.",
    )
    run = st.button("Run pipeline", type="primary", width="stretch")


def _get_data() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    if source == "Synthetic demo":
        p = make_synthetic_prices(n_assets, n_days, int(seed), freq=spec.freq if spec else "B")
        return p, make_synthetic_volume(p, int(seed))
    if source == "Upload CSV":
        if uploaded is None:
            return None, None
        buf = io.BytesIO(uploaded.getvalue())
        tmp = Path(st.session_state.setdefault("_tmp", "/tmp")) / "sf_upload.csv"
        tmp.write_bytes(buf.getvalue())
        return load_csv_market(tmp)
    from signalforge.data import load_yahoo_market

    tickers = tickers_txt.split()
    if not tickers:
        return None, None
    return load_yahoo_market(tickers, start, None, market)


def _risk_cfg() -> dict | None:
    r = dict(
        vol_target=vol_target or None,
        kill_drawdown=kill_dd or None,
        beta_neutral=beta_neutral and can_short,
    )
    return r if any(r.values()) else None


def _news(prices: pd.DataFrame):
    if news_mode == "Off":
        return None
    from signalforge.sentiment import (
        LexiconScorer,
        build_sentiment_features,
        make_synthetic_news,
    )

    if news_mode == "Synthetic demo":
        news = make_synthetic_news(prices)
    elif news_file is None:
        return None
    else:
        news = pd.read_csv(io.BytesIO(news_file.getvalue()), parse_dates=["timestamp"])
    return build_sentiment_features(
        news, prices, LexiconScorer(), close_time=spec.close_time if spec else "16:00"
    )


def _config(cfg_dict: dict) -> PipelineConfig:
    d = dict(cfg_dict)
    d["risk"] = RiskConfig(**d["risk"]) if d.get("risk") else None
    return PipelineConfig(**d)


@st.cache_data(show_spinner="Running walk-forward pipeline...")
def _run(prices, volume, extra, cfg_dict):
    return run_pipeline(prices, _config(cfg_dict), volume=volume, extra_features=extra)


@st.cache_data(show_spinner="Comparing models (this runs the pipeline twice)...")
def _compare(prices, volume, extra, cfg_dict):
    return compare_models(prices, _config(cfg_dict), volume=volume, extra_features=extra)


prices, volume = _get_data()
if prices is None:
    st.info("Provide prices in the sidebar, or switch to the synthetic demo.")
    st.stop()

cfg = dict(
    horizon=horizon,
    barrier_mult=barrier,
    n_splits=n_splits,
    embargo_days=embargo,
    top_frac=top_frac,
    long_only=False,
    cost_bps=cost_bps,
    n_trials=int(n_trials),
    market=market,
    model=model,
    conformal=conformal,
    tune=tune,
    tune_trials=tune_trials,
    rebalance_every=rebalance_every,
    risk=_risk_cfg(),
)
extra = _news(prices)

if not run and "result" not in st.session_state:
    st.info("Set parameters in the sidebar, then press **Run pipeline**.")
    st.stop()
if run or "result" not in st.session_state:
    try:
        st.session_state["result"] = _run(prices, volume, extra, cfg)
        st.session_state["cfg"] = cfg
    except (ValueError, ImportError) as err:
        st.error(str(err))
        st.stop()

res = st.session_state["result"]
s = res.summary
run_cfg = st.session_state["cfg"]

# ----------------------------------------------------------------------------- headline
charged = effective_trials(s["n_trials_manual"], s["n_trials_tuning"])
cols = st.columns(6)
cols[0].metric("Net Sharpe", f"{s['sharpe_net']:.2f}", f"gross {s['sharpe_gross']:.2f}")
cols[1].metric("CAGR (net)", f"{s['cagr'] * 100:.1f}%")
cols[2].metric("Max drawdown", f"{s['max_drawdown'] * 100:.1f}%")
cols[3].metric("Mean OOF AUC", f"{s['mean_auc']:.3f}")
cols[4].metric("Mean IC", f"{s['mean_ic']:.3f}")
cols[5].metric(
    "Deflated Sharpe",
    f"{s['deflated_sharpe']:.2f}",
    f"{charged} trials charged",
    delta_color="off",
)
if s["sharpe_gross"] > 0 and s["sharpe_net"] < 0.5 * s["sharpe_gross"]:
    st.warning("Costs remove more than half of the gross Sharpe: turnover is the main enemy here.")
if charged > 1 and s["deflated_sharpe"] < 0.9:
    st.info("Deflated Sharpe below 0.9: after counting the search, the result is not convincing.")

tabs = st.tabs(
    [
        "Performance",
        "Model diagnostics",
        "Model comparison",
        "Costs & capacity",
        "Latest signals",
        "Orders (dry run)",
        "Export",
    ]
)

with tabs[0]:
    bt = res.backtest
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05
    )
    fig.add_trace(go.Scatter(x=bt.index, y=bt["equity"], name="Net equity"), row=1, col=1)
    gross_eq = (1 + bt["gross"]).cumprod()
    fig.add_trace(
        go.Scatter(x=bt.index, y=gross_eq, name="Gross equity", line=dict(dash="dot")), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=bt.index, y=bt["drawdown"], name="Drawdown", fill="tozeroy"), row=2, col=1
    )
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), legend_orientation="h")
    st.plotly_chart(fig, width="stretch")
    st.caption("Positions are set at the close of bar t and earn bar t+1's return.")
    if "conformal_coverage" in s:
        st.caption(f"Conformal empirical coverage: {s['conformal_coverage']:.2f}")

with tabs[1]:
    left, right = st.columns(2)
    with left:
        st.subheader("Out-of-fold AUC by fold")
        st.dataframe(res.fold_table, hide_index=True, width="stretch")
        st.caption("Around 0.50 means no skill. Real signals in daily data are usually faint.")
    with right:
        st.subheader("Permutation importance (last fold)")
        imp = res.importance.head(10).iloc[::-1]
        st.plotly_chart(
            go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h")).update_layout(
                height=340, margin=dict(l=10, r=10, t=10, b=10)
            ),
            width="stretch",
        )
    st.subheader("Rolling 63-bar information coefficient")
    st.plotly_chart(
        go.Figure(go.Scatter(x=res.ic.index, y=res.ic.rolling(63).mean())).update_layout(
            height=260, margin=dict(l=10, r=10, t=10, b=10)
        ),
        width="stretch",
    )

with tabs[2]:
    st.write(
        "Same data, labels, folds and costs; only the model differs. Both models are charged "
        "as extra strategy variants in the Deflated Sharpe."
    )
    if st.button("Compare logistic baseline vs gradient boosting"):
        st.session_state["comp"] = _compare(prices, volume, extra, run_cfg)
    comp = st.session_state.get("comp")
    if comp is not None:
        st.dataframe(comp.summary.round(3), width="stretch")
        c1, c2 = st.columns(2)
        c1.subheader("AUC by fold")
        c1.dataframe(fold_pivot(comp, "auc").round(3), width="stretch")
        c2.subheader("Net Sharpe by fold")
        c2.dataframe(fold_pivot(comp, "sharpe_net").round(2), width="stretch")
        st.caption(f"Deflated Sharpe charged {comp.n_trials_charged} trials.")

with tabs[3]:
    keys = [k for k in s if k.startswith("annual_")]
    st.subheader("Annual cost components (fraction of capital)")
    st.dataframe(pd.DataFrame({k.removeprefix("annual_"): [s[k]] for k in keys}), width="stretch")
    st.caption(f"Average gross exposure {s['avg_gross_exposure']:.2f}x. Impact uses a sqrt law.")
    capitals = [1e5, 1e6, 1e7, 1e8, 1e9]
    cm = (spec.cost_model() if spec else None) or CostModel()
    cap = capacity_analysis(prices, res.weights, cm, capitals, volume).reset_index()
    st.subheader("Capacity: net Sharpe as capital grows")
    st.dataframe(cap.round(3), hide_index=True, width="stretch")
    st.caption(
        "Where the participation column is large the size cannot realistically be executed. "
        "Synthetic volume is made up; use real volume for real conclusions."
    )

with tabs[4]:
    sig = latest_signals(res)
    st.dataframe(sig, hide_index=True, width="stretch")

with tabs[5]:
    st.write(
        "Turns today's target weights into share quantities. **Nothing is sent from here.** "
        "Use the command line (`signalforge orders ... --submit`) for Alpaca paper trading."
    )
    capital = st.number_input("Account capital", 1_000.0, 1e9, 100_000.0, step=10_000.0)
    fractional = st.checkbox("Fractional shares", False)
    lot = st.number_input("Lot size", 1, 10_000, 1)
    try:
        plan = plan_orders(latest_signals(res), capital, lot_size=int(lot), fractional=fractional)
        st.dataframe(plan.round(2), hide_index=True, width="stretch")
        st.download_button(
            "Download orders.csv", plan.to_csv(index=False), "orders.csv", "text/csv"
        )
    except SafetyError as err:
        st.error(f"Safety cap: {err}")

with tabs[6]:
    st.download_button(
        "Download signals_latest.csv",
        latest_signals(res).to_csv(index=False),
        "signals_latest.csv",
        "text/csv",
    )
    st.download_button(
        "Download backtest_daily.csv", res.backtest.to_csv(), "backtest_daily.csv", "text/csv"
    )
    st.download_button("Download report.md", report_markdown(res), "report.md", "text/markdown")
