"""Streamlit dashboard for signalforge.  Run:  streamlit run app/dashboard.py"""

from __future__ import annotations

import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from signalforge.data import load_csv, make_synthetic_prices
from signalforge.export import latest_signals, report_markdown
from signalforge.pipeline import PipelineConfig, run_pipeline

st.set_page_config(page_title="signalforge", page_icon="📈", layout="wide")
st.title("signalforge")
st.caption(
    "Leakage-safe ML signal research: triple-barrier labels, purged walk-forward CV, "
    "cost-aware backtest, Deflated Sharpe."
)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Data")
    source = st.radio("Prices", ["Synthetic demo", "Upload CSV"], horizontal=True)
    uploaded = None
    if source == "Synthetic demo":
        n_assets = st.slider("Assets", 6, 30, 12)
        n_days = st.slider("Days", 800, 3000, 1500, step=100)
        seed = st.number_input("Seed", 0, 9999, 7)
    else:
        uploaded = st.file_uploader("Wide CSV (date + one column per ticker) or long CSV", "csv")

    st.header("Labels")
    horizon = st.slider("Horizon (days)", 3, 30, 10)
    barrier = st.slider("Barrier width (x vol)", 0.5, 2.0, 1.0, 0.1)

    st.header("Validation")
    n_splits = st.slider("Walk-forward folds", 3, 8, 5)
    embargo = st.slider("Embargo (days)", 0, 20, 5)

    st.header("Portfolio & costs")
    top_frac = st.slider("Top/bottom fraction", 0.1, 0.5, 0.3, 0.05)
    long_only = st.checkbox("Long only", False)
    cost_bps = st.slider("Cost (bps per unit turnover)", 0.0, 30.0, 5.0, 0.5)

    st.header("Honesty about search")
    n_trials = st.number_input(
        "Variants tried before this one",
        1,
        10_000,
        1,
        help="Used by the Deflated Sharpe Ratio. Count every variant you looked at.",
    )
    run = st.button("Run pipeline", type="primary", width="stretch")


@st.cache_data(show_spinner="Running walk-forward pipeline...")
def _run(prices_key: str, prices: pd.DataFrame, cfg_dict: dict):
    return run_pipeline(prices, PipelineConfig(**cfg_dict))


def _get_prices() -> pd.DataFrame | None:
    if source == "Synthetic demo":
        return make_synthetic_prices(n_assets, n_days, int(seed))
    if uploaded is None:
        return None
    return load_csv(io.BytesIO(uploaded.getvalue()))


prices = _get_prices()
if prices is None:
    st.info("Upload a price CSV in the sidebar, or switch to the synthetic demo.")
    st.stop()

cfg = dict(
    horizon=horizon,
    barrier_mult=barrier,
    n_splits=n_splits,
    embargo_days=embargo,
    top_frac=top_frac,
    long_only=long_only,
    cost_bps=cost_bps,
    n_trials=int(n_trials),
)
if not run and "result" not in st.session_state:
    st.info("Set parameters in the sidebar, then press **Run pipeline**.")
    st.stop()
if run or "result" not in st.session_state:
    try:
        st.session_state["result"] = _run(f"{source}-{prices.shape}", prices, cfg)
    except ValueError as err:
        st.error(str(err))
        st.stop()

res = st.session_state["result"]
s = res.summary

# ----------------------------------------------------------------------------- headline
cols = st.columns(6)
cols[0].metric("Net Sharpe", f"{s['sharpe_net']:.2f}", f"gross {s['sharpe_gross']:.2f}")
cols[1].metric("CAGR (net)", f"{s['cagr'] * 100:.1f}%")
cols[2].metric("Max drawdown", f"{s['max_drawdown'] * 100:.1f}%")
cols[3].metric("Mean OOF AUC", f"{s['mean_auc']:.3f}")
cols[4].metric("Mean IC", f"{s['mean_ic']:.3f}")
cols[5].metric("Deflated Sharpe", f"{s['deflated_sharpe']:.2f}")
if s["sharpe_gross"] > 0 and s["sharpe_net"] < 0.5 * s["sharpe_gross"]:
    st.warning("Costs remove more than half of the gross Sharpe: turnover is the main enemy here.")

tab_perf, tab_model, tab_signals, tab_export = st.tabs(
    ["Performance", "Model diagnostics", "Latest signals", "Export"]
)

with tab_perf:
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
    st.caption("Positions are set at the close of day t and earn day t+1's return.")

with tab_model:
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
    st.subheader("Rolling 63-day information coefficient")
    st.plotly_chart(
        go.Figure(go.Scatter(x=res.ic.index, y=res.ic.rolling(63).mean())).update_layout(
            height=260, margin=dict(l=10, r=10, t=10, b=10)
        ),
        width="stretch",
    )

with tab_signals:
    sig = latest_signals(res)
    st.dataframe(sig, hide_index=True, width="stretch")

with tab_export:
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
