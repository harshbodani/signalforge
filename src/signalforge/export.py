"""Write results as plain CSV / JSON / Markdown.

These are deliberately generic, tool-agnostic files. If another application (a desktop
terminal, a spreadsheet, a broker tool) needs different column names, change them in ONE place:
``WATCHLIST_COLUMNS`` below. Check the target application's own import documentation for the
exact format it expects; this module does not assume any particular vendor's schema.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from signalforge.pipeline import PipelineResult

# Output column name -> internal field. Edit the keys to match whatever you import into.
WATCHLIST_COLUMNS = {"Symbol": "ticker", "Side": "side", "Score": "score", "Weight": "weight"}


def latest_signals(result: PipelineResult) -> pd.DataFrame:
    """Most recent date's score and target weight for every ticker."""
    last = result.scores.index.get_level_values("date").max()
    scores = result.scores.xs(last, level="date")
    weights = result.weights.loc[last].reindex(scores.index).fillna(0.0)
    df = pd.DataFrame({"score": scores, "weight": weights})
    df["price"] = result.prices.loc[last].reindex(scores.index)
    df["side"] = df["weight"].apply(lambda w: "LONG" if w > 0 else ("SHORT" if w < 0 else "FLAT"))
    df.index.name = "ticker"
    df = df.reset_index().sort_values("score", ascending=False)
    df.insert(0, "date", last.date().isoformat())
    return df.reset_index(drop=True)


def watchlist(result: PipelineResult) -> pd.DataFrame:
    sig = latest_signals(result)
    sig = sig[sig["side"] != "FLAT"]
    out = sig[list(WATCHLIST_COLUMNS.values())].copy()
    out.columns = list(WATCHLIST_COLUMNS.keys())
    return out


def report_markdown(result: PipelineResult) -> str:
    s = result.summary
    cfg = result.config
    pct = lambda v: f"{v * 100:.2f}%"  # noqa: E731
    lines = [
        "# signalforge tear sheet",
        "",
        f"- Universe: {result.prices.shape[1]} tickers, "
        f"{result.prices.index.min().date()} to {result.prices.index.max().date()}",
        f"- Label: triple barrier, horizon {cfg.horizon}d, width {cfg.barrier_mult} x vol",
        f"- CV: {cfg.n_splits}-fold purged walk-forward, embargo {cfg.embargo_days}d",
        f"- Costs: {cfg.cost_bps} bps per unit turnover; trials assumed for DSR: {cfg.n_trials}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Net Sharpe | {s['sharpe_net']:.2f} |",
        f"| Gross Sharpe | {s['sharpe_gross']:.2f} |",
        f"| CAGR (net) | {pct(s['cagr'])} |",
        f"| Annual vol | {pct(s['ann_vol'])} |",
        f"| Max drawdown | {pct(s['max_drawdown'])} |",
        f"| Avg daily turnover | {s['avg_daily_turnover']:.3f} |",
        f"| Mean OOF AUC | {s['mean_auc']:.3f} |",
        f"| Mean IC | {s['mean_ic']:.4f} |",
        f"| Probabilistic Sharpe (vs 0) | {s['psr_vs_zero']:.2f} |",
        f"| Deflated Sharpe | {s['deflated_sharpe']:.2f} |",
        "",
        "Past or simulated performance is not indicative of future results. "
        "This is research tooling, not investment advice.",
    ]
    return "\n".join(lines) + "\n"


def export_all(result: PipelineResult, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "signals": out / "signals_latest.csv",
        "watchlist": out / "watchlist.csv",
        "weights": out / "weights_history.csv",
        "backtest": out / "backtest_daily.csv",
        "folds": out / "cv_folds.csv",
        "summary": out / "summary.json",
        "report": out / "report.md",
    }
    latest_signals(result).to_csv(paths["signals"], index=False)
    watchlist(result).to_csv(paths["watchlist"], index=False)
    result.weights.to_csv(paths["weights"], index_label="date")
    result.backtest.to_csv(paths["backtest"], index_label="date")
    result.fold_table.to_csv(paths["folds"], index=False)
    payload = {"config": result.config.to_dict(), "summary": result.summary}
    paths["summary"].write_text(json.dumps(payload, indent=2, default=str))
    paths["report"].write_text(report_markdown(result))
    return paths
