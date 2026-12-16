"""Head-to-head model comparison: does the fancy model beat the baseline?"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from signalforge.metrics import effective_trials, sharpe
from signalforge.pipeline import PipelineConfig, PipelineResult, run_pipeline


@dataclass
class ComparisonResult:
    summary: pd.DataFrame  # one row per model
    folds: pd.DataFrame  # one row per (model, fold): AUC and net Sharpe
    results: dict[str, PipelineResult]
    n_trials_charged: int


def compare_models(
    prices: pd.DataFrame,
    cfg: PipelineConfig | None = None,
    models: tuple[str, ...] = ("logit", "gbm"),
    **pipeline_kwargs,
) -> ComparisonResult:
    """Run the identical pipeline for each model and tabulate fold-level results.

    Every model compared counts as one more strategy variant, so the Deflated Sharpe of each
    row is charged ``n_trials x len(models)`` trials.
    """
    cfg = cfg or PipelineConfig()
    charged = effective_trials(cfg.n_trials, 1, len(models))
    results: dict[str, PipelineResult] = {}
    summary_rows, fold_rows = [], []

    for name in models:
        res = run_pipeline(prices, replace(cfg, model=name, n_trials=charged), **pipeline_kwargs)
        results[name] = res
        s = res.summary
        summary_rows.append(
            {
                "model": name,
                "mean_auc": s["mean_auc"],
                "auc_std": float(res.fold_table["auc"].std()),
                "mean_ic": s["mean_ic"],
                "sharpe_net": s["sharpe_net"],
                "sharpe_gross": s["sharpe_gross"],
                "cagr": s["cagr"],
                "max_drawdown": s["max_drawdown"],
                "deflated_sharpe": s["deflated_sharpe"],
            }
        )
        net = res.backtest["net"]
        for _, f in res.fold_table.iterrows():
            window = net[
                (net.index >= pd.Timestamp(f["test_start"]))
                & (net.index <= pd.Timestamp(f["test_end"]))
            ]
            fold_rows.append(
                {
                    "model": name,
                    "fold": int(f["fold"]),
                    "test_start": f["test_start"],
                    "test_end": f["test_end"],
                    "auc": f["auc"],
                    "sharpe_net": sharpe(window, res.summary["periods_per_year"]),
                }
            )

    return ComparisonResult(
        summary=pd.DataFrame(summary_rows).set_index("model"),
        folds=pd.DataFrame(fold_rows),
        results=results,
        n_trials_charged=charged,
    )


def fold_pivot(comp: ComparisonResult, metric: str = "auc") -> pd.DataFrame:
    """Fold x model table for one metric (``auc`` or ``sharpe_net``)."""
    return comp.folds.pivot(index="fold", columns="model", values=metric)
