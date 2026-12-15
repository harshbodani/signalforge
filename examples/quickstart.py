"""Minimal example: run the pipeline on synthetic prices and print the headline numbers.

python examples/quickstart.py
"""

from signalforge import PipelineConfig, run_pipeline
from signalforge.data import make_synthetic_prices
from signalforge.export import export_all, watchlist

prices = make_synthetic_prices(n_assets=12, n_days=1500, seed=7)
cfg = PipelineConfig(horizon=10, cost_bps=5.0, n_trials=1)

result = run_pipeline(prices, cfg)
for key in ("sharpe_gross", "sharpe_net", "max_drawdown", "mean_auc", "deflated_sharpe"):
    print(f"{key:>16}: {result.summary[key]:.3f}")

print("\nCurrent watchlist:")
print(watchlist(result).to_string(index=False))

export_all(result, "outputs")
