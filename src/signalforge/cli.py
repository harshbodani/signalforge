"""Command line interface: ``signalforge demo`` or ``signalforge run ...``."""

from __future__ import annotations

import argparse
import sys

from signalforge.data import load_csv, load_yahoo, make_synthetic_prices
from signalforge.export import export_all
from signalforge.pipeline import PipelineConfig, run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="signalforge", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--out", default="outputs", help="folder for exported files")
        sp.add_argument("--horizon", type=int, default=10)
        sp.add_argument("--cost-bps", type=float, default=5.0)
        sp.add_argument("--splits", type=int, default=5)
        sp.add_argument("--top-frac", type=float, default=0.3)
        sp.add_argument("--trials", type=int, default=1, help="strategy variants tried (for DSR)")
        sp.add_argument("--long-only", action="store_true")

    demo = sub.add_parser("demo", help="run on offline synthetic data")
    add_common(demo)

    run = sub.add_parser("run", help="run on your own prices")
    add_common(run)
    run.add_argument("--source", choices=["csv", "yahoo"], required=True)
    run.add_argument("--csv", help="path to a wide or long price CSV")
    run.add_argument("--tickers", nargs="+", help="tickers for --source yahoo")
    run.add_argument("--start", default="2015-01-01")
    run.add_argument("--end", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "demo":
        prices = make_synthetic_prices()
    elif args.source == "csv":
        if not args.csv:
            sys.exit("--csv is required with --source csv")
        prices = load_csv(args.csv)
    else:
        if not args.tickers:
            sys.exit("--tickers is required with --source yahoo")
        prices = load_yahoo(args.tickers, args.start, args.end)

    cfg = PipelineConfig(
        horizon=args.horizon,
        cost_bps=args.cost_bps,
        n_splits=args.splits,
        top_frac=args.top_frac,
        n_trials=args.trials,
        long_only=args.long_only,
    )
    result = run_pipeline(prices, cfg)
    paths = export_all(result, args.out)

    s = result.summary
    print(
        f"Net Sharpe {s['sharpe_net']:.2f} | gross {s['sharpe_gross']:.2f} | "
        f"max DD {s['max_drawdown'] * 100:.1f}% | mean AUC {s['mean_auc']:.3f} | "
        f"Deflated Sharpe {s['deflated_sharpe']:.2f}"
    )
    print("Wrote:", ", ".join(p.name for p in paths.values()), "->", args.out)
    if args.command == "demo":
        print("Note: demo uses synthetic prices; results say nothing about real markets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
