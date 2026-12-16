"""Command line interface.

signalforge markets                      list market presets
signalforge demo --market india_equity   offline synthetic run
signalforge run --source yahoo --market uk_equity --tickers SHEL BP ...
signalforge compare ...                  logistic baseline vs gradient boosting
signalforge capacity ...                 net Sharpe as capital grows
signalforge orders --signals out/signals_latest.csv --capital 100000 [--submit]
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from signalforge.data import (
    load_csv_market,
    load_yahoo_market,
    make_synthetic_prices,
    make_synthetic_volume,
)
from signalforge.export import export_all
from signalforge.markets import get_market, list_markets
from signalforge.pipeline import PipelineConfig, run_pipeline
from signalforge.risk import RiskConfig


def _add_run_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--out", default="outputs", help="folder for exported files")
    sp.add_argument("--market", default=None, help="market preset (see `signalforge markets`)")
    sp.add_argument("--horizon", type=int, default=10)
    sp.add_argument("--cost-bps", type=float, default=5.0, help="flat cost if no market preset")
    sp.add_argument("--splits", type=int, default=5)
    sp.add_argument("--top-frac", type=float, default=0.3)
    sp.add_argument("--trials", type=int, default=1, help="strategy variants tried (for DSR)")
    sp.add_argument("--long-only", action="store_true")
    sp.add_argument("--model", choices=["gbm", "logit"], default="gbm")
    sp.add_argument("--conformal", action="store_true", help="size positions by confidence")
    sp.add_argument("--tune", action="store_true", help="nested walk-forward Optuna tuning")
    sp.add_argument("--tune-trials", type=int, default=12)
    sp.add_argument("--rebalance-every", type=int, default=1, help="bars between rebalances")
    sp.add_argument("--vol-target", type=float, default=None, help="annualised, e.g. 0.10")
    sp.add_argument("--kill-dd", type=float, default=None, help="halt after this drawdown")
    sp.add_argument("--beta-neutral", action="store_true")
    sp.add_argument("--news", default=None, help="CSV with timestamp,ticker,headline")
    sp.add_argument("--synthetic-news", action="store_true", help="demo-only fake headlines")
    sp.add_argument("--scorer", choices=["lexicon", "finbert"], default="lexicon")
    sp.add_argument("--seed", type=int, default=0)


def _add_data_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--source", choices=["csv", "yahoo"], required=True)
    sp.add_argument("--csv", help="path to a wide or long price CSV")
    sp.add_argument("--tickers", nargs="+", help="tickers for --source yahoo")
    sp.add_argument("--start", default="2015-01-01")
    sp.add_argument("--end", default=None)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="signalforge", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("markets", help="list market presets")

    for name, helptext in (
        ("demo", "run on offline synthetic data"),
        ("compare", "compare logistic baseline and gradient boosting"),
        ("capacity", "net Sharpe as capital grows"),
    ):
        sp = sub.add_parser(name, help=helptext)
        _add_run_args(sp)
        if name != "demo":
            sp.add_argument("--synthetic", action="store_true", help="use offline synthetic data")
            sp.add_argument("--source", choices=["csv", "yahoo"])
            sp.add_argument("--csv")
            sp.add_argument("--tickers", nargs="+")
            sp.add_argument("--start", default="2015-01-01")
            sp.add_argument("--end", default=None)
        if name == "capacity":
            sp.add_argument("--capitals", type=float, nargs="+", default=[1e5, 1e6, 1e7, 1e8, 1e9])

    run = sub.add_parser("run", help="run on your own prices")
    _add_run_args(run)
    _add_data_args(run)

    orders = sub.add_parser("orders", help="turn signals into an order list (dry run by default)")
    orders.add_argument("--signals", required=True, help="signals_latest.csv from a run")
    orders.add_argument("--capital", type=float, required=True)
    orders.add_argument("--lot-size", type=int, default=1)
    orders.add_argument("--fractional", action="store_true")
    orders.add_argument("--max-order-frac", type=float, default=0.25)
    orders.add_argument("--max-gross", type=float, default=1.5)
    orders.add_argument("--out", default=None, help="write the order table to this CSV")
    orders.add_argument(
        "--submit",
        action="store_true",
        help="send to Alpaca PAPER trading (needs ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY)",
    )
    return p


def _load(args) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    spec = get_market(args.market) if args.market else None
    if args.command == "demo" or getattr(args, "synthetic", False):
        prices = make_synthetic_prices(freq=spec.freq if spec else "B", seed=args.seed)
        return prices, make_synthetic_volume(prices, seed=args.seed)
    if args.source == "csv":
        if not args.csv:
            sys.exit("--csv is required with --source csv")
        return load_csv_market(args.csv)
    if not args.tickers:
        sys.exit("--tickers is required with --source yahoo")
    return load_yahoo_market(args.tickers, args.start, args.end, args.market)


def _config(args) -> PipelineConfig:
    risk = RiskConfig(
        vol_target=args.vol_target, kill_drawdown=args.kill_dd, beta_neutral=args.beta_neutral
    )
    return PipelineConfig(
        horizon=args.horizon,
        cost_bps=args.cost_bps,
        n_splits=args.splits,
        top_frac=args.top_frac,
        n_trials=args.trials,
        long_only=args.long_only,
        market=args.market,
        model=args.model,
        conformal=args.conformal,
        tune=args.tune,
        tune_trials=args.tune_trials,
        rebalance_every=args.rebalance_every,
        risk=risk if risk.active else None,
        seed=args.seed,
    )


def _extra_features(args, prices):
    if not (args.news or args.synthetic_news):
        return None
    from signalforge.sentiment import (
        LexiconScorer,
        TransformerScorer,
        build_sentiment_features,
        make_synthetic_news,
    )

    spec = get_market(args.market) if args.market else None
    news = (
        make_synthetic_news(prices, seed=args.seed)
        if args.synthetic_news
        else pd.read_csv(args.news, parse_dates=["timestamp"])
    )
    scorer = TransformerScorer() if args.scorer == "finbert" else LexiconScorer()
    return build_sentiment_features(
        news, prices, scorer, close_time=spec.close_time if spec else "16:00"
    )


def _print_summary(result) -> None:
    s = result.summary
    print(
        f"Net Sharpe {s['sharpe_net']:.2f} | gross {s['sharpe_gross']:.2f} | "
        f"max DD {s['max_drawdown'] * 100:.1f}% | mean AUC {s['mean_auc']:.3f} | "
        f"Deflated Sharpe {s['deflated_sharpe']:.2f}"
    )


def _cmd_orders(args) -> int:
    from signalforge.execution import AlpacaPaperBroker, DryRunBroker, SafetyError, plan_orders

    sig = pd.read_csv(args.signals)
    if "price" not in sig.columns:
        sys.exit("signals file has no price column; re-run signalforge with this version")
    broker = AlpacaPaperBroker() if args.submit else DryRunBroker()
    current = broker.positions() if args.submit else None
    try:
        plan = plan_orders(
            sig,
            args.capital,
            current_shares=current,
            lot_size=args.lot_size,
            fractional=args.fractional,
            max_order_frac=args.max_order_frac,
            max_gross_frac=args.max_gross,
        )
    except SafetyError as exc:
        sys.exit(f"Refusing to plan orders: {exc}")
    print(plan.round(2).to_string(index=False) if len(plan) else "No orders needed.")
    if args.out:
        plan.to_csv(args.out, index=False)
    if len(plan):
        results = broker.submit(plan)
        print("\nSubmitted to Alpaca paper:" if args.submit else "\nDry run (nothing sent):")
        print(pd.DataFrame(results).to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "markets":
        print(f"{'name':14s} {'ppy':>4s} {'short':>5s} {'ccy':4s} description")
        for m in list_markets():
            print(
                f"{m.name:14s} {m.periods_per_year:4d} {'yes' if m.can_short else 'no':>5s} "
                f"{m.currency:4s} {m.description}"
            )
        print("\nCost and tax defaults are approximate; verify them with your broker.")
        return 0
    if args.command == "orders":
        return _cmd_orders(args)

    prices, volume = _load(args)
    cfg = _config(args)
    extra = _extra_features(args, prices)

    if args.command == "compare":
        from signalforge.compare import compare_models, fold_pivot

        comp = compare_models(prices, cfg, volume=volume, extra_features=extra)
        print(comp.summary.round(3).to_string())
        print("\nNet Sharpe by fold:\n", fold_pivot(comp, "sharpe_net").round(2).to_string())
        print(f"\n(Deflated Sharpe is charged {comp.n_trials_charged} trials.)")
        return 0

    result = run_pipeline(prices, cfg, volume=volume, extra_features=extra)

    if args.command == "capacity":
        from signalforge.costs import capacity_analysis
        from signalforge.markets import get_market as gm

        model = (gm(args.market).cost_model() if args.market else None) or cfg.cost_model
        if model is None:
            from signalforge.costs import CostModel

            model = CostModel()
        table = capacity_analysis(prices, result.weights, model, args.capitals, volume)
        print(table.round(3).to_string())
        print("\nWhere pct_days_over_participation_cap is large the size is not executable.")
        return 0

    paths = export_all(result, args.out)
    _print_summary(result)
    print("Wrote:", ", ".join(p.name for p in paths.values()), "->", args.out)
    if args.command == "demo" or getattr(args, "synthetic", False) or args.synthetic_news:
        print("Note: synthetic data; results say nothing about real markets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
