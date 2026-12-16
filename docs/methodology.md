# Methodology

1. **Labels.** Triple barrier: for each (date, ticker) take a profit barrier, a stop barrier
   (both `barrier_mult` x trailing volatility) and a time barrier at `horizon` bars. The label is
   which is hit first; `t1` is the bar where it resolved.
2. **Purged, embargoed walk-forward.** Training is strictly before testing. Any training row
   whose `t1` falls on or after the test start is dropped (purge), and `embargo_days` bars after
   the training window are skipped.
3. **Out-of-fold scores.** Every score used by the backtest comes from a model that never saw
   that period. Nested tuning runs an inner purged CV inside each outer training window.
4. **Backtest timing.** Weights chosen at the close of bar *t* earn bar *t+1*. Costs are charged
   on turnover (spread, commission, sqrt impact, taxes) and on short positions (borrow).
5. **Conformal sizing.** A Mondrian split-conformal calibration set (the latest slice of each
   training window) turns scores into class-conditional p-values; confidence scales position size.
6. **Deflated Sharpe.** The Sharpe is deflated for the number of variants tried: manual
   `--trials`, Optuna trials and compared models are multiplied together.
7. **News.** Headlines stamped after the market's close belong to the next bar.

Known weak spots: survivorship bias, corporate actions, approximate costs, and the fact that a
backtest is one path through history.
