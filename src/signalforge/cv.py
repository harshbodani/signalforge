"""Purged, embargoed, expanding-window walk-forward cross-validation.

Plain K-fold leaks information in finance because labels overlap in time. Here:

* training data always lies strictly *before* the test block (walk-forward),
* training samples whose label is still unresolved at the test start (``t1 >= test_start``)
  are *purged*,
* an extra ``embargo_days`` gap separates the end of training from the test block.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PurgedWalkForward:
    n_splits: int = 5
    min_train_days: int = 252
    embargo_days: int = 5

    def split(
        self, index: pd.MultiIndex, t1: pd.Series | np.ndarray
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_positions, test_positions) as integer position arrays."""
        dates = pd.DatetimeIndex(index.get_level_values("date"))
        label_end = pd.DatetimeIndex(np.asarray(t1))
        unique_dates = dates.unique().sort_values()
        n = len(unique_dates)

        if n - self.min_train_days < self.n_splits:
            raise ValueError("Not enough history for the requested number of splits")

        fold = (n - self.min_train_days) // self.n_splits
        for i in range(self.n_splits):
            start = self.min_train_days + i * fold
            stop = n if i == self.n_splits - 1 else start + fold
            test_start, test_end = unique_dates[start], unique_dates[stop - 1]
            train_cutoff = unique_dates[max(start - self.embargo_days, 0)]

            test_mask = (dates >= test_start) & (dates <= test_end)
            train_mask = (dates < train_cutoff) & (label_end < test_start)
            yield np.flatnonzero(train_mask), np.flatnonzero(test_mask)
