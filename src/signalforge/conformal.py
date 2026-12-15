"""Class-conditional (Mondrian) split-conformal prediction for a binary classifier.

We calibrate on the most recent slice of the training window, then turn every test-time
probability into two conformal p-values, one per class. They give:

* ``conf_up``   = 1 - p_value(class 0): evidence *against* "down", used to size longs
* ``conf_down`` = 1 - p_value(class 1): evidence *against* "up", used to size shorts
* prediction sets at level ``alpha`` (classes whose p-value exceeds alpha), whose empirical
  coverage is reported as a diagnostic.

Under exchangeability the class-conditional coverage is at least 1 - alpha. Financial data is
not exchangeable, so treat coverage as a drift detector, not a guarantee.
"""

from __future__ import annotations

import numpy as np


class MondrianConformal:
    def __init__(self) -> None:
        self._scores: dict[int, np.ndarray] = {}

    @staticmethod
    def _nonconformity(proba_pos: np.ndarray, label: int) -> np.ndarray:
        """1 - model probability of ``label``."""
        return 1.0 - proba_pos if label == 1 else proba_pos

    def fit(self, proba_pos: np.ndarray, y: np.ndarray) -> MondrianConformal:
        proba_pos = np.asarray(proba_pos, dtype=float)
        y = np.asarray(y)
        for c in (0, 1):
            self._scores[c] = np.sort(self._nonconformity(proba_pos[y == c], c))
        if min(len(self._scores[0]), len(self._scores[1])) < 5:
            raise ValueError("Calibration set too small for conformal prediction")
        return self

    def p_values(self, proba_pos: np.ndarray) -> np.ndarray:
        """Return an (n, 2) array of conformal p-values for classes (0, 1)."""
        proba_pos = np.asarray(proba_pos, dtype=float)
        out = np.empty((len(proba_pos), 2))
        for c in (0, 1):
            cal = self._scores[c]
            a = self._nonconformity(proba_pos, c)
            n_ge = len(cal) - np.searchsorted(cal, a, side="left")
            out[:, c] = (n_ge + 1) / (len(cal) + 1)
        return out

    def confidence(self, proba_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pv = self.p_values(proba_pos)
        return 1.0 - pv[:, 0], 1.0 - pv[:, 1]

    def prediction_sets(self, proba_pos: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        """Boolean (n, 2) matrix: is class c inside the prediction set?"""
        return self.p_values(proba_pos) > alpha


def confidence_to_scale(conf: np.ndarray, floor: float = 0.5) -> np.ndarray:
    """Map confidence in [0, 1] to a position multiplier in [0, 1].

    Confidence at or below ``floor`` means no position; 1.0 means full size.
    """
    return np.clip((np.asarray(conf) - floor) / (1.0 - floor), 0.0, 1.0)
