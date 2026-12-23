"""Averaging several models on the log-odds scale."""

from collections.abc import Sequence
from typing import Self

import numpy as np
from scipy.special import expit, logit

from ltot.features.dataset import Dataset
from ltot.models.base import RiskModel


def average_log_odds(predictions: Sequence[np.ndarray]) -> np.ndarray:
    """Average probabilities on the log-odds scale."""
    stacked = np.clip(np.stack(predictions), 1e-6, 1 - 1e-6)
    return expit(logit(stacked).mean(axis=0))


class BlendModel:
    """Equal-weight blend; there are no blend weights to overfit."""

    def __init__(self, members: Sequence[RiskModel]) -> None:
        self.members = list(members)

    def fit(self, data: Dataset, weight: np.ndarray) -> Self:
        """Fit every member on the same rows."""
        for member in self.members:
            member.fit(data, weight)
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        """Return the blended probability of LTOT."""
        return average_log_odds([member.predict(data) for member in self.members])
