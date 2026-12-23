"""The interface shared by every model family."""

from typing import Protocol

import numpy as np

from ltot.features.dataset import Dataset


class RiskModel(Protocol):
    """Fits on a dataset and returns the probability of LTOT for each row."""

    def fit(self, data: Dataset, weight: np.ndarray) -> "RiskModel":
        """Train on labelled rows, using one weight per row."""
        ...

    def predict(self, data: Dataset) -> np.ndarray:
        """Return one probability per row."""
        ...
