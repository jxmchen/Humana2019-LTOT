"""Gradient-boosted trees."""

from typing import Self

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from ltot.config import CatBoostSettings
from ltot.features.dataset import Dataset
from ltot.features.tabular import CATEGORICAL


class BoostedTreesModel:
    """CatBoost, chosen because it handles missing values and categories natively."""

    def __init__(self, settings: CatBoostSettings, seed: int) -> None:
        self.settings = settings
        self.seed = seed

    def fit(self, data: Dataset, weight: np.ndarray) -> Self:
        """Train for a fixed number of trees, so no validation data is consumed."""
        self.model_ = CatBoostClassifier(
            **self.settings.model_dump(),
            random_seed=self.seed,
            allow_writing_files=False,
            verbose=False,
        )
        self.model_.fit(self._pool(data, data.y, weight))
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        """Return the probability of LTOT."""
        return self.model_.predict_proba(self._pool(data))[:, 1]

    def shap_values(self, data: Dataset) -> pd.DataFrame:
        """Return each feature's contribution to each row's log-odds."""
        values = self.model_.get_feature_importance(self._pool(data), type="ShapValues")
        return pd.DataFrame(values[:, :-1], columns=data.tabular.columns, index=data.tabular.index)

    @staticmethod
    def _pool(data: Dataset, y: np.ndarray | None = None, weight: np.ndarray | None = None) -> Pool:
        categorical = [c for c in CATEGORICAL if c in data.tabular]
        return Pool(data.tabular, y, cat_features=categorical, weight=weight)
