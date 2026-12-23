"""Linear models: a one-feature baseline, tabular logistic regression and bag-of-codes."""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ltot.features.dataset import Dataset
from ltot.features.tabular import CATEGORICAL

RECENT_DAYS = 90


def _signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


class SupplyBaseline:
    """The rule a clinician could apply by eye: the anchor fill's days' supply, alone."""

    def fit(self, data: Dataset, weight: np.ndarray) -> Self:
        """Learn the outcome rate within each supply band."""
        rates = pd.DataFrame({"band": self._band(data), "y": data.y * weight, "w": weight})
        totals = rates.groupby("band").sum()
        self.overall_ = totals["y"].sum() / totals["w"].sum()
        self.rates_ = totals["y"] / totals["w"]
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        """Look up the band's rate, or the overall rate for unseen bands."""
        return self._band(data).map(self.rates_).fillna(self.overall_).to_numpy(float)

    @staticmethod
    def _band(data: Dataset) -> pd.Series:
        edges = [0, 3, 5, 7, 14, 29, 30, 60, np.inf]
        codes = pd.cut(data.tabular["idx_supply"], edges, labels=False)
        return pd.Series(codes, index=data.tabular.index).fillna(-1)


class LogisticModel:
    """Regularised logistic regression on the tabular features."""

    def __init__(self, alpha: float = 50.0) -> None:
        self.alpha = alpha

    def build_pipeline(self, data: Dataset) -> Pipeline:
        """Create the unfitted pipeline for this dataset's columns."""
        categorical = [c for c in CATEGORICAL if c in data.tabular]
        numeric = [c for c in data.tabular if c not in categorical]
        prepare_numeric = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            FunctionTransformer(_signed_log),
            StandardScaler(),
        )
        prepare_categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
        prepare = ColumnTransformer(
            [
                ("numeric", prepare_numeric, numeric),
                ("categorical", prepare_categorical, categorical),
            ]
        )
        regression = LogisticRegression(alpha=self.alpha, max_iter=2000)
        return Pipeline([("prepare", prepare), ("model", regression)])

    def fit(self, data: Dataset, weight: np.ndarray) -> Self:
        """Fit preprocessing and the regression together."""
        self.pipeline_ = self.build_pipeline(data)
        self.pipeline_.fit(data.tabular, data.y, model__sample_weight=weight)
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        """Return the probability of LTOT."""
        return self.pipeline_.predict_proba(data.tabular)[:, 1]


def _identity(tokens: list[str]) -> list[str]:
    return tokens


class BagOfCodesModel:
    """Logistic regression on which raw codes appear, and whether they appeared recently."""

    def __init__(self, alpha: float = 2.0) -> None:
        self.alpha = alpha

    def fit(self, data: Dataset, weight: np.ndarray) -> Self:
        """Learn a vocabulary and one coefficient per code."""
        self.pipeline_ = Pipeline(
            [
                ("codes", TfidfVectorizer(analyzer=_identity, min_df=20, sublinear_tf=True)),
                ("model", LogisticRegression(alpha=self.alpha, max_iter=2000)),
            ]
        )
        self.pipeline_.fit(self._documents(data), data.y, model__sample_weight=weight)
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        """Return the probability of LTOT."""
        return self.pipeline_.predict_proba(self._documents(data))[:, 1]

    @staticmethod
    def _documents(data: Dataset) -> list[list[str]]:
        def period(age: int) -> str:
            return "@0" if age == 0 else "@recent" if age <= RECENT_DAYS else ""

        return [
            [code + period(age) for code, age in zip(codes, ages, strict=True)]
            for codes, ages in zip(data.sequences["codes"], data.sequences["ages"], strict=True)
        ]
