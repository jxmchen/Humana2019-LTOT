"""Does the unlabelled holdout look like the competition members, and does it matter?"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from ltot.features.dataset import Dataset
from ltot.models.linear import LogisticModel


@dataclass(frozen=True)
class DriftResult:
    """How separable the two groups are, and how much each member resembles the holdout."""

    separability_auc: float
    holdout_likeness: pd.Series


def compare_with_holdout(data: Dataset, seed: int) -> DriftResult:
    """Train a classifier to tell holdout from competition members.

    An AUC of 0.5 means indistinguishable. The odds of being a holdout member give importance
    weights, which estimate the model's performance on the holdout's mix of members.
    """
    index = data.take(data.episodes["is_index"].to_numpy())
    is_holdout = index.episodes["split"].eq("holdout").to_numpy()
    classifier: Pipeline = LogisticModel().build_pipeline(index)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    probability = cross_val_predict(
        classifier, index.tabular, is_holdout, cv=folds, method="predict_proba"
    )[:, 1]
    odds = probability / (1 - probability)
    likeness = pd.Series(np.clip(odds, *np.percentile(odds, [1, 99])), index=index.episodes["id"])
    return DriftResult(
        separability_auc=float(roc_auc_score(is_holdout, probability)),
        holdout_likeness=likeness[~is_holdout] / likeness[~is_holdout].mean(),
    )


def reweighted_auc(predictions: pd.DataFrame, likeness: pd.Series) -> float:
    """AUC with members weighted by how much they resemble the holdout."""
    weight = predictions["id"].map(likeness).to_numpy(float)
    return float(roc_auc_score(predictions["y"], predictions["probability"], sample_weight=weight))
