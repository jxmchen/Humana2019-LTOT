"""Splitting, cross-validation and the single locked-test evaluation.

Two rules keep the estimates honest:

* Splits are by member. A member's later episodes always follow their day-0 episode.
* Only day-0 episodes are ever scored; later episodes can only add training data.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from ltot.config import EvaluationSettings, Settings
from ltot.features.dataset import Dataset
from ltot.features.tabular import FEATURE_GROUPS, columns_in_groups
from ltot.models.base import RiskModel
from ltot.models.registry import create_model

TEST_FOLD = -1


def assign_folds(episodes: pd.DataFrame, settings: EvaluationSettings) -> pd.Series:
    """Give each labelled competition member a fold; ``TEST_FOLD`` marks the locked test set."""
    index = episodes[episodes["is_index"] & episodes["label"].notna()].sort_values("id")
    development, test = train_test_split(
        index, test_size=settings.test_fraction, stratify=index["label"], random_state=settings.seed
    )
    folds = pd.Series(TEST_FOLD, index=test["id"])
    splitter = StratifiedKFold(settings.folds, shuffle=True, random_state=settings.seed)
    parts = [folds]
    for fold, (_, rows) in enumerate(splitter.split(development, development["label"])):
        parts.append(pd.Series(fold, index=development["id"].iloc[rows]))
    return pd.concat(parts).rename("fold")


def training_rows(data: Dataset, members: pd.Index, include_later: bool) -> np.ndarray:
    """Mask of labelled episodes that belong to ``members``."""
    episodes = data.episodes
    usable = episodes["label"].notna() & episodes["id"].isin(members)
    if not include_later:
        usable &= episodes["is_index"]
    return usable.to_numpy()


def evaluation_rows(data: Dataset, members: pd.Index) -> np.ndarray:
    """Mask of labelled day-0 episodes that belong to ``members``."""
    return training_rows(data, members, include_later=False)


def ever_reached_ltot(episodes: pd.DataFrame) -> pd.Series:
    """Whether each member reached LTOT after any of their opioid-naive fills."""
    return episodes["label"].eq(1).groupby(episodes["id"]).any()


def training_weight(data: Dataset, later_episode_weight: float) -> np.ndarray:
    """Weight 1 for day-0 episodes and a configured weight for later ones."""
    return np.where(data.episodes["is_index"], 1.0, later_episode_weight)


def fit_model(model_name: str, train: Dataset, settings: Settings) -> RiskModel:
    """Fit a fresh model, adding copies that teach it to cope with blank anchor supplies."""
    rng = np.random.default_rng(settings.evaluation.seed)
    n_copies = round(settings.models.blank_supply_share * len(train))
    copies = train.take(rng.choice(len(train), n_copies, replace=False)).without_anchor_supply()
    augmented = train.append(copies)
    model = create_model(model_name, settings)
    return model.fit(augmented, training_weight(augmented, settings.models.later_episode_weight))


def select_features(data: Dataset, groups: tuple[str, ...] | None) -> Dataset:
    """Restrict the tabular features to some groups; ``None`` keeps all of them."""
    if groups is None:
        return data
    if unknown := set(groups) - set(FEATURE_GROUPS):
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")
    return data.with_columns(columns_in_groups(data.tabular, groups))


def cross_validate(model_name: str, data: Dataset, settings: Settings) -> pd.DataFrame:
    """Return out-of-fold predictions for every development member's day-0 episode."""
    folds = assign_folds(data.episodes, settings.evaluation)
    include_later = settings.models.later_episode_weight > 0
    parts = []
    for fold, train, held_out in _development_folds(folds):
        train_data = data.take(training_rows(data, train, include_later))
        score_data = data.take(evaluation_rows(data, held_out))
        parts.append(
            pd.DataFrame(
                {
                    "id": score_data.episodes["id"].to_numpy(),
                    "fold": fold,
                    "y": score_data.y,
                    "probability": fit_model(model_name, train_data, settings).predict(score_data),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def evaluate_locked_test(model_name: str, data: Dataset, settings: Settings) -> pd.DataFrame:
    """Fit on all development members and score the locked test members."""
    folds = assign_folds(data.episodes, settings.evaluation)
    include_later = settings.models.later_episode_weight > 0
    train = data.take(training_rows(data, folds.index[folds != TEST_FOLD], include_later))
    test = data.take(evaluation_rows(data, folds.index[folds == TEST_FOLD]))
    probability = fit_model(model_name, train, settings).predict(test)
    return pd.DataFrame(
        {"id": test.episodes["id"].to_numpy(), "y": test.y, "probability": probability}
    )


def _development_folds(folds: pd.Series) -> Iterator[tuple[int, pd.Index, pd.Index]]:
    development = folds[folds != TEST_FOLD]
    for fold in sorted(development.unique()):
        yield fold, development.index[development != fold], development.index[development == fold]
