import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ltot.evaluation.experiments import (
    TEST_FOLD,
    assign_folds,
    cross_validate,
    evaluate_locked_test,
    fit_model,
    select_features,
    training_rows,
)
from ltot.models.registry import create_model


@pytest.mark.parametrize("name", ["supply", "logistic", "codes", "catboost", "gru", "supply+codes"])
def test_every_model_learns_the_synthetic_signal(name, dataset, settings):
    if "gru" in name:
        pytest.importorskip("torch")
    predictions = cross_validate(name, dataset, settings)
    assert predictions["probability"].between(0, 1).all()
    assert roc_auc_score(predictions["y"], predictions["probability"]) > 0.7


def test_unknown_model_and_feature_group_are_rejected(dataset, settings):
    with pytest.raises(ValueError, match="unknown model"):
        create_model("nope", settings)
    with pytest.raises(ValueError, match="unknown feature groups"):
        select_features(dataset, ("nope_",))


def test_locked_test_members_never_appear_in_cross_validation(dataset, settings):
    folds = assign_folds(dataset.episodes, settings.evaluation)
    locked = set(folds.index[folds == TEST_FOLD])
    validated = set(cross_validate("supply", dataset, settings)["id"])
    tested = set(evaluate_locked_test("supply", dataset, settings)["id"])
    assert tested == locked
    assert not validated & locked
    assert folds.index.is_unique


def test_folds_do_not_depend_on_row_order(dataset, settings):
    shuffled = dataset.episodes.sample(frac=1, random_state=1)
    expected = assign_folds(dataset.episodes, settings.evaluation)
    pd.testing.assert_series_equal(assign_folds(shuffled, settings.evaluation), expected)


def test_training_rows_only_come_from_the_given_members(dataset):
    members = pd.Index(dataset.episodes["id"].unique()[:50])
    rows = training_rows(dataset, members, include_later=True)
    assert set(dataset.episodes.loc[rows, "id"]) <= set(members)


def test_model_scores_members_with_blank_anchor_supply(dataset, settings):
    labelled = dataset.take(dataset.episodes["label"].notna().to_numpy())
    model = fit_model("catboost", labelled, settings)
    blank = model.predict(labelled.without_anchor_supply())
    # The model should fall back to roughly average risk, not to "no risk".
    assert np.median(blank) == pytest.approx(labelled.y.mean(), abs=0.2)
