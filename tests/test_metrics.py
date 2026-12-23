import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ltot.evaluation.metrics import (
    bootstrap_difference,
    bootstrap_interval,
    calibration_table,
    outreach_table,
    population_weights,
)

Y = np.repeat([1, 0], [500, 500])


def outreach(y, score, shares, oversampled=None):
    oversampled = y == 1 if oversampled is None else oversampled
    return outreach_table(y, score, oversampled, 0.01, samples=20, seed=0, shares=shares)


def test_weights_restore_the_population_rate():
    assert np.average(Y, weights=population_weights(Y == 1, 0.0104)) == pytest.approx(0.0104)


def test_outreach_with_a_perfect_ranking():
    table = outreach(Y, Y.astype(float), (0.005, 0.01, 0.02))
    assert table["precision"].tolist() == pytest.approx([1.0, 1.0, 0.5])
    assert table["recall"].tolist() == pytest.approx([0.5, 1.0, 1.0])


def test_outreach_with_an_uninformative_score_matches_chance_in_any_row_order():
    for labels in (Y, Y[::-1]):
        table = outreach(labels, np.zeros(1000), (0.05, 0.2))
        assert table["precision"].tolist() == pytest.approx([0.01, 0.01])


def test_outreach_when_a_wider_group_was_oversampled():
    # Half of the oversampled group has the outcome, so its real rate is half the group's rate.
    oversampled = np.arange(1000) < 800
    y = np.arange(1000) < 400
    table = outreach(y.astype(int), y.astype(float), (0.005,), oversampled)
    assert table["precision"].tolist() == pytest.approx([1.0])
    assert table["recall"].tolist() == pytest.approx([1.0])


def test_calibration_groups_are_merged_until_large_enough():
    rng = np.random.default_rng(0)
    probability = rng.random(2000)
    y = (rng.random(2000) < probability).astype(int)
    table = calibration_table(y, probability, min_cell=20)
    assert table["members"].sum() == 2000
    positives = table["members"] * table["observed"]
    assert min(positives.min(), (table["members"] - positives).min()) >= 20 - 1e-6
    assert table["predicted"].is_monotonic_increasing


def test_bootstrap_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    score = y + rng.normal(size=400)
    low, high = bootstrap_interval(roc_auc_score, y, score, 200, 0)
    assert low < roc_auc_score(y, score) < high
    assert bootstrap_difference(roc_auc_score, y, score, score, 20, 0) == (0, 0, 0)
