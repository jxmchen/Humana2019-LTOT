import numpy as np
import pandas as pd
import pytest

from conftest import as_raw, build, opioid_fill, other_event
from ltot.data.cohort import covered_days


def label_of(rows, settings):
    data = build(as_raw(rows), settings)
    return data.episodes.loc[data.episodes["is_index"]].iloc[0]


def test_covered_days_counts_overlap_once_and_respects_window():
    row = np.array([0, 0, 0, 1, 1])
    start = np.array([0, 5, 175, -10, 180])
    supply = np.array([10, 10, 30, 30, 30])
    assert covered_days(row, start, supply, n_rows=3, window=180).tolist() == [20, 0, 0]


@pytest.mark.parametrize(("last_supply", "expected"), [(12, 1.0), (11, 0.0)])
def test_ltot_needs_at_least_162_covered_days(settings, last_supply, expected):
    fills = [opioid_fill("A", day, 30) for day in range(0, 150, 30)]
    episode = label_of([*fills, opioid_fill("A", 150, last_supply)], settings)
    assert episode["covered_days"] == 150 + last_supply
    assert episode["label"] == expected


def test_blank_anchor_supply_is_unlabelled_whatever_the_outcome(settings):
    # Labelling only the certain negatives would teach the model that blank means safe.
    stops = [opioid_fill("A", 0, None)]
    continues = [opioid_fill("A", 0, None)] + [opioid_fill("A", d, 30) for d in range(1, 180, 30)]
    assert pd.isna(label_of(stops, settings)["label"])
    assert pd.isna(label_of(continues, settings)["label"])


def test_blank_later_supply_is_unlabelled_only_when_it_could_matter(settings):
    fills = [opioid_fill("A", 0, 90), opioid_fill("A", 90, None)]
    assert pd.isna(label_of(fills, settings)["label"])
    assert label_of([opioid_fill("A", 0, 5), opioid_fill("A", 90, None)], settings)["label"] == 0


def test_member_without_anchor_fill_is_unlabelled(settings):
    assert pd.isna(label_of([other_event("A", 0, "New provider")], settings)["label"])


def test_later_anchor_requires_90_clear_days_and_full_follow_up(settings):
    rows = [
        opioid_fill("A", 0, 10),
        opioid_fill("A", 99, 10),  # 89 days after supply ended
        opioid_fill("A", 199, 10),  # 90 days after supply ended
        opioid_fill("A", 400, 10),  # naive, but only 100 days observed afterwards
        other_event("A", 500, "New provider"),
    ]
    episodes = build(as_raw(rows), settings).episodes
    assert episodes["anchor_day"].tolist() == [0, 199]


def test_holdout_members_are_never_labelled(settings):
    data = build(as_raw([opioid_fill("H", 0, 5)], split="holdout"), settings)
    assert data.episodes["label"].isna().all()
    assert data.episodes["covered_days"].isna().all()
