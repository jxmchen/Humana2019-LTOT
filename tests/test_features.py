import pandas as pd
import pytest

from conftest import as_raw, build, opioid_fill, other_event, synthetic_cohort
from ltot.data.events import EVENT_TYPES
from ltot.features.tabular import DIAGNOSES


def features_of(rows, settings):
    return build(as_raw(rows), settings).tabular.iloc[0]


def test_nothing_after_the_anchor_changes_any_input(settings):
    known = [row for row in synthetic_cohort(20) if row["days"] <= 0]
    # One event of every kind the day after the anchor, so even a one-day leak is caught.
    later = [other_event("M0001", 1, event, event_attr1="LOW BACK PAIN") for event in EVENT_TYPES]
    later += [
        opioid_fill("M0001", 1, 30),
        opioid_fill("M0001", 1, 30, event_attr10="27250050", event_attr1="BENZODIAZEPINES"),
        other_event("M0001", 1, "RX Claim - Rejected", event_attr6="TRAMADOL HCL TAB 50 MG"),
    ]
    rows = known + later
    full, truncated = build(as_raw(rows), settings), build(as_raw(known), settings)
    is_index = full.episodes["is_index"].to_numpy()
    full = full.take(is_index)
    pd.testing.assert_frame_equal(
        full.tabular.reset_index(drop=True), truncated.tabular.reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        full.sequences.reset_index(drop=True), truncated.sequences.reset_index(drop=True)
    )


def test_anchor_and_history_features(settings):
    row = features_of(
        [
            opioid_fill("A", -300, 30),
            opioid_fill("A", -268, 30),  # two-day gap: same run
            opioid_fill("A", -150, 10),
            opioid_fill("A", 0, 7, specialty="Dentist General Practice"),
        ],
        settings,
    )
    assert row["idx_supply"] == 7
    assert row["idx_specialty"] == "dental"
    assert row["idx_ingredient"] == "tramadol"
    assert row["opi_any_prior"] == 1
    assert row["opi_days_since_supply_end"] == 140
    assert row["opi_longest_run_days"] == 62
    assert row["opi_runs"] == 2
    assert row["opi_last_supply"] == 10
    assert row["opi_anchor_drug_used_before"] == 1


def test_tied_anchor_fills_resolve_the_same_way_in_any_order(settings):
    first = opioid_fill("A", 0, 30)
    second = opioid_fill("A", 0, 30, event_attr8="MORPHINE SULFATE TAB ER 15 MG")
    forward, backward = (features_of(rows, settings) for rows in ([first, second], [second, first]))
    assert forward["idx_fills"] == 2
    pd.testing.assert_series_equal(forward, backward)


def test_diagnosis_features_count_days_not_claims(settings):
    claim = {"event_attr1": "LOW BACK PAIN", "event_attr2": "EMERGENCY ROOM - HOSPITAL"}
    rows = [
        opioid_fill("A", 0, 5),
        other_event("A", -5, "Fully Paid Claim", event_attr3=100, **claim),
        other_event("A", -5, "Fully Paid Claim", event_attr3=200, **claim),
        other_event("A", -100, "Fully Paid Claim", event_attr3=50, **claim),
    ]
    row = features_of(rows, settings)
    assert (row["med_spine_pain_days_30d"], row["med_spine_pain_days_365d"]) == (1, 2)
    assert (row["med_er_days_30d"], row["med_claims_30d"]) == (1, 2)
    assert row["med_charges_365d"] == 350


def test_null_strings_are_treated_as_missing(settings):
    row = features_of([opioid_fill("A", 0, 5, specialty="NULL")], settings)
    assert row["idx_specialty"] == "unknown"


def test_sequences_are_time_ordered_and_keep_the_latest_events(settings):
    features = settings.features.model_copy(update={"max_sequence_events": 2})
    rows = [opioid_fill("A", 0, 5), *(other_event("A", d, "New provider") for d in (-9, -5))]
    data = build(as_raw(rows), settings.model_copy(update={"features": features}))
    assert list(data.sequences["ages"].iloc[0]) == [5, 0]


def test_a_fill_inside_a_longer_fill_does_not_split_a_run(settings):
    rows = [
        opioid_fill("A", -300, 90),
        opioid_fill("A", -290, 5),
        opioid_fill("A", -215, 30),  # five days before the 90-day fill ends
        opioid_fill("A", 0, 5),
    ]
    row = features_of(rows, settings)
    assert row["opi_runs"] == 1
    assert row["opi_longest_run_days"] == 115
    assert row["opi_share_refilled_promptly"] == 1


@pytest.mark.parametrize(
    ("specialty", "group"),
    [
        ("Neurology", "rehab_neuro"),
        ("Urology", "surgery"),
        ("Dentist Oral and Maxillofacial Surgery", "dental"),
        ("Physical Medicine & Rehab Pain Medicine", "pain"),
        ("Family Practice", "primary_care"),
        ("Podiatrist", "surgery"),
        ("Chiropractor", "other"),
    ],
)
def test_specialty_groups(settings, specialty, group):
    row = features_of([opioid_fill("A", 0, 5, specialty=specialty)], settings)
    assert row["idx_specialty"] == group


@pytest.mark.parametrize(
    ("diagnosis", "expected"),
    [
        ("HEART FAILURE, UNSPECIFIED", {"heart_failure"}),
        ("HYPERTENSIVE HEART DISEASE WITHOUT HEART FAILURE", set()),
        ("SPONDYLOSIS W/O MYELOPATHY OR RADICULOPATHY, LUMBAR REGION", {"spine_pain"}),
        ("ENCOUNTER FOR SCREENING FOR MALIGNANT NEOPLASM OF COLON", set()),
        ("FAMILY HISTORY OF MALIGNANT NEOPLASM OF BREAST", set()),
        ("MALIGNANT NEOPLASM OF PROSTATE", {"cancer"}),
        ("TYPE 2 DIABETES MELLITUS WITHOUT COMPLICATIONS", {"diabetes"}),
    ],
)
def test_diagnosis_groups_ignore_negations_and_screening(settings, diagnosis, expected):
    claim = other_event("A", -5, "Fully Paid Claim", event_attr1=diagnosis)
    row = features_of([opioid_fill("A", 0, 5), claim], settings)
    assert {name for name in DIAGNOSES if row[f"med_{name}_days_365d"] > 0} == expected


@pytest.mark.parametrize(
    ("drug", "is_opioid"),
    [
        ("MORPHINE SULFATE TAB ER 15 MG", True),
        ("APOMORPHINE HCL SOLN", False),
        ("PROMETHAZINE W/ CODEINE SYRUP", False),
        ("ACETAMINOPHEN W/ CODEINE TAB 300-30 MG", True),
    ],
)
def test_rejected_opioids_are_recognised_by_name(settings, drug, is_opioid):
    reject = other_event("A", -5, "RX Claim - Rejected", event_attr6=drug)
    row = features_of([opioid_fill("A", 0, 5), reject], settings)
    assert row["opi_rejects_30d"] == int(is_opioid)
