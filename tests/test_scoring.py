import pandas as pd
import pytest

from conftest import as_raw, opioid_fill, other_event, synthetic_cohort
from ltot.evaluation.experiments import cross_validate
from ltot.scorer import Scorer, rank_for_submission


@pytest.fixture(scope="module")
def scorer(dataset, settings):
    validation = cross_validate("catboost", dataset, settings)
    return Scorer.train(dataset, settings, validation)


def test_online_scores_equal_batch_scores(scorer, dataset, tmp_path):
    scorer.save(tmp_path / "model.joblib")
    loaded = Scorer.load(tmp_path / "model.joblib")
    index = dataset.take(dataset.episodes["is_index"].to_numpy())
    batch = scorer.score(index).set_index("id")
    raw = as_raw(synthetic_cohort(300)).drop(columns="split")
    online = loaded.score_events(raw).set_index("id")
    pd.testing.assert_frame_equal(online.sort_index(), batch.sort_index())


def test_scoring_requires_an_anchor_fill(scorer):
    raw = as_raw([opioid_fill("A", -5, 5), other_event("A", 0, "New provider")])
    with pytest.raises(ValueError, match="no paid opioid fill"):
        scorer.score_events(raw)


def test_scoring_rejects_members_who_are_not_opioid_naive(scorer):
    with pytest.raises(ValueError, match="on hand in the 90 days"):
        scorer.score_events(as_raw([opioid_fill("A", -99, 10), opioid_fill("A", 0, 5)]))
    assert len(scorer.score_events(as_raw([opioid_fill("A", -100, 10), opioid_fill("A", 0, 5)])))


def test_percentiles_follow_scores(scorer, dataset):
    result = scorer.score(dataset).sort_values("score")
    assert result["percentile"].between(0, 100).all()
    assert result["percentile"].is_monotonic_increasing


def test_loading_something_else_fails(tmp_path):
    import joblib

    joblib.dump({"not": "a scorer"}, tmp_path / "x.joblib")
    with pytest.raises(TypeError):
        Scorer.load(tmp_path / "x.joblib")


def test_submission_ranks_highest_risk_first():
    ranked = rank_for_submission(pd.DataFrame({"id": ["a", "b", "c"], "score": [0.2, 0.9, 0.5]}))
    assert ranked["ID"].tolist() == ["b", "c", "a"]
    assert ranked["Individual_Rank"].tolist() == [1, 2, 3]


def test_api(scorer, tmp_path):
    testclient = pytest.importorskip("fastapi.testclient")
    from ltot.serving.api import create_app

    scorer.save(tmp_path / "model.joblib")
    client = testclient.TestClient(create_app(tmp_path / "model.joblib"))
    assert client.get("/health").json() == {"status": "ok"}

    fill = {k: v for k, v in opioid_fill("A", 0, 30).items() if k != "id"}
    response = client.post("/score", json={"events": [fill]})
    assert response.status_code == 200
    body = response.json()
    assert 0 < body["score"] < 1
    assert 0 <= body["percentile"] <= 100

    bad_values = {
        "days": 1,
        "event_descr": "RX Claim - Payed",
        "pay_day_supply_cnt": -5000,
        "payable_qty": 1e12,
        "mme": -1,
        "event_attr10": None,
    }
    for name, value in bad_values.items():
        response = client.post("/score", json={"events": [fill | {name: value}]})
        assert response.status_code == 422, name
    huge = client.post(
        "/score",
        content='{"events": [{"event_descr": "RX Claim - Paid", "days": 0, "mme": 1e999}]}',
        headers={"content-type": "application/json"},
    )
    assert huge.status_code == 422
    assert client.post("/score", json={"events": []}).status_code == 422
