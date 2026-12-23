"""Synthetic members. No test reads, or needs, the challenge data."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ltot.config import Settings, load_settings
from ltot.data.cohort import create_episodes
from ltot.data.events import RAW_COLUMNS, create_events
from ltot.features.dataset import Dataset, build_dataset

ROOT = Path(__file__).parents[1]


def opioid_fill(member: str, day: int, supply: int | None, **extra: object) -> dict[str, object]:
    return {
        "id": member,
        "days": day,
        "event_descr": "RX Claim - Paid",
        "event_attr1": "OPIOID AGONISTS",
        "event_attr3": 10,
        "event_attr6": "PAIN",
        "event_attr8": "TRAMADOL HCL TAB 50 MG",
        "event_attr9": 2,
        "event_attr10": "65100095",
        "pay_day_supply_cnt": supply,
        "payable_qty": None if supply is None else supply * 3,
        "mme": None if supply is None else 15,
        "drug_type": None if supply is None else "IR",
        "specialty": "Family Practice",
    } | extra


def other_event(member: str, day: int, event: str, **attributes: object) -> dict[str, object]:
    return {"id": member, "days": day, "event_descr": event} | attributes


def as_raw(rows: list[dict[str, object]], split: str = "competition") -> pd.DataFrame:
    frame = pd.DataFrame(rows).reindex(columns=list(RAW_COLUMNS))
    return frame.astype("string").assign(split=split)


def build(raw: pd.DataFrame, settings: Settings) -> Dataset:
    with duckdb.connect() as con:
        con.register("raw_events", raw)
        create_events(con)
        create_episodes(con, settings.cohort)
        return build_dataset(con, settings)


def synthetic_cohort(size: int, seed: int = 0) -> list[dict[str, object]]:
    """Members whose LTOT risk rises with the anchor fill's supply."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(size):
        member = f"M{i:04d}"
        supply = int(rng.choice([5, 10, 30]))
        continues = rng.random() < {5: 0.05, 10: 0.3, 30: 0.8}[supply]
        rows += [
            other_event(member, -400, "New provider"),
            other_event(
                member,
                -20,
                "Fully Paid Claim",
                event_attr1="LOW BACK PAIN",
                event_attr2="OFFICE",
                event_attr3=100,
            ),
            opioid_fill(member, 0, supply),
            other_event(member, 400, "New provider"),
        ]
        if rng.random() < 0.5:
            rows.append(opioid_fill(member, -200, int(rng.choice([5, 30]))))
        if continues:
            rows += [opioid_fill(member, day, 30) for day in range(supply, 180, 30)]
    return rows


@pytest.fixture(scope="session")
def settings() -> Settings:
    """Real settings with models small enough for a fast test run."""
    loaded = load_settings(ROOT / "configs" / "default.yaml")
    boosting = loaded.models.catboost.model_copy(update={"iterations": 40, "learning_rate": 0.1})
    sequence = loaded.models.sequence.model_copy(update={"epochs": 2, "min_token_count": 2})
    models = loaded.models.model_copy(update={"catboost": boosting, "sequence": sequence})
    evaluation = loaded.evaluation.model_copy(update={"folds": 3, "bootstrap_samples": 50})
    return loaded.model_copy(update={"models": models, "evaluation": evaluation})


@pytest.fixture(scope="session")
def dataset(settings: Settings) -> Dataset:
    return build(as_raw(synthetic_cohort(300)), settings)
