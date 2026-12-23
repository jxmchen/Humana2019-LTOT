"""The deployable artifact: a fitted model plus everything needed to score raw events."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import duckdb
import joblib
import numpy as np
import pandas as pd

from ltot.config import Settings
from ltot.data.events import RAW_COLUMNS, create_events
from ltot.evaluation.experiments import fit_model, select_features, training_rows
from ltot.evaluation.metrics import population_weights
from ltot.features.dataset import Dataset, build_dataset
from ltot.models.base import RiskModel


@dataclass(frozen=True)
class Scorer:
    """Scores members at an opioid-naive fill, with the same feature code used in training.

    ``reference`` maps scores to population percentiles, assuming members were oversampled on the
    day-0 outcome. Real-world probabilities are deliberately not offered, because they depend
    heavily on that unconfirmed assumption. See "How far to trust this" in docs/report.md.
    """

    model: RiskModel
    settings: Settings
    reference: pd.DataFrame

    @classmethod
    def train(cls, data: Dataset, settings: Settings, validation: pd.DataFrame) -> Self:
        """Fit the final model on every labelled member.

        ``validation`` holds the same model's cross-validated ``y`` and ``probability``, which
        show how scores are distributed among members the model has not seen.
        """
        data = select_features(data, settings.final.feature_groups)
        members = pd.Index(data.episodes["id"].unique())
        include_later = settings.models.later_episode_weight > 0
        train = data.take(training_rows(data, members, include_later))
        model = fit_model(settings.final.model, train, settings)
        weight = population_weights(
            validation["y"].to_numpy(bool), settings.evaluation.population_rate
        )
        cumulative = pd.Series(weight).groupby(validation["probability"].to_numpy()).sum().cumsum()
        percentile = 100 * cumulative / cumulative.iloc[-1]
        reference = pd.DataFrame({"score": percentile.index, "percentile": percentile.to_numpy()})
        return cls(model, settings, reference)

    def score(self, data: Dataset) -> pd.DataFrame:
        """Return each episode's score and its percentile among opioid-naive members."""
        data = select_features(data, self.settings.final.feature_groups)
        probability = self.model.predict(data)
        return pd.DataFrame(
            {
                "id": data.episodes["id"].to_numpy(),
                "score": probability,
                "percentile": np.interp(
                    probability, self.reference["score"], self.reference["percentile"]
                ),
            }
        )

    def score_events(self, raw_events: pd.DataFrame, anchor_day: int = 0) -> pd.DataFrame:
        """Score members from raw event rows; rows after ``anchor_day`` are ignored.

        Raises ``ValueError`` unless every member has a paid opioid fill on ``anchor_day`` and
        no opioid on hand in the period before it that defines an opioid-naive fill.
        """
        raw = raw_events.reindex(columns=list(RAW_COLUMNS)).astype("string")
        with duckdb.connect() as con:
            con.register("raw_events", raw)
            create_events(con, split_expression="'request'")
            con.execute(
                """create table episodes as
                select row_number() over (order by id) - 1 as episode_id, id, split,
                  ?::integer as anchor_day, true as is_index,
                  bool_or(is_opioid_fill and day = ?::integer) as has_anchor,
                  max(day + coalesce(supply, 0)) filter (where is_opioid_fill and day < ?::integer)
                    as last_supply_end
                from events group by id, split""",
                [anchor_day] * 3,
            )
            gap = self.settings.cohort.naive_gap_days
            checks = {
                f"no paid opioid fill (GPI class 65) on day {anchor_day}": "not has_anchor",
                f"an opioid on hand in the {gap} days before day {anchor_day}": (
                    f"anchor_day - last_supply_end < {gap}"
                ),
            }
            for problem, condition in checks.items():
                failing = con.execute(f"select id from episodes where {condition}").fetchall()
                if failing:
                    raise ValueError(f"{len(failing)} member(s) have {problem}")
            data = build_dataset(con, self.settings)
        return self.score(data)

    def save(self, path: Path) -> None:
        """Write the scorer to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a scorer written by :meth:`save`. Only load files you trust: this is a pickle."""
        scorer = joblib.load(path)
        if not isinstance(scorer, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}")
        return scorer


def rank_for_submission(scores: pd.DataFrame) -> pd.DataFrame:
    """Format scores as the challenge asks: highest risk first, ranked from 1."""
    ranked = scores.sort_values(["score", "id"], ascending=[False, True], ignore_index=True)
    return pd.DataFrame(
        {
            "ID": ranked["id"],
            "Predicted_Value": ranked["score"],
            "Individual_Rank": np.arange(1, len(ranked) + 1),
        }
    )
