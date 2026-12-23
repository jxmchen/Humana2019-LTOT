"""Find opioid-naive episodes and label them for long-term opioid therapy (LTOT).

An *episode* is one opioid-naive fill (its ``anchor_day``) and the 180 days that follow.
Each member's day 0 is the episode the challenge asks about (``is_index``). Later naive
episodes of competition members can add training data but are never used for evaluation.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from ltot.config import CohortSettings


@dataclass(frozen=True)
class CoverageBounds:
    """Covered days if blank supplies are counted as zero, and as the longest plausible fill."""

    lower: np.ndarray
    upper: np.ndarray


def covered_days(
    row: np.ndarray, start: np.ndarray, supply: np.ndarray, n_rows: int, window: int
) -> np.ndarray:
    """Count distinct days in ``[0, window)`` with an opioid on hand, for each row.

    ``start`` is the fill day relative to the anchor. Overlapping fills are counted once.
    """
    inside = (start >= 0) & (start < window) & (supply > 0)
    row, start = row[inside], start[inside].astype(int)
    end = np.minimum(start + supply[inside].astype(int), window)
    change = np.zeros((n_rows, window + 1), dtype=np.int32)
    np.add.at(change, (row, start), 1)
    np.add.at(change, (row, end), -1)
    return (change.cumsum(axis=1)[:, :window] > 0).sum(axis=1)


def find_later_anchors(
    fills: pd.DataFrame, last_day: pd.Series, settings: CohortSettings
) -> pd.DataFrame:
    """Find opioid-naive fills after day 0 whose outcome window was fully observed."""
    fills = fills.sort_values(["id", "day"], kind="stable")
    end = fills["day"] + fills["supply"].fillna(settings.assumed_supply)
    supply_ends = end.groupby(fills["id"]).cummax().groupby(fills["id"]).shift()
    is_naive = fills["day"] - supply_ends >= settings.naive_gap_days
    observed = fills["day"] + settings.outcome_window_days <= fills["id"].map(last_day)
    later = fills.loc[is_naive & observed & (fills["day"] > 0), ["id", "day"]]
    return later.drop_duplicates().rename(columns={"day": "anchor_day"})


def label_episodes(
    episodes: pd.DataFrame, fills: pd.DataFrame, settings: CohortSettings
) -> pd.DataFrame:
    """Add ``covered_days`` and ``label``; the label is missing where it cannot be determined."""
    episodes = episodes.reset_index(drop=True)
    joined = episodes.reset_index(names="row")[["row", "id", "anchor_day"]].merge(fills, on="id")
    start = (joined["day"] - joined["anchor_day"]).to_numpy()
    row = joined["row"].to_numpy()
    supply_known = joined["supply"].notna().to_numpy()

    def coverage(blank_supply: int) -> np.ndarray:
        supply = joined["supply"].fillna(blank_supply).to_numpy()
        return covered_days(row, start, supply, len(episodes), settings.outcome_window_days)

    bounds = CoverageBounds(lower=coverage(0), upper=coverage(settings.max_plausible_supply))
    is_ltot = bounds.lower >= settings.min_covered_days
    is_certain = is_ltot == (bounds.upper >= settings.min_covered_days)
    # Blank anchor supplies are excluded whatever the outcome. Keeping only the certain ones
    # would keep the negatives alone and teach the model that a blank supply means no risk.
    has_known_anchor = np.isin(np.arange(len(episodes)), row[(start == 0) & supply_known])

    label = pd.Series(is_ltot.astype(float)).where(is_certain & has_known_anchor)
    is_labelled_split = episodes["split"].eq("competition")
    return episodes.assign(
        covered_days=pd.Series(bounds.lower).where(is_labelled_split),
        label=label.where(is_labelled_split),
    )


def create_episodes(con: duckdb.DuckDBPyConnection, settings: CohortSettings) -> pd.DataFrame:
    """Build the ``episodes`` table from ``events`` and return it."""
    fills = con.execute("select id, day, supply from events where is_opioid_fill").df()
    members = con.execute(
        "select id, any_value(split) as split, max(day) as last_day from events group by id"
    ).df()
    index = members[["id", "split"]].assign(anchor_day=0, is_index=True)
    later = find_later_anchors(fills, members.set_index("id")["last_day"], settings)
    later = later.assign(split="competition", is_index=False)
    episodes = pd.concat([index, later], ignore_index=True)
    episodes = episodes.sort_values(["split", "id", "anchor_day"], ignore_index=True)
    episodes = label_episodes(episodes, fills, settings)
    episodes.insert(0, "episode_id", np.arange(len(episodes)))
    con.register("episodes_frame", episodes)
    con.execute("create or replace table episodes as select * from episodes_frame")
    con.unregister("episodes_frame")
    return episodes
