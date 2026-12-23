"""The bundle of inputs that every model receives."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import duckdb
import numpy as np
import pandas as pd

from ltot.config import Settings
from ltot.features.history import create_history
from ltot.features.sequences import build_sequences
from ltot.features.tabular import build_tabular

# Everything that is missing together when the anchor claim's supply fields are blank.
ANCHOR_SUPPLY_COLUMNS = (
    "idx_supply",
    "idx_quantity",
    "idx_units_per_day",
    "idx_mme_per_day",
    "idx_total_mme",
    "idx_extended_release",
)


@dataclass(frozen=True)
class Dataset:
    """Row-aligned episodes, tabular features and event sequences."""

    episodes: pd.DataFrame
    tabular: pd.DataFrame
    sequences: pd.DataFrame

    def __len__(self) -> int:
        return len(self.episodes)

    @property
    def y(self) -> np.ndarray:
        """Labels as integers; only valid once unlabelled episodes are removed."""
        return self.episodes["label"].to_numpy().astype(int)

    def take(self, selection: np.ndarray) -> Self:
        """Select rows by boolean mask or integer position."""
        positions = np.arange(len(self))[selection]
        return type(self)(
            self.episodes.iloc[positions],
            self.tabular.iloc[positions],
            self.sequences.iloc[positions],
        )

    def with_columns(self, columns: list[str]) -> Self:
        """Keep only some tabular features."""
        return type(self)(self.episodes, self.tabular[columns], self.sequences)

    def append(self, other: Self) -> Self:
        """Stack another dataset below this one."""
        return type(self)(
            pd.concat([self.episodes, other.episodes]),
            pd.concat([self.tabular, other.tabular]),
            pd.concat([self.sequences, other.sequences]),
        )

    def without_anchor_supply(self) -> Self:
        """Blank the anchor fill's supply fields, as about 1% of real records have them."""
        blanked = self.tabular.copy()
        blanked[[c for c in ANCHOR_SUPPLY_COLUMNS if c in blanked]] = np.nan
        return type(self)(self.episodes, blanked, self.sequences)

    def save(self, folder: Path) -> None:
        """Write the three tables as Parquet."""
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("episodes", "tabular", "sequences"):
            getattr(self, name).to_parquet(folder / f"{name}.parquet")

    @classmethod
    def load(cls, folder: Path) -> Self:
        """Read tables written by :meth:`save`."""
        names = ("episodes", "tabular", "sequences")
        return cls(*(pd.read_parquet(folder / f"{name}.parquet") for name in names))


def build_dataset(con: duckdb.DuckDBPyConnection, settings: Settings) -> Dataset:
    """Compute all model inputs from the ``events`` and ``episodes`` tables on ``con``."""
    create_history(con)
    return Dataset(
        episodes=con.execute("select * from episodes order by episode_id").df(),
        tabular=build_tabular(con),
        sequences=build_sequences(con, settings.features.max_sequence_events),
    )
