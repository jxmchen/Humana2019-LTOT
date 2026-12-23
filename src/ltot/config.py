"""Typed settings loaded from a YAML file."""

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Paths(_Section):
    """Where inputs are read from and outputs are written to."""

    raw_dir: Path
    work_dir: Path
    artifact_dir: Path


class CohortSettings(_Section):
    """Definitions of an opioid-naive anchor and of LTOT."""

    naive_gap_days: int
    outcome_window_days: int
    min_covered_days: int
    max_plausible_supply: int
    assumed_supply: int


class FeatureSettings(_Section):
    """Sequence length."""

    max_sequence_events: int


class EvaluationSettings(_Section):
    """Splitting, resampling and the real-world outcome rate."""

    seed: int
    test_fraction: float
    folds: int
    bootstrap_samples: int
    population_rate: float


class CatBoostSettings(_Section):
    """Hyperparameters of the gradient-boosted trees."""

    iterations: int
    learning_rate: float
    depth: int
    l2_leaf_reg: float
    rsm: float
    thread_count: int


class SequenceSettings(_Section):
    """Hyperparameters of the recurrent network."""

    max_events: int
    embedding_dim: int
    hidden_dim: int
    epochs: int
    batch_size: int
    learning_rate: float
    dropout: float
    min_token_count: int


class ModelSettings(_Section):
    """All model hyperparameters."""

    later_episode_weight: float
    blank_supply_share: float
    catboost: CatBoostSettings
    sequence: SequenceSettings


class FinalModelSettings(_Section):
    """The model selected for deployment."""

    experiment: str
    model: str
    feature_groups: tuple[str, ...]


class Settings(_Section):
    """The full configuration."""

    paths: Paths
    cohort: CohortSettings
    features: FeatureSettings
    evaluation: EvaluationSettings
    models: ModelSettings
    final: FinalModelSettings


def load_settings(path: Path) -> Settings:
    """Read settings, letting ``LTOT_RAW_DIR`` override the raw data folder."""
    raw = yaml.safe_load(path.read_text())
    if override := os.environ.get("LTOT_RAW_DIR"):
        raw["paths"]["raw_dir"] = override
    return Settings.model_validate(raw)
