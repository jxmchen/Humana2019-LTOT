"""Command line entry point."""

from pathlib import Path
from typing import Annotated

import duckdb
import pandas as pd
import typer

from ltot.config import load_settings
from ltot.data.cohort import create_episodes
from ltot.data.events import load_raw_files
from ltot.evaluation.experiments import cross_validate, evaluate_locked_test, select_features
from ltot.evaluation.metrics import summarise
from ltot.evaluation.report import write_report
from ltot.features.dataset import Dataset, build_dataset
from ltot.scorer import Scorer, rank_for_submission

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
ConfigOption = Annotated[Path, typer.Option("--config", help="Settings file.")]
DEFAULT_CONFIG = Path("configs/default.yaml")
EVENTS_DATABASE = "events.duckdb"
MODEL_FILE = "model.joblib"


@app.command()
def ingest(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Load the raw CSV files into a typed event database."""
    settings = load_settings(config)
    settings.paths.work_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(settings.paths.work_dir / EVENTS_DATABASE)) as con:
        load_raw_files(con, settings.paths.raw_dir)


@app.command()
def features(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Label episodes and compute model inputs from the event database."""
    settings = load_settings(config)
    with duckdb.connect(str(settings.paths.work_dir / EVENTS_DATABASE)) as con:
        create_episodes(con, settings.cohort)
        data = build_dataset(con, settings)
    data.save(settings.paths.work_dir)
    summary = data.episodes.groupby(["split", "is_index"])["label"].agg(["size", "count", "mean"])
    typer.echo(summary.to_string())
    typer.echo(f"{data.tabular.shape[1]} features")


@app.command()
def cv(
    model: Annotated[str, typer.Argument(help="Model name, or a blend such as catboost+codes.")],
    config: ConfigOption = DEFAULT_CONFIG,
    groups: Annotated[
        str | None, typer.Option(help="Comma-separated feature groups, e.g. idx_,opi_.")
    ] = None,
    later_weight: Annotated[
        float | None, typer.Option(help="Override the weight of later episodes.")
    ] = None,
    tag: Annotated[str | None, typer.Option(help="Name of the saved predictions.")] = None,
) -> None:
    """Cross-validate one model on development members and save its predictions."""
    settings = load_settings(config)
    if later_weight is not None:
        models = settings.models.model_copy(update={"later_episode_weight": later_weight})
        settings = settings.model_copy(update={"models": models})
    data = Dataset.load(settings.paths.work_dir)
    data = select_features(data, tuple(groups.split(",")) if groups else None)
    predictions = cross_validate(model, data, settings)
    folder = settings.paths.artifact_dir / "cv"
    folder.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(folder / f"{tag or model}.parquet")
    scores = summarise(
        predictions["y"].to_numpy(),
        predictions["probability"].to_numpy(),
        settings.evaluation.bootstrap_samples,
        settings.evaluation.seed,
    )
    typer.echo(f"{tag or model}: " + "  ".join(f"{k}={v:.4f}" for k, v in scores.items()))


@app.command()
def test(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Score the locked test set with the final model and the simple baseline."""
    settings = load_settings(config)
    data = Dataset.load(settings.paths.work_dir)
    chosen = select_features(data, settings.final.feature_groups)
    settings.paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    for name, model in (("final", settings.final.model), ("supply", "supply")):
        predictions = evaluate_locked_test(model, chosen, settings)
        predictions.to_parquet(settings.paths.artifact_dir / f"test_{name}.parquet")


@app.command()
def train(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Fit the final model on all labelled members and save it."""
    settings = load_settings(config)
    validation = pd.read_parquet(
        settings.paths.artifact_dir / "cv" / f"{settings.final.experiment}.parquet"
    )
    scorer = Scorer.train(Dataset.load(settings.paths.work_dir), settings, validation)
    scorer.save(settings.paths.artifact_dir / MODEL_FILE)


@app.command()
def submit(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Score the challenge holdout in the submission format."""
    settings = load_settings(config)
    data = Dataset.load(settings.paths.work_dir)
    holdout = data.take(data.episodes["split"].eq("holdout").to_numpy())
    scores = Scorer.load(settings.paths.artifact_dir / MODEL_FILE).score(holdout)
    path = settings.paths.artifact_dir / "submission.csv"
    rank_for_submission(scores).to_csv(path, index=False)
    typer.echo(f"{len(scores):,} members scored: {path}")


@app.command()
def report(config: ConfigOption = DEFAULT_CONFIG, docs: Path = Path("docs")) -> None:
    """Write docs/results.md and its charts."""
    write_report(load_settings(config), docs)
