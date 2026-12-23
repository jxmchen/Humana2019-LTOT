"""Generate ``docs/results.md`` and its charts, so no published number is typed by hand.

Only aggregates are written, and any rate that rests on fewer than ``MIN_CELL`` members with or
without the outcome is withheld.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ltot.config import Settings
from ltot.evaluation import figures
from ltot.evaluation.drift import compare_with_holdout, reweighted_auc
from ltot.evaluation.experiments import ever_reached_ltot, select_features
from ltot.evaluation.metrics import (
    bootstrap_difference,
    calibration_table,
    outreach_table,
    population_weights,
    summarise,
)
from ltot.features.dataset import Dataset
from ltot.features.tabular import FEATURE_GROUPS
from ltot.models.boosting import BoostedTreesModel
from ltot.scorer import Scorer

MIN_CELL = 20
EXPERIMENTS = {
    "catboost": "CatBoost, all features",
    "catboost_idx_opi_rx_med": "CatBoost, no calls",
    "catboost_idx_opi_rx": "CatBoost, pharmacy only",
    "catboost_idx_opi": "CatBoost, opioid claims only",
    "catboost_with_later": "CatBoost, all + later episodes",
    "catboost_gru": "CatBoost + GRU blend, all features",
    "logistic": "Logistic regression, all features",
    "gru": "GRU on event sequence",
    "catboost_idx": "CatBoost, first fill only",
    "codes": "Bag of codes",
    "supply": "Days' supply only",
}
FEATURE_LABELS = {
    "idx_supply": "First fill: days' supply",
    "idx_quantity": "First fill: quantity",
    "idx_units_per_day": "First fill: units per day",
    "idx_mme_per_day": "First fill: daily morphine equivalent",
    "idx_total_mme": "First fill: total morphine equivalent",
    "idx_specialty": "First fill: prescriber type",
    "idx_specialty_detail": "First fill: prescriber specialty",
    "idx_ingredient": "First fill: ingredient",
    "idx_drug": "First fill: exact drug",
    "idx_cost": "First fill: cost",
    "idx_member_cost": "First fill: member's cost",
    "opi_supply_per_year": "Opioid history: days' supply per year",
    "opi_supply_365d": "Opioid history: days' supply, last year",
    "opi_fills_per_year": "Opioid history: fills per year",
    "opi_last_supply": "Opioid history: last fill's supply",
    "opi_longest_fill": "Opioid history: longest single fill",
    "opi_longest_run_days": "Opioid history: longest unbroken run",
    "opi_share_refilled_promptly": "Opioid history: share refilled promptly",
    "opi_days_since_supply_end": "Opioid history: days since last supply",
    "opi_rejects_365d": "Opioid history: rejected claims, last year",
    "opi_rejects_30d": "Opioid history: rejected claims, 30 days",
    "opi_rejects_today": "Opioid history: rejected claims, same day",
    "opi_anchor_drug_used_before": "Opioid history: same drug used before",
    "opi_max_mme": "Opioid history: highest daily dose",
    "opi_runs": "Opioid history: number of separate runs",
    "rx_gabapentinoid_30d": "Gabapentinoid fills, last 30 days",
    "rx_nsaid_30d": "NSAID fills, last 30 days",
    "rx_nsaid_365d": "NSAID fills, last year",
}


def _feature_label(column: str) -> str:
    if column in FEATURE_LABELS:
        return FEATURE_LABELS[column]
    prefix, name = column.split("_", 1)
    return f"{FEATURE_GROUPS[prefix + '_']}: {name.replace('_', ' ')}"


def _markdown(table: pd.DataFrame) -> str:
    rows: list[list[str]] = table.astype(str).to_numpy().tolist()
    lines = [list(table.columns), ["---"] * len(table.columns), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _interval(row: pd.Series | dict[str, float]) -> str:
    return f"{row['auc']:.3f} ({row['auc_low']:.3f} to {row['auc_high']:.3f})"


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _load_predictions(folder: Path) -> dict[str, pd.DataFrame]:
    return {n: pd.read_parquet(folder / f"{n}.parquet").sort_values("id") for n in EXPERIMENTS}


def compare_models(predictions: dict[str, pd.DataFrame], settings: Settings) -> pd.DataFrame:
    """Score every experiment and test its paired difference from the chosen model."""
    samples, seed = settings.evaluation.bootstrap_samples, settings.evaluation.seed
    chosen_key = settings.final.experiment
    chosen = predictions[chosen_key]
    y = chosen["y"].to_numpy()
    rows = []
    for key, name in EXPERIMENTS.items():
        frame = predictions[key]
        if not np.array_equal(frame["id"], chosen["id"]):
            raise ValueError(f"{key} was scored on different members; rerun `make experiments`")
        probability = frame["probability"].to_numpy()
        difference = bootstrap_difference(
            roc_auc_score, y, probability, chosen["probability"].to_numpy(), samples, seed
        )
        rows.append(
            {"name": name, "chosen": key == chosen_key}
            | summarise(y, probability, samples, seed)
            | dict(zip(("difference", "low", "high"), difference, strict=True))
        )
    return pd.DataFrame(rows).sort_values("auc", ascending=False, ignore_index=True)


def subgroup_table(tabular: pd.DataFrame, y: np.ndarray, probability: np.ndarray) -> pd.DataFrame:
    """AUC within clinically meaningful groups."""
    supply, prior = tabular["idx_supply"], tabular["opi_any_prior"]
    groups = {
        "First fill of 7 days or less": supply <= 7,
        "First fill of 8 to 29 days": supply.between(8, 29),
        "First fill of 30 days or more": supply >= 30,
        "No earlier opioid fill": prior == 0,
        "Earlier opioid fills": prior == 1,
        "Earlier unbroken opioid run of 162+ days": tabular["opi_longest_run_days"] >= 162,
    }
    groups |= {
        f"Prescriber: {name.replace('_', ' ')}": tabular["idx_specialty"] == name
        for name in ("primary_care", "surgery", "advanced_practice", "emergency", "dental", "pain")
    }
    rows = []
    for name, mask in groups.items():
        selected = mask.to_numpy(bool)
        observed, predicted = y[selected], probability[selected]
        size, positives = len(observed), int(observed.sum())
        row = {"Group": name, "Members": f"{size:,}"}
        if min(positives, size - positives) < MIN_CELL:
            row |= dict.fromkeys(("LTOT rate in file", "Mean predicted", "AUC"), "withheld")
        else:
            row |= {
                "LTOT rate in file": _percent(observed.mean()),
                "Mean predicted": _percent(predicted.mean()),
                "AUC": f"{roc_auc_score(observed, predicted):.3f}",
            }
        rows.append(row)
    return pd.DataFrame(rows)


def format_outreach(table: pd.DataFrame) -> pd.DataFrame:
    """Turn the outreach numbers into readable columns."""

    def with_interval(name: str) -> list[str]:
        columns = [table[name], table[f"{name}_low"], table[f"{name}_high"]]
        return [
            f"{value:.1%} ({low:.1%} to {high:.1%})"
            for value, low, high in zip(*columns, strict=True)
        ]

    return pd.DataFrame(
        {
            "Riskiest share contacted": table["share_contacted"].map("{:.0%}".format),
            "LTOT cases reached (95% interval)": with_interval("recall"),
            "Contacts who reach LTOT (95% interval)": with_interval("precision"),
            "Contacts per case": (1 / table["precision"]).map("{:.0f}".format),
        }
    )


def cutoff_table(covered_days: np.ndarray, probability: np.ndarray, window: int) -> pd.DataFrame:
    """Check whether the ranking still works if LTOT is defined more or less strictly."""
    rows = []
    for share in (0.80, 0.85, 0.90, 0.95):
        is_ltot = covered_days >= share * window
        rows.append(
            {
                "Days covered to count as LTOT": f"{share * window:.0f} of {window} ({share:.0%})",
                "LTOT rate in file": _percent(is_ltot.mean()),
                "AUC": f"{roc_auc_score(is_ltot, probability):.3f}",
            }
        )
    return pd.DataFrame(rows)


def write_report(settings: Settings, docs: Path) -> None:
    """Build every table and chart from saved predictions and the trained scorer."""
    artifacts, evaluation = settings.paths.artifact_dir, settings.evaluation
    data = Dataset.load(settings.paths.work_dir)
    scorer = Scorer.load(artifacts / "model.joblib")
    predictions = _load_predictions(artifacts / "cv")
    test = pd.read_parquet(artifacts / "test_final.parquet")
    baseline = pd.read_parquet(artifacts / "test_supply.parquet")
    (docs / "figures").mkdir(parents=True, exist_ok=True)

    comparison = compare_models(predictions, settings)
    chosen = predictions[settings.final.experiment]
    drift = compare_with_holdout(
        select_features(data, settings.final.feature_groups), evaluation.seed
    )

    is_index = data.episodes["is_index"].to_numpy()
    labelled = data.take(is_index & data.episodes["label"].notna().to_numpy())
    on_file = data.episodes["split"].eq("competition")
    prior_use = data.tabular["opi_any_prior"][is_index].groupby(data.episodes["split"]).mean()
    by_member = labelled.tabular.set_index(labelled.episodes["id"])

    y, p = test["y"].to_numpy(), test["probability"].to_numpy()
    samples, seed = evaluation.bootstrap_samples, evaluation.seed
    headline = summarise(y, p, samples, seed)
    simple = summarise(y, baseline["probability"].to_numpy(), samples, seed)
    calibration = calibration_table(y, p, MIN_CELL)

    if not isinstance(scorer.model, BoostedTreesModel):
        raise TypeError("the feature importance section needs a CatBoost final model")
    explained = select_features(labelled, settings.final.feature_groups)
    importance = scorer.model.shap_values(explained).abs().mean().sort_values(ascending=False)
    importance.index = [_feature_label(c) for c in importance.index]

    figures.plot_auc_comparison(comparison, docs / "figures" / "models.png")
    figures.plot_supply_risk(
        labelled.tabular, labelled.y, MIN_CELL, docs / "figures" / "supply.png"
    )
    figures.plot_calibration(calibration, docs / "figures" / "calibration.png")
    figures.plot_importance(importance, docs / "figures" / "importance.png")

    models = pd.DataFrame(
        {
            "Model": comparison["name"].where(
                ~comparison["chosen"], comparison["name"] + " **(chosen)**"
            ),
            "AUC (95% interval)": comparison.apply(_interval, axis=1),
            "Average precision": comparison["average_precision"].map("{:.3f}".format),
            "Brier": comparison["brier"].map("{:.3f}".format),
            "AUC minus chosen (95% interval)": [
                "-" if r.chosen else f"{r.difference:+.4f} ({r.low:+.4f} to {r.high:+.4f})"
                for r in comparison.itertuples()
            ],
        }
    )
    final = pd.DataFrame(
        {
            "Model": ["Chosen model", "Days' supply only"],
            "AUC (95% interval)": [_interval(headline), _interval(simple)],
            "Average precision": [f"{m['average_precision']:.3f}" for m in (headline, simple)],
            "Brier": [f"{m['brier']:.3f}" for m in (headline, simple)],
        }
    )

    ever = test["id"].map(ever_reached_ltot(data.episodes)).to_numpy(bool)
    scenarios = {
        "A. Members were oversampled on the outcome after day 0": y == 1,
        "B. Members were oversampled on ever reaching LTOT in 2016 to 2018": ever,
    }
    scores = {"Chosen model": p, "Days' supply only": baseline["probability"].to_numpy()}
    outreach = []
    for scenario, oversampled in scenarios.items():
        weight = population_weights(oversampled, evaluation.population_rate)
        outreach += [
            f"### {scenario}",
            f"Implied LTOT rate after day 0: {np.average(y, weights=weight):.2%}. "
            f"AUC of the chosen model: {roc_auc_score(y, p, sample_weight=weight):.3f}.",
        ]
        for name, score in scores.items():
            table = outreach_table(y, score, oversampled, evaluation.population_rate, samples, seed)
            outreach += [f"{name}:", _markdown(format_outreach(table))]
    later_ltot = ever[y == 0].mean()

    sections = [
        "# Results",
        "Generated by `ltot report`; do not edit by hand. Interpretation is in "
        "[report.md](report.md).",
        "## Locked test set",
        f"{len(y):,} members kept out of all model selection. {_percent(y.mean())} reached LTOT.",
        _markdown(final),
        "![Calibration](figures/calibration.png)",
        f"The riskiest group averages {_percent(calibration['predicted'].iloc[-1])} predicted and "
        f"{_percent(calibration['observed'].iloc[-1])} observed. Groups are merged until each has "
        f"at least {MIN_CELL} members with and without LTOT.",
        "## Outreach at the real-world LTOT rate",
        f"The challenge file oversamples LTOT; the data dictionary gives a population rate of "
        f"{evaluation.population_rate:.2%} but not how members were sampled. "
        f"{_percent(later_ltot)} of test members without LTOT after day 0 reached it after a later "
        "opioid-naive fill, far more than a random sample would show, so scenario B looks more "
        "likely. Both are shown because neither can be confirmed.",
        *outreach,
        "## Model selection",
        f"Five-fold cross-validation on {len(chosen):,} development members.",
        _markdown(models),
        "![Model comparison](figures/models.png)",
        "## Subgroups",
        "Cross-validated predictions of the chosen model. LTOT rates are those of the oversampled "
        "file, far above real-world rates.",
        _markdown(
            subgroup_table(
                by_member.loc[chosen["id"]],
                chosen["y"].to_numpy(),
                chosen["probability"].to_numpy(),
            )
        ),
        "## Sensitivity to the LTOT cutoff",
        "The same cross-validated predictions, judged against stricter and looser definitions. "
        "The looser cutoffs change few labels, so they are a weak test.",
        _markdown(
            cutoff_table(
                labelled.episodes.set_index("id").loc[chosen["id"], "covered_days"].to_numpy(),
                chosen["probability"].to_numpy(),
                settings.cohort.outcome_window_days,
            )
        ),
        "## What drives the score",
        "![Feature importance](figures/importance.png)",
        "![LTOT rate by days' supply](figures/supply.png)",
        "## Data coverage",
        f"{len(labelled):,} of {(index := data.episodes['is_index'] & on_file).sum():,} "
        f"competition members have a determinable outcome. "
        f"{_percent(data.tabular.loc[index.to_numpy(), 'idx_supply'].isna().mean())} have no "
        "recorded supply on day 0.",
        "## Holdout drift",
        f"A classifier separates holdout from competition members with an AUC of "
        f"{drift.separability_auc:.3f} (0.5 means identical). Reweighting the cross-validated "
        f"predictions to resemble the holdout gives an expected AUC of "
        f"{reweighted_auc(chosen, drift.holdout_likeness):.3f}. "
        f"{_percent(prior_use['holdout'])} of holdout members have an earlier opioid fill, against "
        f"{_percent(prior_use['competition'])} of competition members.",
    ]
    (docs / "results.md").write_text("\n\n".join(sections) + "\n")
