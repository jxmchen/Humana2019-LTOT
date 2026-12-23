"""Discrimination, calibration and outreach efficiency."""

from collections.abc import Callable, Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def population_weights(oversampled: np.ndarray, population_rate: float) -> np.ndarray:
    """Weight members so that the oversampled group is as common as in the population."""
    share = oversampled.mean()
    return np.where(oversampled, population_rate / share, (1 - population_rate) / (1 - share))


def _bootstrap_rows(strata: np.ndarray, samples: int, seed: int) -> Iterator[np.ndarray]:
    """Resample members within each stratum, such as each outcome class."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    for _ in range(samples):
        yield np.concatenate([rng.choice(group, len(group)) for group in groups])


def bootstrap_interval(
    metric: Metric, y: np.ndarray, score: np.ndarray, samples: int, seed: int
) -> tuple[float, float]:
    """95% percentile interval for a metric."""
    values = [metric(y[rows], score[rows]) for rows in _bootstrap_rows(y, samples, seed)]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_difference(
    metric: Metric, y: np.ndarray, first: np.ndarray, second: np.ndarray, samples: int, seed: int
) -> tuple[float, float, float]:
    """Paired difference ``first - second`` on the same members, with its 95% interval."""
    values = [
        metric(y[rows], first[rows]) - metric(y[rows], second[rows])
        for rows in _bootstrap_rows(y, samples, seed)
    ]
    low, high = np.percentile(values, [2.5, 97.5])
    return metric(y, first) - metric(y, second), float(low), float(high)


def summarise(y: np.ndarray, probability: np.ndarray, samples: int, seed: int) -> dict[str, float]:
    """Headline metrics for one set of predictions."""
    low, high = bootstrap_interval(roc_auc_score, y, probability, samples, seed)
    return {
        "auc": float(roc_auc_score(y, probability)),
        "auc_low": low,
        "auc_high": high,
        "average_precision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "mean_predicted": float(probability.mean()),
        "observed_rate": float(y.mean()),
    }


def outreach_curve(
    y: np.ndarray, score: np.ndarray, weight: np.ndarray, shares: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Recall and precision when contacting the riskiest share of the weighted population.

    Members with tied scores are treated as contacted in random order, so row order cannot
    affect the result.
    """
    ties = pd.DataFrame({"score": score, "contacted": weight, "caught": weight * y})
    totals = ties.groupby("score").sum().sort_index(ascending=False).cumsum()
    contacted = np.concatenate([[0.0], totals["contacted"] / totals["contacted"].iloc[-1]])
    caught = np.concatenate([[0.0], totals["caught"] / totals["caught"].iloc[-1]])
    recall = np.interp(shares, contacted, caught)
    return recall, recall * np.average(y, weights=weight) / np.asarray(shares)


def outreach_table(
    y: np.ndarray,
    score: np.ndarray,
    oversampled: np.ndarray,
    population_rate: float,
    samples: int,
    seed: int,
    shares: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.20),
) -> pd.DataFrame:
    """Outreach recall and precision with 95% intervals, assuming who was oversampled."""

    def curve(rows: np.ndarray) -> np.ndarray:
        weight = population_weights(oversampled[rows], population_rate)
        return np.stack(outreach_curve(y[rows], score[rows], weight, shares))

    recall, precision = curve(np.arange(len(y)))
    strata = 2 * oversampled.astype(int) + y
    draws = np.stack([curve(rows) for rows in _bootstrap_rows(strata, samples, seed)])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        {
            "share_contacted": shares,
            "recall": recall,
            "recall_low": low[0],
            "recall_high": high[0],
            "precision": precision,
            "precision_low": low[1],
            "precision_high": high[1],
        }
    )


def calibration_table(
    y: np.ndarray, probability: np.ndarray, min_cell: int, bins: int = 10
) -> pd.DataFrame:
    """Mean prediction against observed rate, from lowest to highest predictions.

    Starts from equal-sized groups and merges neighbours until each one has at least
    ``min_cell`` members with and without the outcome.
    """
    order = np.argsort(probability, kind="stable")
    groups: list[np.ndarray] = []
    pending = np.array([], dtype=int)
    for part in np.array_split(order, bins):
        pending = np.concatenate([pending, part])
        if min(y[pending].sum(), (1 - y[pending]).sum()) >= min_cell:
            groups.append(pending)
            pending = np.array([], dtype=int)
    if len(pending) and groups:
        groups[-1] = np.concatenate([groups[-1], pending])
    return pd.DataFrame(
        {
            "members": [len(rows) for rows in groups],
            "predicted": [probability[rows].mean() for rows in groups],
            "observed": [y[rows].mean() for rows in groups],
        }
    )
