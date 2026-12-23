"""Static charts for the report."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "svg.hashsalt": "ltot",
    }
)


def _save(axes: Axes, title: str, path: Path) -> None:
    axes.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=22)
    axes.tick_params(length=0)
    plt.savefig(path, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close("all")


def plot_auc_comparison(table: pd.DataFrame, path: Path) -> None:
    """Dots with 95% intervals, one row per model; the chosen model is highlighted."""
    table = table.iloc[::-1].reset_index(drop=True)
    _, axes = plt.subplots(figsize=(8, 0.42 * len(table) + 1))
    colors = [ORANGE if chosen else BLUE for chosen in table["chosen"]]
    axes.hlines(table.index, table["auc_low"], table["auc_high"], colors=colors, lw=2)
    axes.scatter(table["auc"], table.index, c=colors, s=70, edgecolors="white", lw=2, zorder=3)
    for row, auc, high in zip(table.index, table["auc"], table["auc_high"], strict=True):
        axes.text(high + 0.002, row, f"{auc:.3f}", va="center", color=INK)
    axes.set_yticks(table.index, table["name"])
    axes.set_xlabel("Cross-validated AUC with 95% interval (axis does not start at 0)")
    axes.set_xlim(table["auc_low"].min() - 0.01, table["auc_high"].max() + 0.015)
    axes.grid(axis="x", color=GRID)
    axes.spines["left"].set_visible(False)
    _save(axes, "Pharmacy data alone (orange) performs about the same as all data", path)


def plot_supply_risk(tabular: pd.DataFrame, y: np.ndarray, min_cell: int, path: Path) -> None:
    """LTOT rate by anchor days' supply, split by earlier opioid use."""
    labels = ["1-3", "4-5", "6-7", "8-14", "15-29", "30", "31-90"]
    band = pd.cut(tabular["idx_supply"], [0, 3, 5, 7, 14, 29, 30, 90], labels=labels)
    prior = np.where(tabular["opi_any_prior"].eq(1), "prior", "none")
    frame = pd.DataFrame({"band": band.to_numpy(), "prior": prior, "y": y})
    cells = frame.groupby(["band", "prior"], observed=True)["y"].agg(["size", "sum", "mean"])
    enough = np.minimum(cells["sum"], cells["size"] - cells["sum"]) >= min_cell
    rates = cells["mean"].where(enough).unstack().reindex(labels)
    _, axes = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(labels))
    names = {"none": "No earlier opioid fill on record", "prior": "Earlier opioid fills"}
    for offset, (key, color) in zip(
        (-0.19, 0.19), (("none", BLUE), ("prior", ORANGE)), strict=True
    ):
        bars = axes.bar(x + offset, rates[key] * 100, 0.35, color=color, label=names[key])
        axes.bar_label(bars, fmt="%.0f", padding=2, color=INK, fontsize=9)
    axes.set_xticks(x, labels)
    axes.set_xlabel("Days' supply of the first opioid-naive fill")
    axes.set_ylabel("LTOT in the oversampled file (%)")
    axes.grid(axis="y", color=GRID)
    axes.legend(frameon=False, loc="upper left")
    _save(axes, "LTOT is more common after longer first fills and earlier opioid use", path)


def plot_calibration(table: pd.DataFrame, path: Path) -> None:
    """Predicted against observed rate, from lowest to highest predictions."""
    _, axes = plt.subplots(figsize=(4.8, 4.6))
    axes.plot([0, 100], [0, 100], color=MUTED, lw=1.5, ls=(0, (4, 3)))
    axes.text(62, 52, "Perfect calibration", color=MUTED, fontsize=9)
    axes.plot(table["predicted"] * 100, table["observed"] * 100, color=BLUE, lw=2)
    axes.scatter(
        table["predicted"] * 100,
        table["observed"] * 100,
        c=BLUE,
        s=60,
        edgecolors="white",
        lw=2,
        zorder=3,
    )
    axes.set_xlabel("Mean predicted LTOT (%)")
    axes.set_ylabel("Observed LTOT (%)")
    axes.grid(color=GRID)
    _save(axes, "Calibration on the challenge sample\n(not real-world risk)", path)


def plot_importance(importance: pd.Series, path: Path) -> None:
    """Mean absolute SHAP value of the most influential features."""
    top = importance.head(15).iloc[::-1]
    _, axes = plt.subplots(figsize=(8, 5))
    bars = axes.barh(top.index, top.to_numpy(), 0.6, color=BLUE)
    axes.bar_label(bars, fmt="%.2f", padding=3, color=INK, fontsize=9)
    axes.set_xlabel("Average effect on the prediction (mean |SHAP|, log-odds)")
    axes.set_xticks([])
    axes.spines[["left", "bottom"]].set_visible(False)
    _save(axes, "The first fill and opioid history contribute most to the score", path)
