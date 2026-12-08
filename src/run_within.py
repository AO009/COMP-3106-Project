"""Within-student vs between-student load effect: slopes table and report figure.

Fits the within-student population model (models.tuned_population_within) on all
filtered students and saves its slopes in original units, then draws the figure
that motivates it: across all student-weeks stress is flat in deadlines, but
within a student a week with more deadlines than usual is more stressful.

Saves:
    results/within_coefficients.csv   slopes per feature (stress change per unit)
    results/within_vs_between.png     left: raw stress vs deadlines; right: within-student
                                      deviations; each with a least-squares line and r

Usage (from the repo root):
    python src/run_within.py [--data data/weekly.csv] [--results-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from data_utils import TARGET_REG, impute_from_train, prepare_data, resolve_path
from models import centre_within_students, tuned_population_within

UNITS: dict[str, str] = {
    "week": "per week of term",
    "deadlines_total": "per extra deadline",
    "sleep_hours_mean": "per extra hour of sleep",
    "sleep_quality_mean": "per unit of sleep quality (1-4)",
}
POINT_COLOR: str = "#257de0"
LINE_COLOR: str = "#1f1f1f"
JITTER: float = 0.12  # horizontal jitter for the integer deadline counts (display only)
SEED: int = 3106


def save_coefficients(train: pd.DataFrame, out: Path) -> pd.Series:
    """Fit the within-student model on all students, print and save its slopes.

    Args:
        train: Imputed modelling table (all students).
        out: Output CSV path.

    Returns:
        Slopes indexed by feature.
    """
    model = tuned_population_within(train)
    coef = model.coefficients()
    table = coef.rename("slope").rename_axis("feature").reset_index()
    table["unit"] = table["feature"].map(UNITS)
    table["ridge_alpha"] = model.alpha
    table.to_csv(out, index=False)
    print(f"=== Within-student slopes, all {train['uid'].nunique()} students "
          f"(ridge alpha = {model.alpha:g}), stress change in original units ===")
    for feature, value in coef.items():
        print(f"  {feature:20s} {value:+.3f}  {UNITS[feature]}")
    print(f"  deadlines > 0: {coef['deadlines_total'] > 0};  "
          f"sleep hours < 0: {coef['sleep_hours_mean'] < 0}")
    return coef


def _panel(ax: plt.Axes, x: pd.Series, y: pd.Series, title: str, xlabel: str,
           ylabel: str, rng: np.random.Generator) -> None:
    """Scatter with jitter, least-squares line and Pearson r in the title.

    Args:
        ax: Axes to draw on.
        x: Deadlines (raw or deviations).
        y: Stress (raw or deviations).
        title: Panel title (r is appended).
        xlabel: x-axis label.
        ylabel: y-axis label.
        rng: Random generator for the jitter.
    """
    r, p = pearsonr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    ax.scatter(x + rng.uniform(-JITTER, JITTER, len(x)), y, s=14, alpha=0.45,
               color=POINT_COLOR, edgecolor="none")
    grid = np.linspace(x.min(), x.max(), 50)
    ax.plot(grid, intercept + slope * grid, color=LINE_COLOR, lw=2)
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
    ax.set_title(f"{title}\nr = {r:+.2f} ({p_text}), slope = {slope:+.2f} per deadline",
                 fontsize=10, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_within_vs_between(df: pd.DataFrame, out: Path) -> None:
    """Two panels: stress vs deadlines across student-weeks, and within students.

    Args:
        df: Modelling table (deadlines and stress have no missing values).
        out: Output PNG path.
    """
    centred = centre_within_students(df)
    rng = np.random.default_rng(SEED)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    _panel(left, df["deadlines_total"], df[TARGET_REG],
           "Across all student-weeks", "deadlines in the week",
           "stress (1 = feeling great ... 5 = stressed out)", rng)
    _panel(right, centred["deadlines_total"], centred[TARGET_REG],
           "Within each student", "deadlines minus the student's own mean",
           "stress minus the student's own mean", rng)
    right.axhline(0, color="#9c9c9c", lw=0.8)
    right.axvline(0, color="#9c9c9c", lw=0.8)
    fig.suptitle(f"Deadlines and stress: {df['uid'].nunique()} students, "
                 f"{len(df)} student-weeks (points jittered horizontally)",
                 fontsize=10, x=0.01, ha="left", color="#5c5c5c")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Returns:
        Namespace with ``data`` and ``results_dir``.
    """
    parser = argparse.ArgumentParser(description="Within- vs between-student load effect.")
    parser.add_argument("--data", type=Path, default=Path("data/weekly.csv"),
                        help="weekly table from load_data.py (default: data/weekly.csv)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="folder for the CSV and figure (default: results)")
    return parser.parse_args()


def main() -> None:
    """Save the within-student slopes and the within-vs-between figure."""
    args = parse_args()
    results_dir = resolve_path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df = prepare_data(args.data)
    (train,) = impute_from_train(df)
    save_coefficients(train, results_dir / "within_coefficients.csv")
    plot_within_vs_between(df, results_dir / "within_vs_between.png")
    print(f"Saved within_coefficients.csv and within_vs_between.png to {results_dir}")


if __name__ == "__main__":
    main()
