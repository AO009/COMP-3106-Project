"""Presentation version of the error-vs-k figure, drawn from saved results.

Reads results/td_regression.csv (written by run_td.py) and redraws the MAE vs k
plot with only the six models discussed in the demo, short legend names, and the
demo model (within-student population model + TD offset) drawn thickest. Nothing
is re-evaluated, so the numbers are exactly those in the CSV.

Output:
    results/error_vs_k_final.png

Usage:
    python src/plot_final.py [--results-dir results]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data_utils import resolve_path
from run_personalized import K_VALUES, STYLE, _style_axes
from run_td import TD_STYLE

DEMO_MODEL: str = "td_offset_within"

# (model, param row to plot, legend label, line style), in legend order.
FINAL_LINES: list[tuple[str, str, str, dict[str, str]]] = [
    ("baseline_week_mean", "-", "Week average (baseline)", STYLE["baseline_week_mean"]),
    ("population_knn", "-", "Population k-NN", STYLE["population_knn"]),
    ("individual_mean", "-", "Student's own average", STYLE["individual_mean"]),
    ("blend_shrinkage", "tuned", "Shrinkage blend", STYLE["blend_shrinkage"]),
    ("td_offset", "tuned", "TD offset (k-NN)", TD_STYLE["td_offset"]),
    (DEMO_MODEL, "tuned", "TD offset (within-student) - demo model",
     {"color": "#ec4647", "marker": "o", "linestyle": "-"}),  # next palette slot (red)
]
BASE_LINEWIDTH: float = 2.0
DEMO_LINEWIDTH: float = 3.5


def plot_final(results: pd.DataFrame, out: Path) -> None:
    """Draw MAE vs k for the six demo models, with the demo model emphasised.

    Args:
        results: Metrics table from td_regression.csv (columns model, param, k, MAE).
        out: Output PNG path.

    Raises:
        ValueError: If a required model/param row is missing from the table.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for model, param, label, style in FINAL_LINES:
        rows = results[(results["model"] == model) & (results["param"] == param)]
        if rows.empty:
            raise ValueError(f"No rows for {model} ({param}); rerun src/run_td.py first.")
        rows = rows.sort_values("k")
        is_demo = model == DEMO_MODEL
        ax.plot(rows["k"], rows["MAE"], label=label,
                linewidth=DEMO_LINEWIDTH if is_demo else BASE_LINEWIDTH,
                markersize=7 if is_demo else 6, zorder=3 if is_demo else 2, **style)
    ax.set_xlabel("k = number of the student's own weeks already known")
    ax.set_ylabel("MAE of weekly stress (1-5 scale), lower is better")
    ax.set_title("Prediction error vs personal data (leave-one-student-out)")
    ax.set_xticks(K_VALUES)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Returns:
        Namespace with ``results_dir``.
    """
    parser = argparse.ArgumentParser(description="Draw the final error-vs-k figure.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Folder with td_regression.csv; the figure is saved here.")
    return parser.parse_args()


def main() -> None:
    """Read the saved TD results and write results/error_vs_k_final.png."""
    results_dir = resolve_path(parse_args().results_dir)
    results = pd.read_csv(results_dir / "td_regression.csv", dtype={"param": str})
    out = results_dir / "error_vs_k_final.png"
    plot_final(results, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
