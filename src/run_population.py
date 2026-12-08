"""Step 3: evaluate baselines and population models for weekly stress with LOSO.

Runs every regression and classification model for k = 0..5 and saves:
    results/population_regression.csv
    results/population_classification.csv
    results/confusion_<best classifier>_k0.png
    results/ridge_coefficients.csv     population ridge fit on all students, original units

Usage (from the repo root):
    python src/run_population.py [--data data/weekly.csv] [--results-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from data_utils import STRESS_LEVELS, TARGET_CLF, impute_from_train, prepare_data, resolve_path
from evaluate import K_VALUES, pooled_confusion, run_loso, summarize
from models import (ModelSpec, population_classification_specs, population_regression_specs,
                    ridge_coefficients, tuned_population_ridge)


def evaluate_specs(df: pd.DataFrame, specs: list[ModelSpec]) -> pd.DataFrame:
    """Run LOSO for each model spec and concatenate the predictions.

    Args:
        df: Modelling table.
        specs: Models to evaluate (all of the same task).

    Returns:
        Concatenated prediction table from run_loso().
    """
    preds = []
    for spec in specs:
        print(f"  running {spec.name} ...", flush=True)
        preds.append(run_loso(df, spec, K_VALUES))
    return pd.concat(preds, ignore_index=True)


def plot_confusion(preds: pd.DataFrame, model: str, k: int, out: Path) -> None:
    """Save a pooled confusion-matrix plot for one model at one k.

    Args:
        preds: Classification predictions from run_loso().
        model: Model name to plot.
        k: Value of k to plot.
        out: Output PNG path.
    """
    subset = preds[(preds["model"] == model) & (preds["k"] == k)]
    disp = ConfusionMatrixDisplay(pooled_confusion(subset), display_labels=STRESS_LEVELS)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{model}, k={k} (LOSO, pooled)")
    ax.set_xlabel("Predicted stress level")
    ax.set_ylabel("True stress level")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def report_ridge_coefficients(df: pd.DataFrame, out: Path) -> pd.Series:
    """Fit the tuned population ridge on all students and save its coefficients.

    Coefficients are in original units: change in stress (1-5 scale) per extra
    deadline, per extra hour of sleep, per unit of sleep quality, per week.

    Args:
        df: Modelling table (sleep imputed here with the all-student medians).
        out: Output CSV path.

    Returns:
        Coefficients (plus intercept), indexed by feature.
    """
    (train,) = impute_from_train(df)
    model = tuned_population_ridge(train)
    coef = ridge_coefficients(model)
    alpha = model.named_steps["ridge"].alpha
    table = coef.rename("coefficient").rename_axis("feature").reset_index()
    table["ridge_alpha"] = alpha
    table.to_csv(out, index=False)
    units = {"week": "per week of term", "deadlines_total": "per extra deadline",
             "sleep_hours_mean": "per extra hour of sleep",
             "sleep_quality_mean": "per unit of sleep quality (1-4)", "intercept": ""}
    print(f"\n=== Population ridge on all {df['uid'].nunique()} students "
          f"(alpha = {alpha:g}), stress change in original units ===")
    for feature, value in coef.items():
        print(f"  {feature:20s} {value:+.3f}  {units[feature]}")
    return coef


def print_data_summary(df: pd.DataFrame) -> None:
    """Print the number of students, student-weeks and the class balance.

    Args:
        df: Modelling table.
    """
    print(f"After filtering: {df['uid'].nunique()} students, {len(df)} student-weeks")
    counts = df[TARGET_CLF].value_counts().reindex(STRESS_LEVELS, fill_value=0)
    shares = (counts / counts.sum() * 100).round(1)
    print("Stress level counts: " + ", ".join(f"{lvl}={counts[lvl]} ({shares[lvl]}%)"
                                              for lvl in STRESS_LEVELS))
    missing = df[["sleep_hours_mean", "sleep_quality_mean"]].isna().sum().to_dict()
    print(f"Rows with missing sleep features (imputed per LOSO round): {missing}\n")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Returns:
        Namespace with ``data`` and ``results_dir``.
    """
    parser = argparse.ArgumentParser(description="Evaluate baselines and population models (LOSO).")
    parser.add_argument("--data", type=Path, default=Path("data/weekly.csv"),
                        help="weekly table from load_data.py (default: data/weekly.csv)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="folder for result tables and figures (default: results)")
    return parser.parse_args()


def main() -> None:
    """Run all population experiments, save results and print summary tables."""
    args = parse_args()
    results_dir = resolve_path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_data(args.data)
    print_data_summary(df)

    print("Regression:")
    reg = summarize(evaluate_specs(df, population_regression_specs()), "regression")
    print("Classification:")
    clf_preds = evaluate_specs(df, population_classification_specs())
    clf = summarize(clf_preds, "classification")

    reg.to_csv(results_dir / "population_regression.csv", index=False)
    clf.to_csv(results_dir / "population_classification.csv", index=False)

    report_ridge_coefficients(df, results_dir / "ridge_coefficients.csv")

    best = clf[(clf["k"] == 0) & ~clf["model"].str.startswith("baseline")] \
        .sort_values("macro_F1", ascending=False)["model"].iloc[0]
    fig_path = results_dir / f"confusion_{best}_k0.png"
    plot_confusion(clf_preds, best, 0, fig_path)

    pd.set_option("display.width", 120)
    print("\n=== Regression (stress_mean, LOSO) ===")
    print(reg.round(3).to_string(index=False))
    print("\n=== Regression MAE by k (rows = model) ===")
    print(reg.pivot(index="model", columns="k", values="MAE").round(3).to_string())
    print("\n=== Classification (low/medium/high, LOSO) ===")
    print(clf.round(3).to_string(index=False))
    for model in clf["model"].unique():
        cm = pooled_confusion(clf_preds[(clf_preds["model"] == model) & (clf_preds["k"] == 0)])
        print(f"\nConfusion k=0, {model} (rows=true, cols=pred; low/medium/high):\n{cm}")
    print(f"\nSaved results to {results_dir.relative_to(resolve_path(Path('.')))}/ "
          f"(best classifier at k=0: {best} -> {fig_path.name})")


if __name__ == "__main__":
    main()
