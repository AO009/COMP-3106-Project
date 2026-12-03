"""Step 4: evaluate individual and weighted-blend (personalized) stress models with LOSO.

Uses the same filtered data, LOSO loop and test rows per k as Step 3
(src/run_population.py), so the numbers are directly comparable. Saves:
    results/personalized_regression.csv
    results/paired_tests_shrinkage.csv
    results/error_vs_k.png   (main figure: MAE vs number of known weeks k)
    results/error_vs_w.png   (MAE vs blend weight w at k = 3)

Usage (from the repo root):
    python src/run_personalized.py [--data data/weekly.csv] [--results-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed
import matplotlib.pyplot as plt
import pandas as pd

from data_utils import prepare_data, resolve_path
from evaluate import K_VALUES, paired_comparison, summarize
from models import (BLENDS, ModelSpec, TunedBlend, fit_individual_ridge, fit_knn_regressor,
                    fit_running_mean, fit_week_mean)
from run_population import evaluate_specs

W_FIGURE_K: int = 3  # k at which MAE vs w is plotted
# Pre-specified main personalized method, used for the paired tests.
MAIN_METHOD: str = "blend_shrinkage_tuned"
REFERENCES: tuple[str, ...] = ("population_knn", "individual_mean")
ALPHA: float = 0.05

# Fixed colour, marker and line style per model (same entity -> same colour in
# both figures). Colours follow the categorical order of the project palette;
# the week-mean baseline is a neutral grey reference line.
STYLE: dict[str, dict[str, str]] = {
    "baseline_week_mean": {"color": "#8a8a8a", "marker": "", "linestyle": "--"},
    "population_knn": {"color": "#257de0", "marker": "o", "linestyle": "-"},
    "individual_mean": {"color": "#f47230", "marker": "s", "linestyle": "-"},
    "individual_ridge": {"color": "#00b894", "marker": "^", "linestyle": ":"},
    "blend_rows_knn": {"color": "#f2a600", "marker": "D", "linestyle": "-"},
    "blend_rows_tree": {"color": "#ee7fac", "marker": "v", "linestyle": "-"},
    "blend_shrinkage": {"color": "#008a17", "marker": "P", "linestyle": "-"},
}


def build_specs() -> tuple[list[ModelSpec], dict[str, tuple[str, str]], dict[str, TunedBlend]]:
    """Create every model evaluated in Step 4.

    Returns:
        (specs, meta, tuned): the ModelSpecs; a map from spec name to
        (model, w label); and the TunedBlend objects (which log the chosen w).
    """
    specs = [
        ModelSpec("baseline_week_mean", "regression", fit_week_mean),
        ModelSpec("population_knn", "regression", fit_knn_regressor),
        ModelSpec("individual_mean", "regression", fit_running_mean, uses_seen=True),
        ModelSpec("individual_ridge", "regression", fit_individual_ridge, uses_seen=True),
    ]
    meta = {spec.name: (spec.name, "-") for spec in specs}
    tuned: dict[str, TunedBlend] = {}
    for blend in BLENDS:
        for w in blend.w_grid:
            name = f"{blend.name}_w{w}"
            specs.append(ModelSpec(name, "regression", blend.fixed(w), uses_seen=True))
            meta[name] = (blend.name, str(w))
        tuned[blend.name] = TunedBlend(blend)
        name = f"{blend.name}_tuned"
        specs.append(ModelSpec(name, "regression", tuned[blend.name], uses_seen=True))
        meta[name] = (blend.name, "tuned")
    return specs, meta, tuned


def paired_tests(
    preds: pd.DataFrame,
    method: str = MAIN_METHOD,
    references: tuple[str, ...] = REFERENCES,
    ks: list[int] = K_VALUES,
) -> pd.DataFrame:
    """Compare a pre-specified main method with each reference model at every k.

    Uses a Wilcoxon signed-rank test on per-student MAE and a Bonferroni
    correction over all tests that could be run (comparisons where the two
    models are identical for every student, e.g. shrinkage vs population_knn at
    k = 0, have no test and get p = NaN).

    Args:
        preds: Predictions of all models (spec names in ``model``).
        method: Spec name of the main personalized method.
        references: Spec names of the models to compare against.
        ks: Values of k to test.

    Returns:
        One row per (k, comparison) with n_students, wins, losses, ties, p_value,
        bonferroni_alpha and passes_bonferroni.
    """
    rows = []
    for k in ks:
        challenger = preds[(preds["model"] == method) & (preds["k"] == k)]
        for reference in references:
            ref = preds[(preds["model"] == reference) & (preds["k"] == k)]
            rows.append({"k": k, "comparison": f"{method} vs {reference}",
                         **paired_comparison(challenger, ref)})
    tests = pd.DataFrame(rows)
    n_tests = int(tests["p_value"].notna().sum())
    tests["bonferroni_alpha"] = ALPHA / n_tests
    tests["passes_bonferroni"] = tests["p_value"] < tests["bonferroni_alpha"]
    return tests


def chosen_w_summary(tuned: dict[str, TunedBlend]) -> pd.DataFrame:
    """Summarize the weights chosen by the tuned blends inside the LOSO rounds.

    Args:
        tuned: TunedBlend objects after evaluation.

    Returns:
        One row per (blend, k) with the median, min, max and counts of chosen w.
    """
    rows = []
    for name, tb in tuned.items():
        choices = pd.DataFrame(tb.choices, columns=["k", "w"])
        for k, group in choices.groupby("k"):
            counts = group["w"].value_counts().sort_index()
            rows.append({"blend": name, "k": k, "median_w": group["w"].median(),
                         "min_w": group["w"].min(), "max_w": group["w"].max(),
                         "counts": ", ".join(f"w={w}:{n}" for w, n in counts.items())})
    return pd.DataFrame(rows)


def plot_error_vs_k(results: pd.DataFrame, out: Path,
                    styles: dict[str, dict[str, str]] = STYLE) -> None:
    """Plot pooled MAE vs k for the reference models, individual models and tuned blends.

    Args:
        results: Metrics table with columns model, w, k, MAE.
        out: Output PNG path.
        styles: Models to draw (in legend order) and their line styles.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for model, style in styles.items():
        rows = results[(results["model"] == model) & results["w"].isin(["-", "tuned"])]
        if model.startswith("blend"):
            label = f"{model} (tuned w)"
        elif model.startswith("td_"):
            label = f"{model} (tuned alpha)"
        else:
            label = model
        ax.plot(rows["k"], rows["MAE"], label=label, linewidth=2, markersize=6, **style)
    ax.set_xlabel("k = number of the student's own weeks already known")
    ax.set_ylabel("MAE of weekly stress (1-5 scale), lower is better")
    ax.set_title("Prediction error vs personal data (leave-one-student-out)")
    ax.set_xticks(K_VALUES)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_error_vs_w(results: pd.DataFrame, k: int, out: Path) -> None:
    """Plot pooled MAE vs blend weight w at one k, with reference lines.

    Args:
        results: Metrics table with columns model, w, k, MAE.
        k: Number of known weeks to plot.
        out: Output PNG path.
    """
    at_k = results[results["k"] == k]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for blend in BLENDS:
        rows = at_k[(at_k["model"] == blend.name) & (at_k["w"] != "tuned")]
        ax.plot(rows["w"].astype(float), rows["MAE"], label=blend.name, linewidth=2,
                markersize=6, **STYLE[blend.name])
    for ref in ("population_knn", "individual_mean"):
        mae = float(at_k.loc[at_k["model"] == ref, "MAE"].iloc[0])
        ax.axhline(mae, color=STYLE[ref]["color"], linestyle="--", linewidth=1.5,
                   label=f"{ref} (reference)")
    ax.set_xscale("log")
    all_w = sorted({w for blend in BLENDS for w in blend.w_grid})
    ax.set_xticks(all_w, labels=[f"{w:g}" for w in all_w])
    ax.minorticks_off()
    ax.set_xlabel("w = weight of the student's own weeks (log scale)")
    ax.set_ylabel("MAE of weekly stress (1-5 scale)")
    ax.set_title(f"Effect of the personal weight w (k = {k} known weeks)")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _style_axes(ax: plt.Axes) -> None:
    """Apply a light, recessive grid and remove the top/right spines.

    Args:
        ax: Axes to style.
    """
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Returns:
        Namespace with ``data`` and ``results_dir``.
    """
    parser = argparse.ArgumentParser(description="Evaluate personalized stress models (LOSO).")
    parser.add_argument("--data", type=Path, default=Path("data/weekly.csv"),
                        help="weekly table from load_data.py (default: data/weekly.csv)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="folder for result tables and figures (default: results)")
    return parser.parse_args()


def main() -> None:
    """Run all Step 4 experiments, save tables and figures, print a summary."""
    args = parse_args()
    results_dir = resolve_path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_data(args.data)
    print(f"Data: {df['uid'].nunique()} students, {len(df)} student-weeks\n")

    specs, meta, tuned = build_specs()
    preds = evaluate_specs(df, specs)
    results = summarize(preds, "regression").rename(columns={"model": "spec"})
    results[["model", "w"]] = pd.DataFrame(results["spec"].map(meta).tolist(), index=results.index)

    tests = paired_tests(preds)
    w_summary = chosen_w_summary(tuned)

    columns = ["model", "w", "k", "MAE", "RMSE", "r", "per_student_MAE"]
    results[columns].to_csv(results_dir / "personalized_regression.csv", index=False)
    tests.to_csv(results_dir / "paired_tests_shrinkage.csv", index=False)
    plot_error_vs_k(results, results_dir / "error_vs_k.png")
    plot_error_vs_w(results, W_FIGURE_K, results_dir / "error_vs_w.png")

    pd.set_option("display.width", 140)
    main_rows = results[results["w"].isin(["-", "tuned"])]
    print("\n=== Pooled MAE by k (reference, individual and tuned blends) ===")
    print(main_rows.pivot(index="spec", columns="k", values="MAE")
          .reindex(main_rows["spec"].unique()).round(3).to_string())
    print("\n=== Per-student mean MAE by k ===")
    print(main_rows.pivot(index="spec", columns="k", values="per_student_MAE")
          .reindex(main_rows["spec"].unique()).round(3).to_string())
    print("\n=== Fixed-w blends: pooled MAE by k ===")
    fixed = results[~results["w"].isin(["-", "tuned"])]
    print(fixed.pivot(index="spec", columns="k", values="MAE")
          .reindex(fixed["spec"].unique()).round(3).to_string())
    print("\n=== Chosen w in tuned blends (one choice per held-out student) ===")
    print(w_summary.to_string(index=False))
    n_tests = int(tests["p_value"].notna().sum())
    print(f"\n=== Paired Wilcoxon tests: {MAIN_METHOD} (pre-specified) vs references ===")
    print(tests.round(4).to_string(index=False))
    print(f"Bonferroni threshold: {ALPHA} / {n_tests} tests = {ALPHA / n_tests:.5f}; "
          f"passing: {int(tests['passes_bonferroni'].sum())}")
    print(f"\nSaved results to {results_dir}")


if __name__ == "__main__":
    main()
