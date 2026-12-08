"""Step 5: TD personal offset, first-half -> second-half test, Load-Resilience Index.

Uses the same filtered data, LOSO loop, population k-NN and inner GroupKFold
tuning as Steps 3-4. The TD offset is also evaluated on top of a population
ridge (td_offset_ridge) and of the within-student model (td_offset_within,
models.tuned_population_within). Saves:
    results/td_regression.csv          metrics for k = 0..5 (TD models + Step 4 references)
    results/paired_tests_td.csv        td_offset (tuned) vs population_knn / blend_shrinkage;
                                       td_offset_within (tuned) vs td_offset / population_knn
                                       (separate Bonferroni family)
    results/error_vs_k_td.png          error_vs_k.png with the td_offset line added
    results/half_split.csv             MAE on weeks 6-10 after seeing weeks 1-5
    results/half_split_tests.csv       paired tests for the half split
    results/resilience_index.csv       Load-Resilience Index per student
    results/resilience_stability.png   LRI weeks 1-5 vs weeks 6-10

Usage (from the repo root):
    python src/run_td.py [--data data/weekly.csv] [--results-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

from data_utils import TARGET_REG, prepare_data, resolve_path, split_by_week
from evaluate import paired_comparison, run_loso, summarize
from models import (BLENDS, TD_OFFSET, TD_OFFSET_RIDGE, TD_OFFSET_WITHIN, TD_ONLINE, ModelSpec,
                    TunedBlend, fit_knn_regressor, fit_ridge_regressor, fit_running_mean,
                    fit_within_regressor)
from run_personalized import (STYLE, _style_axes, build_specs, chosen_w_summary,
                              paired_tests, plot_error_vs_k)
from run_population import evaluate_specs

MAIN_METHOD: str = "td_offset_tuned"  # pre-specified main method of this step
TEST_REFERENCES: tuple[str, ...] = ("population_knn", "blend_shrinkage_tuned")
TEST_KS: list[int] = [1, 2, 3, 4, 5]
# Second, separate test family (own Bonferroni correction): the within-student model.
WITHIN_METHOD: str = "td_offset_within_tuned"
WITHIN_REFERENCES: tuple[str, ...] = ("td_offset_tuned", "population_knn")

HALF_LAST_WEEK: int = 5  # half split: weeks 1-5 seen, weeks 6-10 predicted
MIN_WEEKS_PER_HALF: int = 2  # LRI stability: weeks needed in each half

TD_STYLE: dict[str, dict[str, str]] = {
    **STYLE,
    "td_offset": {"color": "#6a4ce2", "marker": "X", "linestyle": "-"},  # next palette slot
}


# --------------------------------------------------------------------------
# Part 1-2: TD offset vs Step 4 models for k = 0..5
# --------------------------------------------------------------------------

def build_td_specs() -> tuple[list[ModelSpec], dict[str, tuple[str, str]], dict[str, TunedBlend]]:
    """Models for the k-sweep: Step 4 references/tuned blends plus the TD offset models.

    Fixed-w Step 4 blends are left out (they are in personalized_regression.csv).

    Returns:
        (specs, meta, tuned): ModelSpecs; map spec name -> (model, parameter
        label); and the TunedBlend objects (which log the chosen parameter).
    """
    step4_specs, step4_meta, tuned = build_specs()
    specs = [s for s in step4_specs if step4_meta[s.name][1] in ("-", "tuned")]
    meta = {s.name: step4_meta[s.name] for s in specs}
    for alpha in TD_OFFSET.w_grid:
        name = f"td_offset_a{alpha:g}"
        specs.append(ModelSpec(name, "regression", TD_OFFSET.fixed(alpha), uses_seen=True))
        meta[name] = (TD_OFFSET.name, f"{alpha:g}")
    for name, fit in (("population_ridge", fit_ridge_regressor),
                      ("population_within", fit_within_regressor)):
        specs.append(ModelSpec(name, "regression", fit))
        meta[name] = (name, "-")
    for blend in (TD_OFFSET, TD_ONLINE, TD_OFFSET_RIDGE, TD_OFFSET_WITHIN):
        tuned[blend.name] = TunedBlend(blend)
        name = f"{blend.name}_tuned"
        specs.append(ModelSpec(name, "regression", tuned[blend.name], uses_seen=True))
        meta[name] = (blend.name, "tuned")
    return specs, meta, tuned


def run_k_sweep(df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Evaluate TD and reference models for k = 0..5, save tables and the figure.

    Args:
        df: Modelling table.
        results_dir: Output folder.

    Returns:
        All predictions (used later for the Load-Resilience Index).
    """
    specs, meta, tuned = build_td_specs()
    preds = evaluate_specs(df, specs)
    results = summarize(preds, "regression").rename(columns={"model": "spec"})
    results[["model", "w"]] = pd.DataFrame(results["spec"].map(meta).tolist(), index=results.index)

    columns = ["model", "w", "k", "MAE", "RMSE", "r", "per_student_MAE"]
    results[columns].rename(columns={"w": "param"}).to_csv(
        results_dir / "td_regression.csv", index=False)
    plot_error_vs_k(results, results_dir / "error_vs_k_td.png", TD_STYLE)

    tests = paired_tests(preds, MAIN_METHOD, TEST_REFERENCES, TEST_KS)
    within_tests = paired_tests(preds, WITHIN_METHOD, WITHIN_REFERENCES, TEST_KS)
    pd.concat([tests, within_tests], ignore_index=True).to_csv(
        results_dir / "paired_tests_td.csv", index=False)

    main_specs = ["baseline_week_mean", "population_knn", "population_ridge", "population_within",
                  "individual_mean", "blend_shrinkage_tuned", "td_offset_tuned",
                  "td_offset_ridge_tuned", "td_offset_within_tuned"]
    print("\n=== Pooled MAE by k: main comparison ===")
    print(results.pivot(index="spec", columns="k", values="MAE")
          .reindex(main_specs).round(3).to_string())
    print("\n=== Per-student mean MAE by k ===")
    print(results.pivot(index="spec", columns="k", values="per_student_MAE")
          .reindex(main_specs).round(3).to_string())
    td_fixed = [s for s in results["spec"].unique() if s.startswith("td_offset_a")]
    print("\n=== Fixed-alpha td_offset: pooled MAE by k ===")
    print(results.pivot(index="spec", columns="k", values="MAE")
          .reindex(td_fixed).round(3).to_string())
    print("\n=== SEPARATE SETTING: td_offset_online (one-step-ahead, keeps learning "
          "during test weeks; not comparable to the frozen models) ===")
    print(results.pivot(index="spec", columns="k", values="MAE")
          .reindex(["td_offset_online_tuned"]).round(3).to_string())
    print("\n=== Chosen alpha (tuned inside each LOSO round) ===")
    alpha_summary = chosen_w_summary({n: tuned[n] for n in ("td_offset", "td_offset_online",
                                                            "td_offset_ridge",
                                                            "td_offset_within")})
    print(alpha_summary.rename(columns=lambda c: c.replace("_w", "_alpha"))
          .to_string(index=False).replace("w=", "a="))
    _print_tests(tests, f"{MAIN_METHOD} (pre-specified) vs references, k = 1..5")
    _print_tests(within_tests, f"{WITHIN_METHOD} vs references, k = 1..5 (separate family)")
    return preds


def _print_tests(tests: pd.DataFrame, title: str) -> None:
    """Print a paired-test table with its Bonferroni threshold.

    Args:
        tests: Output of paired_tests().
        title: Heading.
    """
    n_tests = int(tests["p_value"].notna().sum())
    print(f"\n=== Paired Wilcoxon tests: {title} ===")
    print(tests.round(4).to_string(index=False))
    print(f"Bonferroni threshold: 0.05 / {n_tests} = {0.05 / n_tests:.4f}; "
          f"passing: {int(tests['passes_bonferroni'].sum())}")


# --------------------------------------------------------------------------
# Part 3: "new load" test, weeks 1-5 -> weeks 6-10
# --------------------------------------------------------------------------

def print_half_load(df: pd.DataFrame) -> None:
    """Print mean deadlines and stress in weeks 1-5 vs 6-10 (per-student means, averaged).

    Args:
        df: Modelling table.
    """
    half = df.assign(half=(df["week"] > HALF_LAST_WEEK).map({False: "weeks 1-5", True: "weeks 6-10"}))
    per_student = half.groupby(["uid", "half"])[["deadlines_total", TARGET_REG]].mean().unstack()
    print("\n=== Load and stress by half of term (mean of per-student means) ===")
    print(per_student.mean().unstack().round(2).to_string())
    for col in ("deadlines_total", TARGET_REG):
        higher = int((per_student[(col, "weeks 6-10")] > per_student[(col, "weeks 1-5")]).sum())
        print(f"  students with higher {col} in weeks 6-10: {higher} / {len(per_student)}")


def run_half_split(df: pd.DataFrame, results_dir: Path) -> None:
    """Train on each student's weeks 1-5 (+ other students), predict their weeks 6-10.

    The tuned models simulate the same calendar split in their inner folds.

    Args:
        df: Modelling table.
        results_dir: Output folder.
    """
    print_half_load(df)
    shrinkage = next(b for b in BLENDS if b.name == "blend_shrinkage")
    tuned = {
        "blend_shrinkage": TunedBlend(shrinkage, split=split_by_week, split_arg=HALF_LAST_WEEK),
        "td_offset": TunedBlend(TD_OFFSET, split=split_by_week, split_arg=HALF_LAST_WEEK),
        "td_offset_ridge": TunedBlend(TD_OFFSET_RIDGE, split=split_by_week,
                                      split_arg=HALF_LAST_WEEK),
        "td_offset_within": TunedBlend(TD_OFFSET_WITHIN, split=split_by_week,
                                       split_arg=HALF_LAST_WEEK),
    }
    specs = [
        ModelSpec("population_knn", "regression", fit_knn_regressor),
        ModelSpec("individual_mean", "regression", fit_running_mean, uses_seen=True),
        ModelSpec("blend_shrinkage_tuned", "regression", tuned["blend_shrinkage"], uses_seen=True),
        ModelSpec("td_offset_tuned", "regression", tuned["td_offset"], uses_seen=True),
        ModelSpec("population_ridge", "regression", fit_ridge_regressor),
        ModelSpec("td_offset_ridge_tuned", "regression", tuned["td_offset_ridge"],
                  uses_seen=True),
        ModelSpec("population_within", "regression", fit_within_regressor),
        ModelSpec("td_offset_within_tuned", "regression", tuned["td_offset_within"],
                  uses_seen=True),
    ]
    preds = pd.concat([run_loso(df, s, [HALF_LAST_WEEK], split=split_by_week) for s in specs],
                      ignore_index=True)
    metrics = summarize(preds, "regression").drop(columns="k")
    metrics.insert(1, "seen_weeks", f"1-{HALF_LAST_WEEK}")
    metrics.to_csv(results_dir / "half_split.csv", index=False)

    rows = []
    td = preds[preds["model"] == "td_offset_tuned"]
    for ref in ("blend_shrinkage_tuned", "population_knn"):
        rows.append({"comparison": f"td_offset_tuned vs {ref}",
                     **paired_comparison(td, preds[preds["model"] == ref])})
    tests = pd.DataFrame(rows)
    tests["bonferroni_alpha"] = 0.05 / len(tests)
    tests["passes_bonferroni"] = tests["p_value"] < tests["bonferroni_alpha"]

    within = preds[preds["model"] == WITHIN_METHOD]  # separate family, own correction
    within_tests = pd.DataFrame([
        {"comparison": f"{WITHIN_METHOD} vs {ref}",
         **paired_comparison(within, preds[preds["model"] == ref])}
        for ref in WITHIN_REFERENCES])
    within_tests["bonferroni_alpha"] = 0.05 / len(within_tests)
    within_tests["passes_bonferroni"] = within_tests["p_value"] < within_tests["bonferroni_alpha"]
    pd.concat([tests, within_tests], ignore_index=True).to_csv(
        results_dir / "half_split_tests.csv", index=False)

    print(f"\n=== Half split: predict weeks {HALF_LAST_WEEK + 1}-10 after seeing weeks "
          f"1-{HALF_LAST_WEEK} ({preds['uid'].nunique()} students, "
          f"{len(td)} test weeks) ===")
    print(metrics.round(3).to_string(index=False))
    for name, tb in tuned.items():
        counts = pd.Series([w for _, w in tb.choices]).value_counts().sort_index()
        print(f"  chosen parameter, {name}: " + ", ".join(f"{w:g}:{n}" for w, n in counts.items()))
    _print_tests(tests, "half split")
    _print_tests(within_tests, "half split, within-student model (separate family)")


# --------------------------------------------------------------------------
# Part 4: Load-Resilience Index
# --------------------------------------------------------------------------

def resilience_index(df: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Compute the Load-Resilience Index (LRI) of every student.

    Sign convention: residual = actual stress - population k-NN prediction (from
    the LOSO round in which the student was held out), and
        LRI = -(mean residual)
    so a POSITIVE LRI means the student reports LESS stress than students with the
    same load and sleep (more resilient); negative means more stressed than predicted.
    Half-term LRIs use weeks 1-5 and 6-10 and are NaN with fewer than
    MIN_WEEKS_PER_HALF weeks in that half.

    Args:
        df: Modelling table.
        preds: LOSO predictions containing population_knn at k = 0 (all weeks).

    Returns:
        One row per student with uid, lri, lri_first_half, lri_second_half,
        mean_deadlines, mean_sleep, mean_stress, n_weeks.
    """
    pop = preds[(preds["model"] == "population_knn") & (preds["k"] == 0)].copy()
    pop["neg_residual"] = pop["y_pred"] - pop["y_true"]

    def half_lri(neg_residuals: pd.Series) -> float:
        """Mean negative residual, or NaN if the half has too few weeks."""
        enough = len(neg_residuals) >= MIN_WEEKS_PER_HALF
        return float(neg_residuals.mean()) if enough else float("nan")

    first = pop["week"] <= HALF_LAST_WEEK
    lri = pd.DataFrame({
        "lri": pop.groupby("uid")["neg_residual"].mean(),
        "lri_first_half": pop[first].groupby("uid")["neg_residual"].agg(half_lri),
        "lri_second_half": pop[~first].groupby("uid")["neg_residual"].agg(half_lri),
    })
    student = df.groupby("uid").agg(
        mean_deadlines=("deadlines_total", "mean"),
        mean_sleep=("sleep_hours_mean", "mean"),
        mean_stress=(TARGET_REG, "mean"),
        n_weeks=(TARGET_REG, "count"),
    )
    return lri.join(student).reset_index()


def plot_stability(lri: pd.DataFrame, rho: float, p_value: float, out: Path) -> None:
    """Scatter of LRI in weeks 1-5 vs weeks 6-10 with a y = x reference line.

    Args:
        lri: Output of resilience_index() restricted to students with both halves.
        rho: Spearman correlation to show in the title.
        p_value: Its p-value.
        out: Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    lo = min(lri["lri_first_half"].min(), lri["lri_second_half"].min()) - 0.15
    hi = max(lri["lri_first_half"].max(), lri["lri_second_half"].max()) + 0.15
    ax.plot([lo, hi], [lo, hi], color="#8a8a8a", linestyle="--", linewidth=1.5, label="y = x")
    ax.axhline(0, color="#d0d0d0", linewidth=0.8)
    ax.axvline(0, color="#d0d0d0", linewidth=0.8)
    ax.scatter(lri["lri_first_half"], lri["lri_second_half"], s=40, color="#257de0",
               edgecolor="white", linewidth=1, zorder=3, label="student")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"LRI from weeks 1-{HALF_LAST_WEEK}  (+ = less stressed than predicted)")
    ax.set_ylabel(f"LRI from weeks {HALF_LAST_WEEK + 1}-10")
    ax.set_title(f"Load-Resilience Index stability (n = {len(lri)})\n"
                 f"Spearman rho = {rho:.2f}, p = {p_value:.3g}")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_resilience(df: pd.DataFrame, preds: pd.DataFrame, results_dir: Path) -> None:
    """Compute the LRI, check its stability and whether it is a load proxy; save outputs.

    Args:
        df: Modelling table.
        preds: LOSO predictions containing population_knn at k = 0.
        results_dir: Output folder.
    """
    lri = resilience_index(df, preds)
    lri.to_csv(results_dir / "resilience_index.csv", index=False)

    both = lri.dropna(subset=["lri_first_half", "lri_second_half"])
    rho, p = spearmanr(both["lri_first_half"], both["lri_second_half"])
    plot_stability(both, float(rho), float(p), results_dir / "resilience_stability.png")

    print("\n=== Load-Resilience Index (LRI = -mean residual; + = more resilient) ===")
    print(f"  {len(lri)} students; LRI mean {lri['lri'].mean():.3f}, sd {lri['lri'].std():.3f}, "
          f"range {lri['lri'].min():.2f} to {lri['lri'].max():.2f}")
    print(f"  Stability, weeks 1-5 vs 6-10 (n = {len(both)} with >= {MIN_WEEKS_PER_HALF} "
          f"weeks per half): Spearman rho = {rho:.3f}, p = {p:.4f}")
    for col in ("mean_deadlines", "mean_sleep", "mean_stress"):
        r, p_col = spearmanr(lri["lri"], lri[col], nan_policy="omit")
        print(f"  Spearman(LRI, {col}) = {r:.3f}, p = {p_col:.4f}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Returns:
        Namespace with ``data`` and ``results_dir``.
    """
    parser = argparse.ArgumentParser(description="TD offset, half split and Load-Resilience Index.")
    parser.add_argument("--data", type=Path, default=Path("data/weekly.csv"),
                        help="weekly table from load_data.py (default: data/weekly.csv)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="folder for result tables and figures (default: results)")
    return parser.parse_args()


def main() -> None:
    """Run all Step 5 analyses and print their summaries."""
    args = parse_args()
    results_dir = resolve_path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_data(args.data)
    print(f"Data: {df['uid'].nunique()} students, {len(df)} student-weeks")

    preds = run_k_sweep(df, results_dir)
    run_half_split(df, results_dir)
    run_resilience(df, preds, results_dir)
    print(f"\nSaved results to {results_dir}")


if __name__ == "__main__":
    main()
