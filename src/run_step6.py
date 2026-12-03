"""Step 6: fuzzy stress levels and the Deadlines -> Stress -> Sleep Bayesian network.

Part A (fuzzy logic lecture): evaluates Step 3-5 stress predictions with fuzzy
levels and draws the membership functions and the fuzzy pressure surface.
Part B (Bayesian networks lecture): learns the network, prints and saves its CPTs
and query tables (computed by variable elimination), and evaluates it with LOSO.

Saves to results/: fuzzy_eval.csv, fuzzy_memberships.png, pressure_surface.png,
bn_tables.txt, bn_eval.csv, bn_calibration.png.

Usage (from the repo root):
    python src/run_step6.py [--data data/weekly.csv] [--results-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Iterable

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, recall_score

from bayes_net import (CHAIN, CHAIN_PLUS_DL, COLUMNS, DOMAINS, Structure, add_bn_columns,
                       check_ve_against_enumeration, cpt_frame, fit_cpts, log_likelihood,
                       posterior)
from data_utils import STRESS_LEVELS, TARGET_REG, prepare_data, resolve_path
from evaluate import run_loso
from fuzzy import (PRESSURE_GRID, PRESSURE_SETS, SLEEP_SETS, STRESS_SETS, defuzzify_level,
                   fuzzy_agreement, membership, membership_matrix, pressure)
from models import TD_OFFSET, FitFn, ModelSpec, TunedBlend, fit_knn_classifier, fit_knn_regressor
from run_personalized import _style_axes

FUZZY_KS: list[int] = [0, 3]
LEVEL_COLORS: list[str] = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
N_CALIBRATION_BINS: int = 5


# --------------------------------------------------------------------------
# Part A: fuzzy stress levels
# --------------------------------------------------------------------------

def fuzzy_scores(preds: pd.DataFrame, stress: pd.Series, regression: bool) -> dict[str, float]:
    """Hard-class and fuzzy metrics for one model at one k.

    Args:
        preds: run_loso() predictions (uid, week, y_pred) for one model and k.
        stress: Actual stress_mean aligned with ``preds`` rows.
        regression: True if y_pred is a stress score, False if it is a class label.

    Returns:
        Dict with accuracy, macro_F1, fuzzy_agreement and recall per level.
    """
    true_level = defuzzify_level(stress.to_numpy())
    if regression:
        pred_level = defuzzify_level(preds["y_pred"].to_numpy(dtype=float))
        agreement = fuzzy_agreement(preds["y_pred"].to_numpy(dtype=float), stress.to_numpy())
    else:  # a hard class is a crisp set: agreement = membership of the truth in that class
        pred_level = preds["y_pred"].astype(str).to_numpy()
        mu_true = membership_matrix(stress.to_numpy())
        agreement = mu_true[np.arange(len(pred_level)),
                            [STRESS_LEVELS.index(p) for p in pred_level]]
    recalls = recall_score(true_level, pred_level, labels=STRESS_LEVELS, average=None,
                           zero_division=0)
    return {
        "accuracy": float(accuracy_score(true_level, pred_level)),
        "macro_F1": float(f1_score(true_level, pred_level, labels=STRESS_LEVELS,
                                   average="macro", zero_division=0)),
        "fuzzy_agreement": float(np.mean(agreement)),
        **{f"recall_{lvl}": float(r) for lvl, r in zip(STRESS_LEVELS, recalls)},
        "n_predicted_low": int(np.sum(pred_level == "low")),
    }


def run_fuzzy_evaluation(df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Score population_knn, td_offset (tuned) and the Step 3 k-NN classifier with fuzzy levels.

    Args:
        df: Modelling table.
        results_dir: Output folder.

    Returns:
        Metrics table (also saved as fuzzy_eval.csv).
    """
    specs = [
        (ModelSpec("population_knn", "regression", fit_knn_regressor), True),
        (ModelSpec("td_offset_tuned", "regression", TunedBlend(TD_OFFSET), uses_seen=True), True),
        (ModelSpec("population_knn_clf", "classification", fit_knn_classifier), False),
    ]
    stress = df.set_index(["uid", "week"])[TARGET_REG]
    rows = []
    for spec, regression in specs:
        print(f"  running {spec.name} ...", flush=True)
        preds = run_loso(df, spec, FUZZY_KS)
        for k, group in preds.groupby("k"):
            actual = stress.loc[list(zip(group["uid"], group["week"]))]
            rows.append({"model": spec.name, "k": k, "n": len(group),
                         **fuzzy_scores(group, actual.reset_index(drop=True), regression)})
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "fuzzy_eval.csv", index=False)
    return table


def plot_memberships(out: Path) -> None:
    """Three panels: stress sets, sleep sets and pressure output sets.

    Args:
        out: Output PNG path.
    """
    panels = [
        ("Stress level (1-5)", STRESS_SETS, np.linspace(1, 5, 401), [2.5, 3.5]),
        ("Sleep (hours)", SLEEP_SETS, np.linspace(3, 11, 401), []),
        ("Pressure (output, 0-10)", PRESSURE_SETS, PRESSURE_GRID, []),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (xlabel, sets, x, cutoffs) in zip(axes, panels):
        for color, (name, fuzzy_set) in zip(LEVEL_COLORS, sets.items()):
            ax.plot(x, membership(x, fuzzy_set), color=color, linewidth=2, label=name)
        for c in cutoffs:
            ax.axvline(c, color="#8a8a8a", linestyle=":", linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.03, 1.05)
        _style_axes(ax)
        ax.legend(frameon=False, fontsize=8, loc="center right")
    axes[0].set_ylabel("Membership degree")
    axes[0].set_title("Stress sets (dotted: Step 3 cut-offs)", fontsize=10)
    axes[1].set_title("Sleep sets", fontsize=10)
    axes[2].set_title("Pressure output sets", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_pressure_surface(out: Path) -> float:
    """Heatmap of fuzzy pressure over stress 1-5 x sleep 4-10 hours.

    Args:
        out: Output PNG path.

    Returns:
        Fraction of grid cells where no rule fires (NaN pressure).
    """
    stress = np.linspace(1, 5, 161)
    sleep = np.linspace(4, 10, 121)
    grid = np.array([[pressure(s, h) for s in stress] for h in sleep])
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#d9d9d9")
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    image = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto", cmap=cmap,
                      extent=[stress[0], stress[-1], sleep[0], sleep[-1]], vmin=0, vmax=10)
    fig.colorbar(image, ax=ax, label="Pressure (0-10)")
    ax.set_xlabel("Stress (1 = feeling great ... 5 = stressed out)")
    ax.set_ylabel("Sleep (hours)")
    ax.set_title("Fuzzy overall pressure (centroid defuzzification)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return float(np.isnan(grid).mean())


# --------------------------------------------------------------------------
# Part B: Bayesian network
# --------------------------------------------------------------------------

def query_table(cpts: dict, query: str, evidence_vars: list[str]) -> pd.DataFrame:
    """P(query | evidence) for every combination of evidence values, via VE.

    Args:
        cpts: The network.
        query: Query variable.
        evidence_vars: Evidence variables.

    Returns:
        One row per evidence combination, one column per query value.
    """
    index = pd.MultiIndex.from_product([DOMAINS[v] for v in evidence_vars],
                                       names=[f"{v}=" for v in evidence_vars])
    rows = [posterior(cpts, query, dict(zip(evidence_vars, combo))) for combo in index]
    return pd.DataFrame(rows, index=index, columns=[f"P({query}={x})" for x in DOMAINS[query]])


def write_bn_tables(dfb: pd.DataFrame, cpts: dict, out: Path) -> str:
    """Format the data distribution, CPTs and query tables; save them as text.

    Args:
        dfb: Table with BN columns.
        cpts: Network fit on all students.
        out: Output text path.

    Returns:
        The formatted text.
    """
    parts = ["Bayesian network D -> S -> L, fit on all students "
             f"({dfb['uid'].nunique()} students, {len(dfb)} student-weeks).",
             "Stress counted with fuzzy memberships; Laplace (add-1) smoothing.\n",
             "Observed level counts (hard):"]
    for var in ("D", "S", "L"):
        counts = dfb[COLUMNS[var]].value_counts().reindex(DOMAINS[var], fill_value=0)
        parts.append(f"  {var}: " + ", ".join(f"{k}={v}" for k, v in counts.items())
                     + (f", missing={dfb[COLUMNS[var]].isna().sum()}" if var == "L" else ""))
    sections = [
        ("CPT P(D)", cpt_frame(cpts["D"])),
        ("CPT P(S | D)", cpt_frame(cpts["S"])),
        ("CPT P(L | S)", cpt_frame(cpts["L"])),
        ("Query P(S | D)  [VE]", query_table(cpts, "S", ["D"])),
        ("Query P(L | D), S hidden and summed out  [VE]", query_table(cpts, "L", ["D"])),
        ("Query P(S | D, L)  (diagnostic)  [VE]", query_table(cpts, "S", ["D", "L"])),
    ]
    for title, frame in sections:
        parts.append(f"\n{title}\n{frame.round(3).to_string()}")
    text = "\n".join(parts) + "\n"
    out.write_text(text)
    return text


def bn_predictor(query: str, evidence_vars: Iterable[str], structure: Structure = CHAIN,
                 fuzzy_stress: bool = True) -> FitFn:
    """ModelSpec fit function: learn CPTs on the training students, predict P(query | evidence).

    Args:
        query: Query variable.
        evidence_vars: Evidence variables read from each test row (missing ones ignored).
        structure: Network structure.
        fuzzy_stress: Count stress with fuzzy memberships.

    Returns:
        Fit function whose predict returns one probability vector per row (object array).
    """
    evidence_vars = list(evidence_vars)

    def fit(train: pd.DataFrame, seen: pd.DataFrame) -> Callable[[pd.DataFrame], np.ndarray]:
        cpts = fit_cpts(train, structure, fuzzy_stress)

        def predict(rows: pd.DataFrame) -> np.ndarray:
            out = np.empty(len(rows), dtype=object)
            for i, (_, row) in enumerate(rows.iterrows()):
                out[i] = posterior(cpts, query, {v: row[COLUMNS[v]] for v in evidence_vars})
            return out
        return predict
    return fit


def majority_predictor(query: str) -> FitFn:
    """ModelSpec fit function: always predict the most common hard training level (one-hot).

    Args:
        query: Variable to predict.

    Returns:
        Fit function.
    """
    def fit(train: pd.DataFrame, seen: pd.DataFrame) -> Callable[[pd.DataFrame], np.ndarray]:
        majority = train[COLUMNS[query]].dropna().mode().iloc[0]
        one_hot = np.array([float(x == majority) for x in DOMAINS[query]])
        return lambda rows: np.array([one_hot] * len(rows) + [None], dtype=object)[:-1]
    return fit


def loglik_predictor(structure: Structure) -> FitFn:
    """ModelSpec fit function: held-out log P(D, S, L) per row under a structure.

    Args:
        structure: Network structure.

    Returns:
        Fit function whose predict returns log-likelihoods (NaN where sleep is missing).
    """
    def fit(train: pd.DataFrame, seen: pd.DataFrame) -> Callable[[pd.DataFrame], np.ndarray]:
        cpts = fit_cpts(train, structure)
        return lambda rows: log_likelihood(cpts, rows)
    return fit


def distribution_metrics(preds: pd.DataFrame, query: str, with_log_loss: bool = True
                         ) -> dict[str, float]:
    """Accuracy, macro-F1, log-loss and recall of 'low' for probabilistic predictions.

    Args:
        preds: run_loso() predictions with probability vectors in y_pred.
        query: Predicted variable.
        with_log_loss: False for one-hot baselines (log-loss would be infinite).

    Returns:
        Metrics dict (hard true classes; prediction = most probable class).
    """
    known = preds[preds["y_true"].notna()]
    probs = np.vstack(known["y_pred"].to_list())
    levels = DOMAINS[query]
    y_true = known["y_true"].astype(str).to_numpy()
    y_pred = np.array(levels)[probs.argmax(axis=1)]
    # Log-loss computed directly: column j of probs is levels[j] (domain order, not
    # alphabetical, so sklearn's log_loss would misalign the columns).
    p_true = probs[np.arange(len(y_true)), [levels.index(y) for y in y_true]]
    recalls = recall_score(y_true, y_pred, labels=levels, average=None, zero_division=0)
    return {
        "n": len(known),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_F1": float(f1_score(y_true, y_pred, labels=levels, average="macro", zero_division=0)),
        "log_loss": float(-np.mean(np.log(p_true))) if with_log_loss else np.nan,
        f"recall_{levels[0]}": float(recalls[0]),
    }


def calibration_table(preds: pd.DataFrame, n_bins: int = N_CALIBRATION_BINS) -> pd.DataFrame:
    """Bin P(S = high) into n_bins equal-width bins on [0, 1]; mean predicted vs observed.

    Empty bins are dropped. Equal-width bins mostly group weeks by deadline level.
    (Quantile bins would split weeks *within* a deadline level, where the only
    variation in P(high) comes from which student was left out; that variation is
    anti-correlated with the truth, a leave-one-out artefact, not miscalibration.)

    Args:
        preds: S predictions (probability vectors) with hard true levels.
        n_bins: Maximum number of bins.

    Returns:
        One row per bin: mean_predicted, observed, n.
    """
    p_high = np.vstack(preds["y_pred"].to_list())[:, STRESS_LEVELS.index("high")]
    frame = pd.DataFrame({"p": p_high, "obs": (preds["y_true"] == "high").astype(float).to_numpy()})
    frame["bin"] = pd.cut(frame["p"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return frame.groupby("bin", observed=True).agg(
        mean_predicted=("p", "mean"), observed=("obs", "mean"), n=("p", "size")).reset_index(drop=True)


def calibration_by_level(preds: pd.DataFrame, dfb: pd.DataFrame) -> pd.DataFrame:
    """Mean predicted P(S = high) vs observed frequency for each deadline level.

    Args:
        preds: S predictions given D (probability vectors) with hard true levels.
        dfb: Table with BN columns (for each row's deadline level).

    Returns:
        One row per deadline level: mean_predicted, observed, n.
    """
    level = dfb.set_index(["uid", "week"])[COLUMNS["D"]]
    frame = pd.DataFrame({
        "D": level.loc[list(zip(preds["uid"], preds["week"]))].to_numpy(),
        "p": np.vstack(preds["y_pred"].to_list())[:, STRESS_LEVELS.index("high")],
        "obs": (preds["y_true"] == "high").astype(float).to_numpy(),
    })
    return (frame.groupby("D").agg(mean_predicted=("p", "mean"), observed=("obs", "mean"),
                                   n=("p", "size")).reindex(DOMAINS["D"]))


def plot_calibration(tables: dict[str, pd.DataFrame], out: Path) -> None:
    """Reliability diagram for P(S = high | evidence).

    Args:
        tables: Label -> calibration_table() output.
        out: Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], color="#8a8a8a", linestyle="--", linewidth=1.5,
            label="perfect calibration")
    offsets = [(8, -12), (-10, 8)]  # different label offsets per series to avoid overlap
    for (label, table), color, marker, offset in zip(tables.items(), LEVEL_COLORS, ["o", "s"],
                                                     offsets):
        ax.plot(table["mean_predicted"], table["observed"], color=color, marker=marker,
                linewidth=2, markersize=7, label=label)
        for _, row in table.iterrows():
            ax.annotate(f"n={int(row['n'])}", (row["mean_predicted"], row["observed"]),
                        textcoords="offset points", xytext=offset, fontsize=7, color=color,
                        ha="left" if offset[0] > 0 else "right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted P(stress = high)")
    ax.set_ylabel("Observed frequency of high stress")
    ax.set_title(f"Bayesian network calibration (LOSO, {N_CALIBRATION_BINS} equal-width bins)")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_bn_evaluation(dfb: pd.DataFrame, results_dir: Path) -> tuple[pd.DataFrame, dict]:
    """LOSO evaluation of the network (CPTs learned from training students only).

    Args:
        dfb: Table with BN columns.
        results_dir: Output folder.

    Returns:
        (metrics table saved as bn_eval.csv, dict with conditional-independence test results).
    """
    def spec(name: str, fit: FitFn, target: str) -> ModelSpec:
        return ModelSpec(name, "classification", fit, target_col=COLUMNS[target])

    rows = []
    preds_by_name: dict[str, pd.DataFrame] = {}
    s_specs = [
        ("majority", majority_predictor("S"), False),
        ("prior P(S)", bn_predictor("S", []), True),
        ("BN P(S | D)", bn_predictor("S", ["D"]), True),
        ("BN P(S | D, L)", bn_predictor("S", ["D", "L"]), True),
        ("BN P(S | D), hard counts", bn_predictor("S", ["D"], fuzzy_stress=False), True),
    ]
    l_specs = [
        ("majority", majority_predictor("L"), False),
        ("prior P(L)", bn_predictor("L", []), True),
        ("BN P(L | D), S hidden", bn_predictor("L", ["D"]), True),
    ]
    for target, specs in (("S", s_specs), ("L", l_specs)):
        for name, fit, with_ll in specs:
            preds = run_loso(dfb, spec(name, fit, target), [0])
            preds_by_name[f"{target}:{name}"] = preds
            rows.append({"target": target, "model": name,
                         **distribution_metrics(preds, target, with_ll)})

    # Conditional independence L _||_ D | S: held-out log-likelihood, chain vs chain + D -> L.
    ll = {}
    for name, structure in (("chain D->S->L", CHAIN), ("chain + D->L", CHAIN_PLUS_DL)):
        preds = run_loso(dfb, spec(name, loglik_predictor(structure), "L"), [0])
        ll[name] = preds.dropna(subset=["y_pred"]).assign(ll=lambda p: p["y_pred"].astype(float))
        rows.append({"target": "joint (D,S,L)", "model": name, "n": len(ll[name]),
                     "mean_heldout_loglik": float(ll[name]["ll"].mean())})
    per_student = pd.DataFrame({n: t.groupby("uid")["ll"].sum() for n, t in ll.items()})
    diff = per_student["chain + D->L"] - per_student["chain D->S->L"]
    ci = {"total_chain": float(per_student["chain D->S->L"].sum()),
          "total_plus_dl": float(per_student["chain + D->L"].sum()),
          "students_better_with_edge": int((diff > 0).sum()), "n_students": len(diff),
          "p_value": float(wilcoxon(diff).pvalue)}

    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "bn_eval.csv", index=False)

    calib = {"P(high | D)": calibration_table(preds_by_name["S:BN P(S | D)"]),
             "P(high | D, L)": calibration_table(preds_by_name["S:BN P(S | D, L)"])}
    plot_calibration(calib, results_dir / "bn_calibration.png")
    ci["calibration"] = calib
    ci["calibration_by_D"] = calibration_by_level(preds_by_name["S:BN P(S | D)"], dfb)
    return table, ci


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Returns:
        Namespace with ``data`` and ``results_dir``.
    """
    parser = argparse.ArgumentParser(description="Fuzzy stress levels and Bayesian network.")
    parser.add_argument("--data", type=Path, default=Path("data/weekly.csv"),
                        help="weekly table from load_data.py (default: data/weekly.csv)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="folder for result tables and figures (default: results)")
    return parser.parse_args()


def main() -> None:
    """Run Part A (fuzzy) and Part B (Bayesian network) and print summaries."""
    args = parse_args()
    results_dir = resolve_path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df = prepare_data(args.data)
    pd.set_option("display.width", 140)
    print(f"Data: {df['uid'].nunique()} students, {len(df)} student-weeks")

    print("\n##### PART A: fuzzy stress levels #####")
    plot_memberships(results_dir / "fuzzy_memberships.png")
    gap = plot_pressure_surface(results_dir / "pressure_surface.png")
    print(f"Pressure examples: (stress 1, 7h) = {pressure(1, 7):.2f}, (3, 7h) = {pressure(3, 7):.2f}, "
          f"(5, 7h) = {pressure(5, 7):.2f}, (3, 5h) = {pressure(3, 5):.2f}, "
          f"(2.9, 9.5h) = {pressure(2.9, 9.5):.2f}, (3.1, 9.5h) = {pressure(3.1, 9.5):.2f}")
    print(f"Pressure grid cells where no rule fires: {gap:.2%}")
    fuzzy_table = run_fuzzy_evaluation(df, results_dir)
    print("\n=== Hard vs fuzzy scoring of stress predictions (LOSO) ===")
    print(fuzzy_table.round(3).to_string(index=False))

    print("\n##### PART B: Bayesian network D -> S -> L #####")
    dfb = add_bn_columns(df)
    cpts = fit_cpts(dfb, CHAIN)
    print(write_bn_tables(dfb, cpts, results_dir / "bn_tables.txt"))
    for name, structure in (("chain", CHAIN), ("chain + D->L", CHAIN_PLUS_DL)):
        n, diff = check_ve_against_enumeration(fit_cpts(dfb, structure))
        print(f"VE vs enumeration ({name}): {n} query/order combinations, max |diff| = {diff:.1e}")

    table, ci = run_bn_evaluation(dfb, results_dir)
    print("\n=== Bayesian network, LOSO evaluation ===")
    print(table.round(3).to_string(index=False))
    for label, calib in ci["calibration"].items():
        print(f"\nCalibration {label}:\n{calib.round(3).to_string(index=False)}")
    print(f"\nCalibration P(high | D) by deadline level:\n{ci['calibration_by_D'].round(3).to_string()}")
    print(f"\nConditional independence L _||_ D | S (held-out log-likelihood):\n"
          f"  total chain = {ci['total_chain']:.1f}, chain + D->L = {ci['total_plus_dl']:.1f}; "
          f"edge helps for {ci['students_better_with_edge']}/{ci['n_students']} students, "
          f"Wilcoxon p = {ci['p_value']:.3f}")
    print(f"\nSaved results to {results_dir}")


if __name__ == "__main__":
    main()
