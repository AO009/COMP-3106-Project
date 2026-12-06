"""Exploration: is perceived stress (PSS-10) linked to substance use?

Exploratory check on the Ethiopian university-student survey (BMC Public Health
2018, supplementary file 12889_2018_6310_MOESM5_ESM.dat) before any coping
extension is built. Nothing here feeds the Bayesian network or the other steps.

For each substance (alcohol, smoking, khat, and "any substance"), treated as
yes/no, it reports:
    - prevalence overall;
    - PSS in users vs non-users (mean, median, Mann-Whitney U);
    - prevalence by PSS band (low 0-13, moderate 14-26, high 27-40) with a
      chi-square test; when an expected count is < 5 a Monte Carlo permutation
      p-value is added (Fisher's exact test only covers 2x2 tables);
    - logistic regression of use on PSS: odds ratio per 5 PSS points, 95% CI, p.

PSS scoring: the file stores the ten PSS-10 items as raw 0-4 answers. Its own
total ``pss_t`` is a plain sum of the items, i.e. the four positively worded
items (4, 5, 7, 8) are NOT reverse-scored, although they correlate negatively
with the other six. The main analysis therefore uses the standard total
(items 4, 5, 7, 8 reversed as 4 - x; range 0-40). The file's ``pss_t`` is run
as a sensitivity check.

Saves:
    results/coping_link_check.csv              one row per scoring x substance
    results/coping_prevalence_by_stress.png    prevalence by PSS band (standard score)

Usage (from the repo root):
    python src/explore_coping.py [--data data/coping/12889_2018_6310_MOESM5_ESM.dat]
                                 [--results-dir results]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency, mannwhitneyu

from data_utils import resolve_path

PSS_ITEMS: list[str] = [f"pss_{i}" for i in range(1, 11)]
PSS_POSITIVE_ITEMS: list[str] = ["pss_4", "pss_5", "pss_7", "pss_8"]  # reverse-scored in PSS-10
PSS_ITEM_MAX: int = 4

# Substance columns in the file (0 = no, 1 = yes); "chat" is khat.
SUBSTANCES: dict[str, str] = {"alcohol": "alcohol", "smoking": "smoke", "khat": "chat"}
ANY_SUBSTANCE: str = "any_substance"

# PSS-10 bands (inclusive upper edges) on the 0-40 scale.
BANDS: list[tuple[str, int, int]] = [("low", 0, 13), ("moderate", 14, 26), ("high", 27, 40)]
BAND_NAMES: list[str] = [name for name, _, _ in BANDS]

ODDS_RATIO_STEP: float = 5.0  # report odds ratios per 5 PSS points
MIN_EXPECTED: float = 5.0  # chi-square rule of thumb
N_PERMUTATIONS: int = 20_000
SEED: int = 3106

# Sequential single-hue ramp (light -> dark = low -> high stress), reference palette blue.
BAND_COLORS: list[str] = ["#9dc8f7", "#519ced", "#1b64be"]
TEXT_SECONDARY: str = "#5c5c5c"


def load_coping(path: Path) -> pd.DataFrame:
    """Load the tab-separated survey file.

    Args:
        path: Path to the .dat file (UTF-8 with BOM, tab-separated).

    Returns:
        One row per student, all original columns.
    """
    return pd.read_csv(path, sep="\t", encoding="utf-8-sig")


def describe_file(df: pd.DataFrame) -> None:
    """Print a data-quality report: shape, columns, coding, missing values, PSS scoring.

    Args:
        df: Raw survey table.
    """
    print(f"Rows: {len(df)}   Columns: {df.shape[1]}")
    print("Columns:", ", ".join(df.columns))

    blanks = {c: int(df[c].astype(str).str.strip().eq("").sum()) for c in df.columns}
    missing = {c: int(df[c].isna().sum()) + blanks[c] for c in df.columns}
    missing = {c: n for c, n in missing.items() if n}
    print("Missing values (NaN or blank):", missing if missing else "none")
    print(f"Exact duplicate rows: {int(df.duplicated().sum())}")

    for label, col in SUBSTANCES.items():
        counts = df[col].value_counts().sort_index().to_dict()
        print(f"{label:8s} (column '{col}'): {counts}")

    item_sum = df[PSS_ITEMS].sum(axis=1)
    print(f"PSS: 10 items scored 0-{PSS_ITEM_MAX} (PSS-10). "
          f"File total pss_t equals the raw item sum in {np.mean(item_sum == df['pss_t']):.0%} "
          f"of rows (range {df['pss_t'].min()}-{df['pss_t'].max()}).")
    corr = df[PSS_ITEMS].corr()
    neg = [c for c in PSS_ITEMS if c not in PSS_POSITIVE_ITEMS]
    cross = corr.loc[PSS_POSITIVE_ITEMS, neg].to_numpy().mean()
    print(f"Mean correlation between positive items (4,5,7,8) and the other six: {cross:+.2f} "
          "-> positive items are stored unreversed.")


def pss_standard(df: pd.DataFrame) -> pd.Series:
    """Standard PSS-10 total: reverse-score items 4, 5, 7, 8, then sum (range 0-40).

    Args:
        df: Survey table with columns pss_1..pss_10 coded 0-4.

    Returns:
        PSS-10 total per student.
    """
    items = df[PSS_ITEMS].copy()
    items[PSS_POSITIVE_ITEMS] = PSS_ITEM_MAX - items[PSS_POSITIVE_ITEMS]
    return items.sum(axis=1)


def substance_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Build 0/1 use indicators for each substance and for any substance.

    Args:
        df: Survey table with the substance columns.

    Returns:
        DataFrame with one 0/1 column per substance plus ``any_substance``.
    """
    flags = pd.DataFrame({label: (df[col] == 1).astype(int) for label, col in SUBSTANCES.items()})
    flags[ANY_SUBSTANCE] = flags.max(axis=1)
    return flags


def pss_band(pss: pd.Series) -> pd.Series:
    """Assign each PSS total (0-40 scale) to the low / moderate / high band.

    Args:
        pss: PSS totals on the 0-40 scale.

    Returns:
        Ordered categorical band labels.
    """
    edges = [BANDS[0][1] - 0.5] + [hi + 0.5 for _, _, hi in BANDS]
    return pd.cut(pss, bins=edges, labels=BAND_NAMES, ordered=True)


def permutation_chi2_p(use: np.ndarray, band: np.ndarray, observed: float,
                       rng: np.random.Generator) -> float:
    """Monte Carlo p-value for the chi-square statistic by permuting use labels.

    Args:
        use: 0/1 use indicator per student.
        band: Band code per student.
        observed: Observed chi-square statistic.
        rng: Random generator.

    Returns:
        Proportion of permutations with a statistic >= the observed one (add-one corrected).
    """
    n_bands = int(band.max()) + 1
    band_n = np.bincount(band, minlength=n_bands).astype(float)
    keep = band_n > 0
    band_n = band_n[keep]
    total, n_users = len(use), use.sum()
    # Expected users / non-users per band are fixed under permutation (margins fixed).
    exp_users = band_n * n_users / total
    exp_non = band_n - exp_users
    # Permuted use labels: one row per permutation, users counted per band.
    perms = rng.permuted(np.tile(use, (N_PERMUTATIONS, 1)), axis=1)
    users = np.stack([perms[:, band == b].sum(axis=1) for b in np.flatnonzero(keep)], axis=1)
    non = band_n - users
    stats = ((users - exp_users) ** 2 / exp_users + (non - exp_non) ** 2 / exp_non).sum(axis=1)
    hits = int((stats >= observed - 1e-9).sum())
    return (hits + 1) / (N_PERMUTATIONS + 1)


def logistic_or(use: pd.Series, pss: pd.Series) -> dict[str, float | str]:
    """Logistic regression of use on PSS; odds ratio per ODDS_RATIO_STEP points.

    Args:
        use: 0/1 use indicator.
        pss: PSS total.

    Returns:
        Odds ratio, 95% CI bounds, p-value and a note (empty if the fit was clean).
    """
    out: dict[str, float | str] = {"OR_per5": np.nan, "OR_CI_low": np.nan,
                                   "OR_CI_high": np.nan, "OR_p": np.nan, "logit_note": ""}
    if use.sum() < 2:
        out["logit_note"] = "too few users to fit"
        return out
    X = sm.add_constant(pss.astype(float).rename("pss"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fit = sm.Logit(use.astype(float), X).fit(disp=False)
        except Exception as err:  # perfect separation etc.
            out["logit_note"] = f"fit failed: {type(err).__name__}"
            return out
    beta = fit.params["pss"]
    lo, hi = fit.conf_int().loc["pss"]
    out.update(OR_per5=float(np.exp(ODDS_RATIO_STEP * beta)),
               OR_CI_low=float(np.exp(ODDS_RATIO_STEP * lo)),
               OR_CI_high=float(np.exp(ODDS_RATIO_STEP * hi)),
               OR_p=float(fit.pvalues["pss"]))
    notes = []
    if not fit.mle_retvals.get("converged", True):
        notes.append("did not converge")
    if any("separation" in str(w.message).lower() for w in caught):
        notes.append("possible separation")
    if use.sum() < 10:
        notes.append(f"only {int(use.sum())} users: unstable")
    out["logit_note"] = "; ".join(notes)
    return out


def analyse(pss: pd.Series, flags: pd.DataFrame, scoring: str,
            rng: np.random.Generator) -> pd.DataFrame:
    """Run every test for every substance under one PSS scoring.

    Args:
        pss: PSS total per student (0-40 scale).
        flags: 0/1 use indicators (one column per substance).
        scoring: Label of the PSS scoring, stored in the output.
        rng: Random generator for the permutation test.

    Returns:
        One row per substance with prevalence, group comparison, band table,
        chi-square and logistic-regression results.
    """
    band = pss_band(pss)
    rows = []
    for substance in flags.columns:
        use = flags[substance]
        users, non = pss[use == 1], pss[use == 0]
        row: dict[str, float | int | str] = {
            "scoring": scoring, "substance": substance, "n": len(use),
            "n_users": int(use.sum()), "prevalence_pct": 100 * use.mean(),
            "pss_mean_users": users.mean(), "pss_mean_nonusers": non.mean(),
            "pss_median_users": users.median(), "pss_median_nonusers": non.median(),
        }
        if len(users) and len(non):
            u_stat, u_p = mannwhitneyu(users, non, alternative="two-sided")
            row.update(mwu_U=float(u_stat), mwu_p=float(u_p))

        for name in BAND_NAMES:
            in_band = band == name
            row[f"n_{name}"] = int(in_band.sum())
            row[f"users_{name}"] = int(use[in_band].sum())
            row[f"prev_{name}_pct"] = 100 * use[in_band].mean() if in_band.any() else np.nan

        table = pd.crosstab(band, use).reindex(index=BAND_NAMES, columns=[0, 1], fill_value=0)
        table = table[table.sum(axis=1) > 0]  # drop empty bands
        if table[1].sum() > 0 and len(table) > 1:
            chi2, chi_p, dof, expected = chi2_contingency(table.to_numpy(), correction=False)
            row.update(chi2=float(chi2), chi2_dof=int(dof), chi2_p=float(chi_p),
                       min_expected=float(expected.min()))
            if expected.min() < MIN_EXPECTED:
                codes = band.cat.codes.to_numpy()
                row["perm_p"] = permutation_chi2_p(use.to_numpy(), codes, chi2, rng)
                row["chi2_note"] = (f"expected count {expected.min():.1f} < {MIN_EXPECTED:.0f}: "
                                    "chi-square approximate; use perm_p")
        row.update(logistic_or(use, pss))
        rows.append(row)
    return pd.DataFrame(rows)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion.

    Args:
        k: Successes.
        n: Trials.
        z: Normal quantile.

    Returns:
        (low, high) as proportions; (nan, nan) when n is 0.
    """
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def plot_prevalence(results: pd.DataFrame, out: Path) -> None:
    """Grouped bars: prevalence of each substance by PSS band, with Wilson 95% CIs.

    Args:
        results: Output of ``analyse`` for a single scoring.
        out: PNG path.
    """
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(results))
    width = 0.26
    for j, (name, color) in enumerate(zip(BAND_NAMES, BAND_COLORS)):
        offsets = x + (j - 1) * width
        heights, err_lo, err_hi = [], [], []
        for _, r in results.iterrows():
            k, n = int(r[f"users_{name}"]), int(r[f"n_{name}"])
            lo, hi = wilson_interval(k, n)
            p = 100 * k / n if n else np.nan
            heights.append(p)
            err_lo.append(p - 100 * lo)
            err_hi.append(100 * hi - p)
        lo_band, hi_band = next((lo, hi) for b, lo, hi in BANDS if b == name)
        n_band = int(results.iloc[0][f"n_{name}"])
        ax.bar(offsets, heights, width=width - 0.03, color=color, edgecolor="white",
               linewidth=1, label=f"{name} stress (PSS {lo_band}-{hi_band}, n={n_band})")
        ax.errorbar(offsets, heights, yerr=[err_lo, err_hi], fmt="none",
                    ecolor="#3a3a3a", elinewidth=1, capsize=2.5)
        for xo, h, up, (_, r) in zip(offsets, heights, err_hi, results.iterrows()):
            ax.text(xo, h + up + 0.3, f"{int(r[f'users_{name}'])}", ha="center",
                    va="bottom", fontsize=8, color=TEXT_SECONDARY)

    labels = [f"{s.replace('_', ' ')}\n({int(n)} users)"
              for s, n in zip(results["substance"], results["n_users"])]
    ax.set_xticks(x, labels)
    ax.set_ylabel("Students using (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("Substance use by perceived-stress band (PSS-10, standard scoring)",
                 fontsize=11, loc="left", pad=28)
    ax.text(0, -0.2, "Bars: % of band using; number above = users in that band; "
            "whiskers = 95% Wilson CI.", transform=ax.transAxes, fontsize=8,
            color=TEXT_SECONDARY)
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=len(BAND_NAMES), handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def print_summary(results: pd.DataFrame) -> None:
    """Print a compact summary table for each scoring.

    Args:
        results: Combined output of ``analyse`` for all scorings.
    """
    for scoring, block in results.groupby("scoring", sort=False):
        print(f"\n=== PSS scoring: {scoring} ===")
        view = pd.DataFrame({
            "substance": block["substance"],
            "users": block["n_users"].astype(str) + "/" + block["n"].astype(str),
            "prev%": block["prevalence_pct"].round(1),
            "PSS mean use/non": block["pss_mean_users"].round(1).astype(str) + " / "
                                + block["pss_mean_nonusers"].round(1).astype(str),
            "median use/non": block["pss_median_users"].astype(str) + " / "
                              + block["pss_median_nonusers"].astype(str),
            "MWU p": block["mwu_p"].round(3),
            **{f"{b}%(k/n)": block[f"prev_{b}_pct"].round(1).astype(str) + " ("
               + block[f"users_{b}"].astype(str) + "/" + block[f"n_{b}"].astype(str) + ")"
               for b in BAND_NAMES},
            "chi2 p": block["chi2_p"].round(3),
            "perm p": block.get("perm_p", pd.Series(np.nan, index=block.index)).round(3),
            "OR/5pts [95% CI]": block["OR_per5"].round(2).astype(str) + " ["
                                + block["OR_CI_low"].round(2).astype(str) + ", "
                                + block["OR_CI_high"].round(2).astype(str) + "]",
            "OR p": block["OR_p"].round(3),
        })
        print(view.to_string(index=False))
        for _, r in block.iterrows():
            notes = [str(r.get(c)) for c in ("chi2_note", "logit_note")
                     if isinstance(r.get(c), str) and r.get(c)]
            if notes:
                print(f"  note [{r['substance']}]: " + " | ".join(notes))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Returns:
        Namespace with ``data`` and ``results_dir``.
    """
    parser = argparse.ArgumentParser(description="Check the PSS <-> substance-use link.")
    parser.add_argument("--data", type=Path,
                        default=Path("data/coping/12889_2018_6310_MOESM5_ESM.dat"),
                        help="tab-separated survey file")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="where to write the CSV and figure (default: results)")
    return parser.parse_args()


def main() -> None:
    """Load the survey, run the checks under both PSS scorings, save outputs."""
    args = parse_args()
    df = load_coping(resolve_path(args.data))
    results_dir = resolve_path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    describe_file(df)
    flags = substance_flags(df)
    rng = np.random.default_rng(SEED)

    standard = analyse(pss_standard(df), flags, "standard (items 4,5,7,8 reversed)", rng)
    as_filed = analyse(df["pss_t"], flags, "file pss_t (no reversal)", rng)
    results = pd.concat([standard, as_filed], ignore_index=True)

    print_summary(results)
    csv_path = results_dir / "coping_link_check.csv"
    png_path = results_dir / "coping_prevalence_by_stress.png"
    results.to_csv(csv_path, index=False, float_format="%.4g")
    plot_prevalence(standard, png_path)
    print(f"\nSaved {csv_path.relative_to(resolve_path(Path('.')))} "
          f"and {png_path.relative_to(resolve_path(Path('.')))}")


if __name__ == "__main__":
    main()
