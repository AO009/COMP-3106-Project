"""Data preparation shared by all models: loading, filtering, targets, imputation.

Input is data/weekly.csv produced by src/load_data.py (one row per student-week).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

# Features used by every model. Mood (81% missing) and anything derived from
# stress are deliberately excluded.
FEATURES: list[str] = ["week", "deadlines_total", "sleep_hours_mean", "sleep_quality_mean"]
IMPUTED_FEATURES: list[str] = ["sleep_hours_mean", "sleep_quality_mean"]

TARGET_REG: str = "stress_mean"  # 1 = feeling great ... 5 = stressed out
TARGET_CLF: str = "stress_level"

# Hard stress-level cut-offs: low < LOW_MEDIUM_CUT <= medium < MEDIUM_HIGH_CUT <= high.
LOW_MEDIUM_CUT: float = 2.5
MEDIUM_HIGH_CUT: float = 3.5
STRESS_LEVELS: list[str] = ["low", "medium", "high"]

MIN_STRESS_WEEKS: int = 6  # a student needs stress reported in >= this many weeks


def resolve_path(path: Path) -> Path:
    """Interpret a relative path as relative to the repository root.

    Args:
        path: Absolute or repo-relative path.

    Returns:
        An absolute path.
    """
    return path if path.is_absolute() else REPO_ROOT / path


def load_weekly(path: Path) -> pd.DataFrame:
    """Load the weekly student table.

    Args:
        path: Path to weekly.csv.

    Returns:
        The table, sorted by uid and week.
    """
    df = pd.read_csv(resolve_path(path))
    return df.sort_values(["uid", "week"]).reset_index(drop=True)


def filter_students(df: pd.DataFrame, min_weeks: int = MIN_STRESS_WEEKS) -> pd.DataFrame:
    """Keep students with enough stress data and known deadlines, and labelled rows only.

    A student is kept if stress_mean is present in at least ``min_weeks`` weeks and
    deadlines_total is never missing (students absent from deadlines.csv have it
    missing for every week). Rows with a missing target are then dropped.

    Args:
        df: Weekly table from load_weekly().
        min_weeks: Minimum number of weeks with a stress response.

    Returns:
        The filtered table (rows with a target only).
    """
    per_student = df.groupby("uid").agg(
        n_stress_weeks=(TARGET_REG, "count"),
        deadlines_missing=("deadlines_total", lambda s: s.isna().any()),
    )
    keep = per_student.index[
        (per_student["n_stress_weeks"] >= min_weeks) & ~per_student["deadlines_missing"]
    ]
    out = df[df["uid"].isin(keep) & df[TARGET_REG].notna()]
    return out.reset_index(drop=True)


def stress_level(stress: pd.Series | np.ndarray) -> np.ndarray:
    """Bin continuous stress scores into low / medium / high with the fixed cut-offs.

    Args:
        stress: Stress scores on the 1-5 scale.

    Returns:
        Array of labels from STRESS_LEVELS.
    """
    values = np.asarray(stress, dtype=float)
    idx = np.digitize(values, [LOW_MEDIUM_CUT, MEDIUM_HIGH_CUT])  # x < 2.5 -> 0, 2.5 <= x < 3.5 -> 1, else 2
    return np.array(STRESS_LEVELS, dtype=object)[idx]


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add the classification target column (stress_level) to the table.

    Args:
        df: Table containing TARGET_REG.

    Returns:
        A copy with a TARGET_CLF column.
    """
    out = df.copy()
    out[TARGET_CLF] = stress_level(out[TARGET_REG])
    return out


def prepare_data(path: Path) -> pd.DataFrame:
    """Load, filter and add targets: the modelling table used by every experiment.

    Args:
        path: Path to weekly.csv.

    Returns:
        Filtered table with FEATURES, TARGET_REG and TARGET_CLF (sleep may still be NaN).
    """
    return add_targets(filter_students(load_weekly(path)))


def impute_from_train(
    train: pd.DataFrame, *others: pd.DataFrame
) -> tuple[pd.DataFrame, ...]:
    """Fill missing sleep features with medians computed on the training rows only.

    The medians come from ``train`` alone, so nothing about the held-out student
    leaks into the training data.

    Args:
        train: Training rows (other students); defines the medians.
        *others: Further tables (e.g. the held-out student's rows) to fill with
            the same medians.

    Returns:
        Imputed copies of ``train`` followed by each table in ``others``.
    """
    medians = train[IMPUTED_FEATURES].median()
    return tuple(t.fillna(medians) for t in (train, *others))


def split_seen_test(student: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one student's rows into their first k weeks (seen) and the rest (test).

    Used both by the outer LOSO loop and by inner tuning loops that simulate it.

    Args:
        student: Rows of a single student (only weeks with a target).
        k: Number of earliest available weeks treated as seen.

    Returns:
        (seen, test) DataFrames.
    """
    ordered = student.sort_values("week")
    return ordered.iloc[:k], ordered.iloc[k:]


def split_by_week(student: pd.DataFrame, last_seen_week: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one student's rows by calendar week: weeks <= last_seen_week are seen.

    Unlike split_seen_test (first k *available* weeks), this splits at a fixed
    point of the term, e.g. weeks 1-5 vs 6-10.

    Args:
        student: Rows of a single student.
        last_seen_week: Last calendar week treated as seen.

    Returns:
        (seen, test) DataFrames, each sorted by week.
    """
    ordered = student.sort_values("week")
    is_seen = ordered["week"] <= last_seen_week
    return ordered[is_seen], ordered[~is_seen]


def features(df: pd.DataFrame) -> np.ndarray:
    """Return the model feature matrix for a table.

    Args:
        df: Table containing FEATURES (already imputed).

    Returns:
        A float array of shape (n_rows, len(FEATURES)).
    """
    return df[FEATURES].to_numpy(dtype=float)
