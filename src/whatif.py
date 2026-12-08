"""Step 7: what-if prediction logic (no user interface; see whatif_cli.py).

Given a student's PAST weeks (deadlines, sleep, reported stress) and a FUTURE
scenario (deadlines and expected sleep per upcoming week), predict weekly stress
for the future weeks twice:

* typical:      the within-student population model (models.tuned_population_within):
                training grand-mean stress + shared slopes . (x - grand-mean
                features). For a user with no past weeks this is the whole
                prediction: an average student, moved up or down by how much
                deadlines, sleep and week of term change stress WITHIN a student;
* personalized: typical + the student's personal offset, learned from the past
                weeks with the TD update of Step 5 and clipped to the 1-5 scale.

Why not the population k-NN of Steps 3-5: across students, deadlines do not
predict stress (r = -0.03), so k-NN and a plain population ridge learn a flat
or negative load effect and the presets barely moved (or lowered) predicted
stress. Within students the effect is clear (r = +0.24). In the LOSO
evaluation, td_offset_within matched or beat the k-NN TD offset for k >= 2
and on the weeks 1-5 -> 6-10 split (MAE 0.538 vs 0.567); see run_td.py.

Each future week is also described with the course-concept components of Step 6:
fuzzy stress memberships (low/medium/high), the fuzzy pressure score (0-10, from
personalized stress and sleep) and the Bayesian network's
P(stress level | deadlines level).

Everything is reused from models.py, fuzzy.py and bayes_net.py; nothing is
re-implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from bayes_net import CHAIN, Factor, add_bn_columns, fit_cpts, posterior
from data_utils import (FEATURES, IMPUTED_FEATURES, STRESS_LEVELS, TARGET_REG, features,
                        impute_from_train, prepare_data, split_by_week)
from fuzzy import defuzzify_level, membership_matrix, pressure
from models import (WithinStudentModel, population_residuals, td_offset,
                    tuned_population_within)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

# Population model: within-student slopes, ridge penalty tuned by GroupKFold on
# the training students (alpha = 100 when fit on all 34 students).
# TD learning rate: chosen in all 34 rounds of the weeks 1-5 -> 6-10 split for
# td_offset_within (and in 30 of 34 for the k-NN td_offset).
TD_ALPHA: float = 0.3
STRESS_MIN, STRESS_MAX = 1.0, 5.0  # 1 = feeling great ... 5 = stressed out
LAST_PAST_WEEK: int = 5  # examples: weeks 1-5 are "past", weeks 6-10 the scenario
SAME_AS_TYPICAL: float = 0.1  # |LRI| below this is described as "about the same"

# User-facing CSV columns -> internal column names used by the models.
INPUT_COLUMNS: dict[str, str] = {
    "week": "week",
    "deadlines": "deadlines_total",
    "sleep_hours": "sleep_hours_mean",
    "sleep_quality": "sleep_quality_mean",
    "stress": TARGET_REG,
}
FUTURE_INPUTS: list[str] = ["week", "deadlines", "sleep_hours", "sleep_quality"]
PAST_INPUTS: list[str] = [*FUTURE_INPUTS, "stress"]


@dataclass(frozen=True)
class Example:
    """A real StudentLife student used as a demo example.

    Attributes:
        uid: StudentLife user id.
        description: Why the student was chosen.
    """

    uid: str
    description: str


# Chosen by a fixed rule (not by how well the demo works): among students with
# >= 4 past weeks (1-5) and >= 4 future weeks (6-10) whose own weeks 6-10 lie
# inside the range of the training data (no "beyond the data" week when they
# are left out), the highest, lowest and closest-to-zero TD-based
# Load-Resilience Index from weeks 1-5 (leave-one-out within-student model).
# The range condition excludes u49, who logged 8-10 deadlines almost every week.
# Exception for A: the rule's pick, u59 (index +0.93), averages 5.2 deadlines a
# week (the class median is 2), so their index partly reflects unusual deadline
# counts. A uses the next-highest student with a normal load instead: u32
# (index +0.70, 2.5 deadlines a week).
EXAMPLES: dict[str, Example] = {
    "A": Example("u32", "calmer than predicted (high Load-Resilience Index, normal load)"),
    "B": Example("u17", "more stressed than predicted (lowest Load-Resilience Index)"),
    "C": Example("u58", "close to the typical student (index near zero)"),
}


@dataclass(frozen=True)
class Preset:
    """A hypothetical transformation of the future scenario.

    Attributes:
        label: Human-readable description.
        deadline_factor: Multiplier on weekly deadlines.
        sleep_change: Hours added to expected sleep (negative = less sleep).
    """

    label: str
    deadline_factor: float
    sleep_change: float


PRESETS: dict[str, Preset] = {
    "same": Preset("scenario as given", 1.0, 0.0),
    "plus1": Preset("+1 course (deadlines x1.25)", 1.25, 0.0),
    "heavy": Preset("heavy term (deadlines x1.5, sleep -1 h)", 1.5, -1.0),
    "med": Preset("med-school style (deadlines x2, sleep -1.5 h)", 2.0, -1.5),
}
SLEEP_FLOOR: float = 0.0  # presets never push expected sleep below this


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class WhatIfModels:
    """Everything fitted on the training students, reused for every prediction.

    Attributes:
        population: Within-student population model (grand mean + shared slopes).
        cpts: Bayesian network CPTs (Deadlines -> Stress -> Sleep).
        medians: Training medians used to fill missing sleep values.
        ranges: Feature -> (min, max) observed in the training data.
        train_uids: Students the models were trained on.
    """

    population: WithinStudentModel
    cpts: dict[str, Factor]
    medians: pd.Series
    ranges: dict[str, tuple[float, float]]
    train_uids: frozenset[str]


def load_training_table(path: Path) -> pd.DataFrame:
    """Load the filtered modelling table (34 students) used by Steps 3-6.

    Args:
        path: Path to weekly.csv.

    Returns:
        Filtered table (sleep may contain NaN).
    """
    return prepare_data(path)


def fit_models(df: pd.DataFrame, exclude_uid: Optional[str] = None) -> WhatIfModels:
    """Fit the within-student population model and the Bayesian network.

    Optionally leaves one student out (the demo examples), so neither their
    weeks nor their means are used anywhere in training.

    Args:
        df: Filtered modelling table (raw, with NaN sleep).
        exclude_uid: Student to leave out (examples: the demo student), or None.

    Returns:
        The fitted models plus the training medians and feature ranges.
    """
    train_raw = df if exclude_uid is None else df[df["uid"] != exclude_uid]
    (train,) = impute_from_train(train_raw)
    population = tuned_population_within(train)
    cpts = fit_cpts(add_bn_columns(train_raw), CHAIN)  # BN uses raw sleep (NaN skipped)
    ranges = {col: (float(train_raw[col].min()), float(train_raw[col].max())) for col in FEATURES}
    return WhatIfModels(population=population, cpts=cpts, medians=train_raw[IMPUTED_FEATURES].median(),
                        ranges=ranges, train_uids=frozenset(train_raw["uid"]))


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def to_internal(table: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    """Check user-facing columns and rename them to the models' column names.

    Sleep values may be blank (they are filled with training medians later);
    week and deadlines (and stress, for past weeks) must be present.

    Args:
        table: Table with user-facing column names (see INPUT_COLUMNS).
        required: Columns that must exist.

    Returns:
        Copy with internal column names, sorted by week.

    Raises:
        ValueError: If a column is missing or a required value is blank.
    """
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    out = table[required].apply(pd.to_numeric, errors="coerce")
    must_have = [c for c in required if c not in ("sleep_hours", "sleep_quality")]
    blank = out[must_have].isna().any(axis=1)
    if blank.any():
        raise ValueError(f"blank or non-numeric {must_have} in row(s) "
                         f"{list(np.flatnonzero(blank) + 1)}")
    return out.rename(columns=INPUT_COLUMNS).sort_values("week").reset_index(drop=True)


def read_scenario_csv(path: Path, past: bool) -> pd.DataFrame:
    """Read a past-weeks or future-scenario CSV (lines starting with '#' are comments).

    Args:
        path: CSV path.
        past: True for past weeks (needs a stress column), False for the future scenario.

    Returns:
        Table with internal column names.
    """
    table = pd.read_csv(path, comment="#", skipinitialspace=True)
    table.columns = table.columns.str.strip()
    if table.empty and not past:
        raise ValueError(f"{path.name} has no weeks: add at least one row under the header")
    return to_internal(table, PAST_INPUTS if past else FUTURE_INPUTS)


def example_weeks(df: pd.DataFrame, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Past weeks (1-5) and future weeks (6-10) of an example student, raw values.

    Args:
        df: Filtered modelling table.
        key: Example key (A, B or C).

    Returns:
        (past, future); ``future`` keeps the actual stress for comparison.
    """
    student = df[df["uid"] == EXAMPLES[key].uid]
    past, future = split_by_week(student, LAST_PAST_WEEK)
    cols = ["week", "deadlines_total", "sleep_hours_mean", "sleep_quality_mean", TARGET_REG]
    return past[cols].reset_index(drop=True), future[cols].reset_index(drop=True)


def apply_preset(future: pd.DataFrame, preset: str, medians: pd.Series) -> pd.DataFrame:
    """Transform a future scenario with a hypothetical preset.

    Missing sleep is filled with the training medians first, so the sleep change
    applies to every week; a ``sleep_imputed`` column remembers which weeks were
    filled.

    Args:
        future: Future weeks (internal column names).
        preset: Key of PRESETS.
        medians: Training medians for the sleep columns.

    Returns:
        Transformed copy.
    """
    spec = PRESETS[preset]
    imputed = sleep_imputed_mask(future)
    out = future.fillna({c: medians[c] for c in IMPUTED_FEATURES})
    out["deadlines_total"] = out["deadlines_total"] * spec.deadline_factor
    out["sleep_hours_mean"] = (out["sleep_hours_mean"] + spec.sleep_change).clip(lower=SLEEP_FLOOR)
    out["sleep_imputed"] = imputed
    return out


def sleep_imputed_mask(future: pd.DataFrame) -> np.ndarray:
    """Which weeks have no sleep-hours value of their own (filled from training medians).

    Args:
        future: Future weeks, possibly already passed through apply_preset().

    Returns:
        Boolean array, one entry per row.
    """
    if "sleep_imputed" in future:
        return future["sleep_imputed"].to_numpy(dtype=bool)
    return future["sleep_hours_mean"].isna().to_numpy()


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioResult:
    """Predictions for one scenario.

    Attributes:
        offset: Personal TD offset (actual - typical, learned from past weeks).
        n_past: Number of past weeks with reported stress used for the offset.
        weeks: One row per future week (inputs, predictions, fuzzy, BN, flags).
    """

    offset: float
    n_past: int
    weeks: pd.DataFrame

    @property
    def lri(self) -> float:
        """TD-based Load-Resilience Index = -offset (positive = calmer than predicted).

        This is the demo's definition: minus the TD offset (alpha = TD_ALPHA) over
        the past weeks, i.e. a recency-weighted average of -(actual - typical)
        that is shrunk towards 0 when few weeks are known. Step 5's
        results/resilience_index.csv instead uses the plain mean of
        -(actual - typical) over all of a student's weeks, so the two numbers differ.
        """
        return -self.offset


def personal_offset(models: WhatIfModels, past: pd.DataFrame,
                    alpha: float = TD_ALPHA) -> tuple[float, int]:
    """Learn the personal offset from past weeks with the TD update (Step 5).

        offset <- offset + alpha * ((actual - typical) - offset),  starting at 0

    Args:
        models: Fitted models.
        past: Past weeks with reported stress (internal column names).
        alpha: TD learning rate.

    Returns:
        (offset, number of past weeks used). With no past weeks the offset is 0.
    """
    if TARGET_REG not in past:
        return 0.0, 0
    past = past.dropna(subset=[TARGET_REG])
    if past.empty:
        return 0.0, 0
    (filled,) = impute_with(models, past)
    return td_offset(population_residuals(models.population, filled), alpha), len(past)


def impute_with(models: WhatIfModels, *tables: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Fill missing sleep values with the training medians.

    Args:
        models: Fitted models (provides the medians).
        *tables: Tables to fill.

    Returns:
        Filled copies.
    """
    return tuple(t.fillna({c: models.medians[c] for c in IMPUTED_FEATURES}) for t in tables)


def out_of_range(models: WhatIfModels, rows: pd.DataFrame) -> list[str]:
    """Per row, which inputs lie outside the range seen in the training data.

    Args:
        models: Fitted models (provides the training ranges).
        rows: Future weeks (internal column names, sleep filled).

    Returns:
        One comma-separated string per row (empty if every input is in range).
    """
    names = {"week": "week", "deadlines_total": "deadlines",
             "sleep_hours_mean": "sleep hours", "sleep_quality_mean": "sleep quality"}
    flags = []
    for _, row in rows.iterrows():
        outside = [names[c] for c in FEATURES
                   if not models.ranges[c][0] <= row[c] <= models.ranges[c][1]]
        flags.append(", ".join(outside))
    return flags


def predict_scenario(models: WhatIfModels, past: pd.DataFrame, future: pd.DataFrame,
                     alpha: float = TD_ALPHA) -> ScenarioResult:
    """Predict every future week: typical, personalized, fuzzy, pressure and BN.

    Args:
        models: Fitted models.
        past: Past weeks (may be empty).
        future: Future scenario (internal column names; sleep may be NaN). An
            optional stress column (examples) is kept as ``actual``.
        alpha: TD learning rate for the personal offset.

    Returns:
        ScenarioResult with one row per future week.
    """
    offset, n_past = personal_offset(models, past, alpha)
    (filled,) = impute_with(models, future)
    typical = models.population.predict(features(filled))
    yours = np.clip(typical + offset, STRESS_MIN, STRESS_MAX)
    mu = membership_matrix(yours)

    weeks = filled[FEATURES].copy()
    weeks["sleep_imputed"] = sleep_imputed_mask(future)
    weeks["typical"] = typical
    weeks["yours"] = yours
    weeks["actual"] = (future[TARGET_REG].to_numpy() if TARGET_REG in future
                       else np.full(len(future), np.nan))
    weeks["level"] = defuzzify_level(yours)
    for j, level in enumerate(STRESS_LEVELS):
        weeks[f"mu_{level}"] = mu[:, j]
    weeks["pressure"] = [pressure(s, h) for s, h in zip(yours, filled["sleep_hours_mean"])]
    d_level = add_bn_columns(filled.assign(**{TARGET_REG: yours}))["deadline_level"]
    weeks["deadline_level"] = d_level.to_numpy()
    p_stress = np.array([posterior(models.cpts, "S", {"D": d}) for d in d_level])
    for j, level in enumerate(STRESS_LEVELS):
        weeks[f"p_{level}"] = p_stress[:, j]
    weeks["beyond_data"] = out_of_range(models, filled)
    return ScenarioResult(offset=offset, n_past=n_past, weeks=weeks.reset_index(drop=True))


def resilience_sentence(result: ScenarioResult) -> str:
    """Plain-English description of the Load-Resilience Index.

    Args:
        result: Scenario predictions.

    Returns:
        One sentence.
    """
    if result.n_past == 0:
        return ("No past weeks given, so the predictions are population-only: the average "
                "student's stress, moved up or down by how load, sleep and week of term "
                "change stress within a student.")
    lri = result.lri
    based = f" (based on {result.n_past} past week{'s' if result.n_past != 1 else ''})"
    if abs(lri) < SAME_AS_TYPICAL:
        return ("You report about the same stress as students with the same load and sleep"
                + based + ".")
    direction = "less" if lri > 0 else "more"
    return (f"You tend to report {abs(lri):.1f} points {direction} stress than students "
            f"with the same load and sleep{based}.")


def summarize(result: ScenarioResult) -> dict[str, float]:
    """Scenario-level summary used by --compare-presets.

    Args:
        result: Scenario predictions.

    Returns:
        Mean typical and personalized stress, mean pressure, % weeks predicted
        "high" (largest fuzzy membership of the personalized prediction), and
        the number of weeks beyond the training data.
    """
    w = result.weeks
    return {
        "mean_typical": float(w["typical"].mean()),
        "mean_yours": float(w["yours"].mean()),
        "mean_pressure": float(w["pressure"].mean()),
        "pct_high": float(100 * (w["level"] == "high").mean()),
        "n_beyond": int((w["beyond_data"] != "").sum()),
    }


def accuracy(result: ScenarioResult) -> Optional[dict[str, float]]:
    """Mean absolute error of typical and personalized predictions vs actual stress.

    Args:
        result: Scenario predictions (examples only have ``actual``).

    Returns:
        {"mae_typical", "mae_yours", "n"} or None if no actual values exist.
    """
    w = result.weeks.dropna(subset=["actual"])
    if w.empty:
        return None
    return {"mae_typical": float((w["typical"] - w["actual"]).abs().mean()),
            "mae_yours": float((w["yours"] - w["actual"]).abs().mean()),
            "n": len(w)}

