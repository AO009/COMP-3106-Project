"""Tests for src/whatif.py and the example path of src/whatif_cli.py.

They use a small synthetic training table, so they run without data/ (which is
not committed). The synthetic students include the uids of the demo examples,
so the leave-one-out refit can be tested through the CLI's own code path.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data_utils import TARGET_REG, add_targets, features
from models import td_offset
from whatif import (EXAMPLES, STRESS_MAX, STRESS_MIN, TD_ALPHA, apply_preset, fit_models,
                    personal_offset, predict_scenario, resilience_sentence)
from whatif_cli import build_inputs

N_WEEKS = 10


@pytest.fixture(scope="module")
def training_table() -> pd.DataFrame:
    """Synthetic filtered table: 8 students x 10 weeks, stress rising with deadlines."""
    rng = np.random.default_rng(0)
    uids = [e.uid for e in EXAMPLES.values()] + ["s1", "s2", "s3", "s4", "s5"]
    rows = []
    for uid in uids:
        for week in range(1, N_WEEKS + 1):
            deadlines = int(rng.integers(0, 5))
            rows.append({
                "uid": uid, "week": week, "deadlines_total": deadlines,
                "sleep_hours_mean": float(rng.uniform(5, 8)),
                "sleep_quality_mean": float(rng.uniform(2, 4)),
                TARGET_REG: float(np.clip(2 + 0.4 * deadlines + rng.normal(0, 0.3), 1, 5)),
            })
    return add_targets(pd.DataFrame(rows))


@pytest.fixture(scope="module")
def future() -> pd.DataFrame:
    """A three-week future scenario (internal column names)."""
    return pd.DataFrame({"week": [6, 7, 8], "deadlines_total": [1.0, 3.0, 4.0],
                         "sleep_hours_mean": [7.0, 6.0, 5.5],
                         "sleep_quality_mean": [3.0, 3.0, 2.0]})


class ConstantByPhase:
    """Stand-in population model: predicts ``past_value`` for weeks <= 5 and ``future_value`` after."""

    def __init__(self, past_value: float, future_value: float) -> None:
        self.past_value, self.future_value = past_value, future_value

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict from the week column (first feature)."""
        return np.where(x[:, 0] <= 5, self.past_value, self.future_value)


def test_no_past_weeks_gives_typical(training_table: pd.DataFrame, future: pd.DataFrame) -> None:
    """With 0 past weeks the offset is 0 and personalized == typical."""
    models = fit_models(training_table)
    result = predict_scenario(models, pd.DataFrame(), future)
    assert result.offset == 0.0 and result.n_past == 0
    np.testing.assert_allclose(result.weeks["yours"], result.weeks["typical"])
    assert "population-only" in resilience_sentence(result)


def test_offset_sign_convention(training_table: pd.DataFrame, future: pd.DataFrame) -> None:
    """A student 0.5 above typical every week gets offset > 0 and LRI < 0 ('more stress')."""
    models = fit_models(training_table)
    past = training_table[training_table["uid"] == "s1"].query("week <= 5").copy()
    past[TARGET_REG] = models.population.predict(features(past)) + 0.5
    offset, n = personal_offset(models, past)
    assert n == 5
    assert offset == pytest.approx(td_offset(np.full(5, 0.5), TD_ALPHA))
    assert offset == pytest.approx(0.5 * (1 - (1 - TD_ALPHA) ** 5))
    result = predict_scenario(models, past, future)
    assert result.lri == pytest.approx(-offset) and result.lri < 0
    assert "more stress" in resilience_sentence(result)
    past[TARGET_REG] = models.population.predict(features(past)) - 0.5
    calmer = predict_scenario(models, past, future)
    assert calmer.lri > 0 and "less stress" in resilience_sentence(calmer)


@pytest.mark.parametrize("past_pred, past_stress, future_pred, bound",
                         [(1.0, 5.0, 4.5, STRESS_MAX), (5.0, 1.0, 1.5, STRESS_MIN)])
def test_personalized_clipped_to_scale(training_table: pd.DataFrame, future: pd.DataFrame,
                                       past_pred: float, past_stress: float,
                                       future_pred: float, bound: float) -> None:
    """Typical + a large offset is clipped to the 1-5 stress scale."""
    models = replace(fit_models(training_table),
                     population=ConstantByPhase(past_pred, future_pred))
    past = training_table[training_table["uid"] == "s2"].query("week <= 5").copy()
    past[TARGET_REG] = past_stress
    result = predict_scenario(models, past, future)
    assert abs(result.offset) > 3  # typical + offset is far outside 1-5
    assert np.all(result.weeks["yours"] == bound)
    assert np.all(result.weeks["typical"] == future_pred)


def test_example_refit_excludes_student(training_table: pd.DataFrame) -> None:
    """--example refits the models without that student (leave-one-out)."""
    args = argparse.Namespace(example="A", past=None, future=None)
    models, past, fut, _ = build_inputs(args, training_table)
    uid = EXAMPLES["A"].uid
    assert uid not in models.train_uids
    assert models.train_uids == set(training_table["uid"]) - {uid}
    n_other_rows = int((training_table["uid"] != uid).sum())
    assert models.population.n_rows == n_other_rows
    others = training_table[training_table["uid"] != uid]
    np.testing.assert_allclose(models.population.grand_mean_x, features(others).mean(axis=0))
    assert past["week"].max() <= 5 and fut["week"].min() >= 6


def test_presets_raise_typical_stress(training_table: pd.DataFrame,
                                      future: pd.DataFrame) -> None:
    """With a positive deadline slope, heavier presets give higher typical stress."""
    models = fit_models(training_table)
    assert models.population.coefficients()["deadlines_total"] > 0
    means = [predict_scenario(models, pd.DataFrame(),
                              apply_preset(future, key, models.medians)).weeks["typical"].mean()
             for key in ("same", "plus1", "heavy", "med")]
    assert means == sorted(means) and means[0] < means[-1]


def test_presets_and_beyond_data_flag(training_table: pd.DataFrame,
                                      future: pd.DataFrame) -> None:
    """Presets scale deadlines / shift sleep; inputs outside training ranges are flagged."""
    models = fit_models(training_table)
    med = apply_preset(future, "med", models.medians)
    np.testing.assert_allclose(med["deadlines_total"], 2 * future["deadlines_total"])
    np.testing.assert_allclose(med["sleep_hours_mean"], future["sleep_hours_mean"] - 1.5)
    weeks = predict_scenario(models, pd.DataFrame(), med).weeks
    assert "deadlines" in weeks.loc[2, "beyond_data"]  # 8 > max of 4 in training
    assert weeks.loc[0, "beyond_data"] == ""
