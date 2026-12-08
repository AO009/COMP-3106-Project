"""Tests for the within-student ("fixed effects") population model in src/models.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_utils import FEATURES, TARGET_REG, features
from models import (TD_OFFSET_WITHIN, centre_within_students, population_regression_specs,
                    td_offset, tuned_population_within)


@pytest.fixture(scope="module")
def confounded() -> pd.DataFrame:
    """8 students x 10 weeks: within each student stress rises 0.2 per deadline, but
    students with more deadlines on average are calmer (between-student slope < 0)."""
    rng = np.random.default_rng(2)
    rows = []
    for i in range(8):
        base_deadlines = 1.0 + i          # heavier-loaded students ...
        level = 4.0 - 0.3 * i             # ... are calmer overall
        for week in range(1, 11):
            d = base_deadlines + rng.integers(-2, 3)
            rows.append({"uid": f"s{i}", "week": week, "deadlines_total": float(d),
                         "sleep_hours_mean": float(rng.uniform(5, 8)),
                         "sleep_quality_mean": float(rng.uniform(2, 4)),
                         TARGET_REG: level + 0.2 * (d - base_deadlines)
                         + rng.normal(0, 0.05)})
    return pd.DataFrame(rows)


def test_raw_slope_negative_within_slope_positive(confounded: pd.DataFrame) -> None:
    """The fixture is confounded; the within model still finds the positive slope."""
    raw_slope = np.polyfit(confounded["deadlines_total"], confounded[TARGET_REG], 1)[0]
    assert raw_slope < 0
    coef = tuned_population_within(confounded).coefficients()
    assert coef["deadlines_total"] > 0.1


def test_centring_is_per_student(confounded: pd.DataFrame) -> None:
    """After centring, every student's features and stress have mean 0."""
    centred = centre_within_students(confounded)
    means = centred.groupby("uid")[[*FEATURES, TARGET_REG]].mean()
    np.testing.assert_allclose(means.to_numpy(), 0, atol=1e-12)


def test_uses_training_students_only(confounded: pd.DataFrame) -> None:
    """Grand means come from training rows; the held-out student's rows change nothing."""
    train = confounded[confounded["uid"] != "s7"]
    held_out = confounded[confounded["uid"] == "s7"]
    model = tuned_population_within(train)
    np.testing.assert_allclose(model.grand_mean_x, features(train).mean(axis=0))
    assert model.grand_mean_y == pytest.approx(train[TARGET_REG].mean())
    assert model.n_rows == len(train)
    # Fitting td_offset_within with the held-out student's seen weeks keeps the same
    # slopes and only adds the TD offset of their residuals.
    seen, test = held_out.head(4), held_out.tail(6)
    pred = TD_OFFSET_WITHIN.fit(train, seen, 0.3)(test)
    residuals = seen[TARGET_REG].to_numpy() - model.predict(features(seen))
    np.testing.assert_allclose(pred, model.predict(features(test)) + td_offset(residuals, 0.3))


def test_k0_prediction_is_grand_mean_plus_slopes(confounded: pd.DataFrame) -> None:
    """pop_pred = grand-mean stress + slopes . (x - grand-mean features)."""
    model = tuned_population_within(confounded)
    x = features(confounded.head(5))
    expected = model.grand_mean_y + (x - model.grand_mean_x) @ model.slopes
    np.testing.assert_allclose(model.predict(x), expected)


def test_not_in_step3_population_specs() -> None:
    """population_within is evaluated in Step 5 only; Step 3's spec list is unchanged."""
    assert "population_within" not in [s.name for s in population_regression_specs()]
