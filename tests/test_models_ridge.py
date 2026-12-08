"""Tests for the population ridge model and the ridge-based TD offset in src/models.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import FEATURES, TARGET_REG, features
from models import (TD_OFFSET_RIDGE, population_regression_specs, ridge_coefficients,
                    td_offset, tuned_population_ridge)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """Synthetic training table with a known linear relationship (6 students x 10 weeks)."""
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({
        "uid": np.repeat([f"s{i}" for i in range(6)], 10),
        "week": np.tile(np.arange(1, 11), 6),
        "deadlines_total": rng.integers(0, 6, n).astype(float),
        "sleep_hours_mean": rng.uniform(4, 9, n),
        "sleep_quality_mean": rng.uniform(1, 4, n),
    })
    df[TARGET_REG] = (3 + 0.05 * df["week"] + 0.2 * df["deadlines_total"]
                      - 0.15 * df["sleep_hours_mean"] - 0.1 * df["sleep_quality_mean"]
                      + rng.normal(0, 0.05, n))
    return df


def test_coefficients_in_original_units(table: pd.DataFrame) -> None:
    """With negligible penalty, back-transformed coefficients equal unscaled OLS."""
    pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1e-8))])
    pipe.fit(features(table), table[TARGET_REG])
    coef = ridge_coefficients(pipe)
    ols = LinearRegression().fit(features(table), table[TARGET_REG])
    np.testing.assert_allclose(coef[FEATURES].to_numpy(), ols.coef_, atol=1e-6)
    assert coef["intercept"] == pytest.approx(ols.intercept_, abs=1e-6)
    # and the back-transformed model reproduces the pipeline's predictions
    manual = features(table) @ coef[FEATURES].to_numpy() + coef["intercept"]
    np.testing.assert_allclose(manual, pipe.predict(features(table)), atol=1e-8)


def test_tuned_ridge_recovers_signs(table: pd.DataFrame) -> None:
    """The tuned population ridge recovers the signs of a clean linear signal."""
    coef = ridge_coefficients(tuned_population_ridge(table))
    assert coef["deadlines_total"] > 0 and coef["sleep_hours_mean"] < 0


def test_population_ridge_in_step3_specs() -> None:
    """population_ridge is evaluated alongside population_knn in Step 3."""
    names = [spec.name for spec in population_regression_specs()]
    assert "population_ridge" in names and "population_knn" in names


def test_td_offset_ridge_adds_td_offset(table: pd.DataFrame) -> None:
    """td_offset_ridge = ridge prediction + TD offset of the seen weeks' ridge residuals."""
    train, seen = table[table["uid"] != "s0"], table[table["uid"] == "s0"].head(4).copy()
    seen[TARGET_REG] += 0.5
    pop = tuned_population_ridge(train)
    residuals = seen[TARGET_REG].to_numpy() - pop.predict(features(seen))
    expected_offset = td_offset(residuals, 0.3)
    rows = table[table["uid"] == "s0"].tail(3)
    pred = TD_OFFSET_RIDGE.fit(train, seen, 0.3)(rows)
    np.testing.assert_allclose(pred, pop.predict(features(rows)) + expected_offset)
    assert TD_OFFSET_RIDGE.fit(train, seen.iloc[:0], 0.3)(rows) == pytest.approx(
        pop.predict(features(rows)))
