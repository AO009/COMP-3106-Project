"""Tests for src/fuzzy.py: membership functions, hard levels and the pressure rule system."""

import numpy as np
import pytest

from data_utils import stress_level
from fuzzy import SLEEP_SETS, STRESS_SETS, defuzzify_level, fuzzify, membership, pressure


def test_crossovers_at_hard_cutoffs() -> None:
    """At 2.5 low = medium = 0.5, and at 3.5 medium = high = 0.5."""
    mu = fuzzify(2.5)
    assert mu["low"] == pytest.approx(0.5) and mu["medium"] == pytest.approx(0.5)
    assert mu["high"] == pytest.approx(0.0)
    mu = fuzzify(3.5)
    assert mu["medium"] == pytest.approx(0.5) and mu["high"] == pytest.approx(0.5)
    assert mu["low"] == pytest.approx(0.0)


def test_shoulders_and_peak() -> None:
    """Low is 1 up to 2, high is 1 from 4, medium peaks at 3."""
    assert fuzzify(1.0)["low"] == 1.0 and fuzzify(2.0)["low"] == 1.0
    assert fuzzify(4.0)["high"] == 1.0 and fuzzify(5.0)["high"] == 1.0
    assert fuzzify(3.0)["medium"] == 1.0


def test_memberships_in_unit_interval_and_sum_to_one() -> None:
    """Every membership is in [0, 1]; stress memberships sum to 1 on the whole scale."""
    x = np.linspace(0.0, 6.0, 601)
    for fuzzy_set in [*STRESS_SETS.values(), *SLEEP_SETS.values()]:
        mu = membership(x, fuzzy_set)
        assert np.all((mu >= 0) & (mu <= 1))
    total = sum(fuzzify(x).values())
    assert np.allclose(total, 1.0)


def test_argmax_level_matches_hard_bins() -> None:
    """Argmax membership reproduces the Step 3 hard levels, including exact cut-offs."""
    x = np.round(np.linspace(1.0, 5.0, 401), 4)
    assert list(defuzzify_level(x)) == list(stress_level(x))


@pytest.mark.parametrize("sleep", [4.0, 5.0, 6.0, 7.0, 7.5, 8.0, 8.5, 9.0, 10.0, 12.0])
def test_pressure_monotonic_in_stress(sleep: float) -> None:
    """At fixed sleep, more stress never gives less pressure."""
    values = np.array([pressure(s, sleep) for s in np.linspace(1.0, 5.0, 81)])
    assert not np.any(np.isnan(values))
    assert np.all(np.diff(values) >= -1e-9)


def test_pressure_ordering() -> None:
    """With adequate sleep, low < medium < high stress gives increasing pressure in [0, 10]."""
    assert 0.0 <= pressure(1.0, 7.0) < pressure(3.0, 7.0) < pressure(5.0, 7.0) <= 10.0


def test_pressure_defined_and_smooth_on_grid() -> None:
    """Some rule fires everywhere (no NaN) and pressure has no jumps > 1.0 between neighbours.

    Grid: stress 1-5 in steps of 0.05, sleep 3-12 h in steps of 0.1. The old
    three-rule system jumped by about 5 points at stress 3 with >= 9 h sleep.
    """
    stress = np.linspace(1.0, 5.0, 81)
    sleep = np.linspace(3.0, 12.0, 91)
    grid = np.array([[pressure(s, h) for s in stress] for h in sleep])
    assert not np.any(np.isnan(grid))
    assert np.all((grid >= 0.0) & (grid <= 10.0))
    assert np.abs(np.diff(grid, axis=1)).max() <= 1.0  # neighbours along stress
    assert np.abs(np.diff(grid, axis=0)).max() <= 1.0  # neighbours along sleep
