"""Fuzzy stress levels and a fuzzy "overall pressure" rule system (fuzzy logic lecture).

Part 1: low / medium / high stress as fuzzy sets on the 1-5 stress scale instead
of hard cut-offs. The sets cross at the Step 3 cut-offs (2.5 and 3.5) and sum to 1
everywhere, so a week with stress 2.6 is 0.4 low and 0.6 medium.

Part 2: a Mamdani rule system in the style of the lecture's fan-speed example,
mapping (stress, sleep hours) to a crisp 0-10 pressure score through the
lecture's steps: compute truth values -> rule strength -> clip -> combine ->
defuzzify (centroid).

Every fuzzy set is a piecewise-linear membership function given by its
breakpoints (x values) and membership values, evaluated with np.interp; values
beyond the outermost breakpoints are held constant, which gives the shoulders.
"""

from __future__ import annotations

from typing import Union

import numpy as np

from data_utils import STRESS_LEVELS

ArrayLike = Union[float, np.ndarray]
FuzzySet = tuple[tuple[float, ...], tuple[float, ...]]  # (breakpoints, memberships)

# --- Stress sets (1-5 scale); crossovers at the hard cut-offs 2.5 and 3.5 ---
STRESS_LOW_FULL, STRESS_PEAK, STRESS_HIGH_FULL = 2.0, 3.0, 4.0
STRESS_SETS: dict[str, FuzzySet] = {
    "low": ((STRESS_LOW_FULL, STRESS_PEAK), (1.0, 0.0)),        # 1 at <= 2, 0 at >= 3
    "medium": ((STRESS_LOW_FULL, STRESS_PEAK, STRESS_HIGH_FULL), (0.0, 1.0, 0.0)),
    "high": ((STRESS_PEAK, STRESS_HIGH_FULL), (0.0, 1.0)),      # 0 at <= 3, 1 at >= 4
}

# --- Sleep sets (hours) ---
SLEEP_SHORT_FULL, SLEEP_MID, SLEEP_LONG_FULL = 5.0, 7.0, 9.0
SLEEP_SETS: dict[str, FuzzySet] = {
    "short": ((SLEEP_SHORT_FULL, SLEEP_MID), (1.0, 0.0)),
    "adequate": ((SLEEP_SHORT_FULL, SLEEP_MID, SLEEP_LONG_FULL), (0.0, 1.0, 0.0)),
    "long": ((SLEEP_MID, SLEEP_LONG_FULL), (0.0, 1.0)),
}

# --- Output: pressure 0-10 ---
PRESSURE_MIN, PRESSURE_MAX = 0.0, 10.0
PRESSURE_SETS: dict[str, FuzzySet] = {
    "low": ((0.0, 5.0), (1.0, 0.0)),                 # triangle (0, 0, 5)
    "medium": ((2.5, 5.0, 7.5), (0.0, 1.0, 0.0)),    # triangle (2.5, 5, 7.5)
    "high": ((5.0, 10.0), (0.0, 1.0)),               # triangle (5, 10, 10)
}
PRESSURE_GRID: np.ndarray = np.linspace(PRESSURE_MIN, PRESSURE_MAX, 1001)


def membership(x: ArrayLike, fuzzy_set: FuzzySet) -> np.ndarray:
    """Degree of membership of x in a piecewise-linear fuzzy set.

    Args:
        x: Crisp value(s).
        fuzzy_set: (breakpoints, membership values at the breakpoints).

    Returns:
        Membership degree(s) in [0, 1], same shape as x.
    """
    xp, fp = fuzzy_set
    return np.interp(np.asarray(x, dtype=float), xp, fp)


def fuzzify(stress: ArrayLike) -> dict[str, np.ndarray]:
    """Fuzzify stress score(s): membership in each stress level.

    Args:
        stress: Stress score(s) on the 1-5 scale.

    Returns:
        Dict level -> membership degree(s), for low, medium, high.
    """
    return {level: membership(stress, STRESS_SETS[level]) for level in STRESS_LEVELS}


def membership_matrix(stress: ArrayLike) -> np.ndarray:
    """Stress memberships as an (n, 3) array with columns ordered low, medium, high.

    Args:
        stress: Stress score(s).

    Returns:
        Array of shape (n, 3).
    """
    mu = fuzzify(np.atleast_1d(np.asarray(stress, dtype=float)))
    return np.column_stack([mu[level] for level in STRESS_LEVELS])


def defuzzify_level(stress: ArrayLike) -> np.ndarray:
    """Hard stress level as the set with the largest membership (argmax).

    Ties (exactly at 2.5 or 3.5) go to the higher level, matching the Step 3
    cut-offs (low < 2.5 <= medium < 3.5 <= high), so this is identical to
    data_utils.stress_level().

    Args:
        stress: Stress score(s).

    Returns:
        Array of level names.
    """
    mu = membership_matrix(stress)
    idx = mu.shape[1] - 1 - mu[:, ::-1].argmax(axis=1)  # argmax, ties -> higher level
    return np.array(STRESS_LEVELS, dtype=object)[idx]


def fuzzy_agreement(pred: ArrayLike, true: ArrayLike) -> np.ndarray:
    """Per-row fuzzy agreement sum_c min(mu_pred(c), mu_true(c)) between two stress values.

    It is the overlap of the two membership vectors: 1 when both fall in the same
    region with full membership, partial credit when they are near a shared
    boundary, 0 when they share no level. (Because the stress sets sum to 1, this
    equals 1 - 0.5 * L1 distance between the membership vectors.)

    Args:
        pred: Predicted stress score(s).
        true: Actual stress score(s).

    Returns:
        Agreement per row in [0, 1].
    """
    return np.minimum(membership_matrix(pred), membership_matrix(true)).sum(axis=1)


def pressure(stress: float, sleep_hours: float) -> float:
    """Crisp 0-10 "overall pressure" from stress and sleep with four fuzzy rules.

    Rules (Godel t-norm: AND = min; s-norm: OR = max):
        R1: IF stress is high OR sleep is short              THEN pressure is high
        R2: IF stress is medium AND sleep is adequate        THEN pressure is medium
        R3: IF stress is low AND (sleep is adequate OR long) THEN pressure is low
        R4: IF stress is medium AND sleep is long            THEN pressure is medium

    R4 completes the rule base: every stress/sleep combination now fires at
    least one rule (without it, medium stress with >= 9 h sleep fired none).
    R2 and R4 share the output set "medium", so their strengths are combined
    with max (OR) before clipping.

    Steps, as in the lecture:
        1. Compute truth values: fuzzify stress and sleep (degree in each set).
        2. Rule strength: combine each rule's antecedent truth values with min / max.
        3. Clip: cut each output set at its rule's strength, min(strength, mu_out(z)).
        4. Combine: aggregate the clipped sets with max into one output fuzzy set.
        5. Defuzzify: centroid of the combined set, sum(z * mu(z)) / sum(mu(z)).

    Args:
        stress: Stress score (1-5).
        sleep_hours: Hours of sleep.

    Returns:
        Pressure in [0, 10]. (NaN only if no rule fires, which the four rules
        rule out: the stress sets and the sleep sets each cover their whole axis.)
    """
    # 1. Compute truth values
    s = {name: float(membership(stress, fs)) for name, fs in STRESS_SETS.items()}
    sl = {name: float(membership(sleep_hours, fs)) for name, fs in SLEEP_SETS.items()}
    # 2. Rule strength
    strength = {
        "high": max(s["high"], sl["short"]),
        "medium": max(min(s["medium"], sl["adequate"]),   # R2
                      min(s["medium"], sl["long"])),      # R4
        "low": min(s["low"], max(sl["adequate"], sl["long"])),
    }
    # 3. Clip
    clipped = [np.minimum(strength[name], membership(PRESSURE_GRID, fs))
               for name, fs in PRESSURE_SETS.items()]
    # 4. Combine
    combined = np.maximum.reduce(clipped)
    # 5. Defuzzify (centroid)
    area = combined.sum()
    if area == 0:
        return float("nan")
    return float((PRESSURE_GRID * combined).sum() / area)
