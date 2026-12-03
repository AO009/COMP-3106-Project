"""Tests for src/bayes_net.py: VE matches enumeration, CPTs are proper distributions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bayes_net import (CHAIN, CHAIN_PLUS_DL, DOMAINS, Factor, add_bn_columns,
                       check_ve_against_enumeration, fit_cpts, ve_query)
from data_utils import add_targets, prepare_data, resolve_path

WEEKLY = resolve_path(Path("data/weekly.csv"))


def random_cpts(structure: dict, seed: int = 0) -> dict[str, Factor]:
    """Random (normalized) CPTs for a structure, to test inference independent of data."""
    rng = np.random.default_rng(seed)
    cpts = {}
    for child, parents in structure.items():
        variables = (child, *parents)
        table = rng.random([len(DOMAINS[v]) for v in variables]) + 0.01
        cpts[child] = Factor(variables, table / table.sum(axis=0, keepdims=True))
    return cpts


def synthetic_data(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Small synthetic weekly table with some missing sleep values."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "deadlines_total": rng.integers(0, 6, n).astype(float),
        "stress_mean": rng.uniform(1, 5, n),
        "sleep_hours_mean": rng.normal(6.1, 0.9, n),
    })
    df.loc[rng.random(n) < 0.1, "sleep_hours_mean"] = np.nan
    return add_bn_columns(add_targets(df))


@pytest.mark.parametrize("structure", [CHAIN, CHAIN_PLUS_DL])
def test_ve_equals_enumeration_random_cpts(structure: dict) -> None:
    """VE (every elimination order) equals enumeration for every query, to 1e-9."""
    n_checked, max_diff = check_ve_against_enumeration(random_cpts(structure))
    assert n_checked > 0
    assert max_diff < 1e-9


@pytest.mark.skipif(not WEEKLY.exists(), reason="data/weekly.csv not built")
@pytest.mark.parametrize("structure", [CHAIN, CHAIN_PLUS_DL])
def test_ve_equals_enumeration_fitted_network(structure: dict) -> None:
    """Same check on the network learned from the real data."""
    cpts = fit_cpts(add_bn_columns(prepare_data(Path("data/weekly.csv"))), structure)
    _, max_diff = check_ve_against_enumeration(cpts)
    assert max_diff < 1e-9


@pytest.mark.parametrize("fuzzy_stress", [True, False])
@pytest.mark.parametrize("structure", [CHAIN, CHAIN_PLUS_DL])
def test_cpt_rows_sum_to_one(structure: dict, fuzzy_stress: bool) -> None:
    """Every conditional distribution P(child | parents) sums to 1 and is positive."""
    cpts = fit_cpts(synthetic_data(), structure, fuzzy_stress=fuzzy_stress)
    for cpt in cpts.values():
        assert np.allclose(cpt.table.sum(axis=0), 1.0)
        assert np.all(cpt.table > 0)


def test_fuzzy_counts_are_fractional() -> None:
    """A single week at stress 2.6 adds 0.4 to low and 0.6 to medium (before smoothing)."""
    df = add_bn_columns(add_targets(pd.DataFrame(
        {"deadlines_total": [0.0], "stress_mean": [2.6], "sleep_hours_mean": [6.0]})))
    with np.errstate(invalid="ignore"):  # unseen parent values give 0/0 without smoothing
        cpt = fit_cpts(df, CHAIN, laplace=0.0)["S"]
    assert cpt.table[:, 0] == pytest.approx([0.4, 0.6, 0.0])


def test_chain_query_by_hand() -> None:
    """P(L | D) from VE equals the hand-computed sum_s P(L|s) P(s|D)."""
    cpts = random_cpts(CHAIN, seed=1)
    p_s_given_d = cpts["S"].table      # axes (S, D)
    p_l_given_s = cpts["L"].table      # axes (L, S)
    for d in range(3):
        expected = p_l_given_s @ p_s_given_d[:, d]
        assert ve_query("L", {"D": d}, cpts.values()).table == pytest.approx(expected)
