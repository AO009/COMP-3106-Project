"""Bayesian network Deadlines -> Stress -> Sleep with variable elimination (BN lecture).

Variables (all discrete, 3 values each):
    D = weekly deadlines   {none, some, many}
    S = stress level       {low, medium, high}
    L = sleep              {short, adequate, long}

The network is a dict mapping each variable to its conditional probability
table (CPT), stored as a Factor over (variable, *parents). CPTs are learned from
counts with Laplace (add-1) smoothing; stress is counted with fuzzy memberships.
Queries are answered by general variable elimination (ve_query), checked
against brute-force enumeration (enumerate_query).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import reduce
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from data_utils import STRESS_LEVELS, TARGET_REG
from fuzzy import membership_matrix

# --- Discretization (cut-offs chosen from the filtered data's distribution) ---
# deadlines_total per student-week: 0 -> 38 weeks, 1-2 -> 165, 3+ -> 71.
DEADLINE_LEVELS: list[str] = ["none", "some", "many"]
DEADLINE_SOME_MIN: float = 1.0  # none = 0, some = 1-2, many = 3+
DEADLINE_MANY_MIN: float = 3.0
# sleep_hours_mean tertiles over the 241 student-weeks with sleep data: 5.917, 6.357.
SLEEP_LEVELS: list[str] = ["short", "adequate", "long"]
SLEEP_ADEQUATE_MIN: float = 5.92  # short < 5.92 <= adequate < 6.36 <= long
SLEEP_LONG_MIN: float = 6.36

DOMAINS: dict[str, list[str]] = {"D": DEADLINE_LEVELS, "S": STRESS_LEVELS, "L": SLEEP_LEVELS}
COLUMNS: dict[str, str] = {"D": "deadline_level", "S": "stress_level", "L": "sleep_level"}

Structure = dict[str, tuple[str, ...]]  # variable -> parents (in topological order)
CHAIN: Structure = {"D": (), "S": ("D",), "L": ("S",)}
CHAIN_PLUS_DL: Structure = {"D": (), "S": ("D",), "L": ("S", "D")}  # adds the edge D -> L

LAPLACE: float = 1.0


# --------------------------------------------------------------------------
# Factors and inference
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Factor:
    """A factor phi(variables): a table with one axis per variable (values as indices).

    Attributes:
        variables: Variable names, one per table axis.
        table: Non-negative numbers, shape (|dom(v1)|, |dom(v2)|, ...).
    """

    variables: tuple[str, ...]
    table: np.ndarray

    def _expanded(self, variables: tuple[str, ...]) -> np.ndarray:
        """Return the table transposed/reshaped to broadcast over ``variables``."""
        present = [v for v in variables if v in self.variables]
        table = self.table.transpose([self.variables.index(v) for v in present])
        shape = [self.table.shape[self.variables.index(v)] if v in self.variables else 1
                 for v in variables]
        return table.reshape(shape)

    def multiply(self, other: Factor) -> Factor:
        """Pointwise product of two factors (over the union of their variables).

        Args:
            other: Another factor.

        Returns:
            The product factor.
        """
        variables = self.variables + tuple(v for v in other.variables if v not in self.variables)
        return Factor(variables, self._expanded(variables) * other._expanded(variables))

    def sum_out(self, var: str) -> Factor:
        """Marginalize a variable: sum the table over its axis.

        Args:
            var: Variable to eliminate.

        Returns:
            Factor without ``var``.
        """
        axis = self.variables.index(var)
        return Factor(self.variables[:axis] + self.variables[axis + 1:], self.table.sum(axis=axis))

    def reduce(self, evidence: dict[str, int]) -> Factor:
        """Restrict the factor to observed values (drop the observed variables' axes).

        Args:
            evidence: Variable -> observed value index.

        Returns:
            The reduced factor (unchanged if no evidence variable is in it).
        """
        factor = self
        for var, value in evidence.items():
            if var in factor.variables:
                axis = factor.variables.index(var)
                factor = Factor(factor.variables[:axis] + factor.variables[axis + 1:],
                                np.take(factor.table, value, axis=axis))
        return factor

    def normalize(self) -> Factor:
        """Scale the table to sum to 1 (turns an unnormalized posterior into a distribution).

        Returns:
            The normalized factor.
        """
        return Factor(self.variables, self.table / self.table.sum())


def ve_query(
    query: str,
    evidence: dict[str, int],
    factors: Iterable[Factor],
    elimination_order: Optional[Iterable[str]] = None,
) -> Factor:
    """P(query | evidence) by variable elimination.

    1. Reduce every factor by the evidence.
    2. For each hidden variable in the elimination order: multiply all factors
       that mention it, sum it out, and put the new factor back.
    3. Multiply the remaining factors and normalize.

    Args:
        query: Query variable.
        evidence: Observed variables -> value index.
        factors: The network's CPT factors.
        elimination_order: Order in which to eliminate the hidden variables
            (variables that are neither query nor evidence). Default: name order.

    Returns:
        Normalized factor over ``query``.
    """
    factors = [f.reduce(evidence) for f in factors]
    hidden = {v for f in factors for v in f.variables} - {query} - set(evidence)
    order = sorted(hidden) if elimination_order is None else [v for v in elimination_order if v in hidden]
    if set(order) != hidden:
        raise ValueError(f"elimination order {order} does not cover hidden variables {hidden}")
    for var in order:
        related = [f for f in factors if var in f.variables]
        factors = [f for f in factors if var not in f.variables]
        factors.append(reduce(Factor.multiply, related).sum_out(var))
    return reduce(Factor.multiply, factors).normalize()


def enumerate_query(query: str, evidence: dict[str, int], factors: Iterable[Factor],
                    domains: dict[str, list[str]] = DOMAINS) -> np.ndarray:
    """P(query | evidence) by brute-force enumeration of the full joint distribution.

    Sums the product of all CPT entries over every complete assignment that agrees
    with the evidence. Exponential in the number of variables; used only to check
    ve_query.

    Args:
        query: Query variable.
        evidence: Observed variables -> value index.
        factors: The network's CPT factors.
        domains: Variable -> list of values.

    Returns:
        Distribution over the query variable's values.
    """
    factors = list(factors)
    variables = sorted({v for f in factors for v in f.variables})
    dist = np.zeros(len(domains[query]))
    for values in itertools.product(*(range(len(domains[v])) for v in variables)):
        assignment = dict(zip(variables, values))
        if any(assignment[v] != value for v, value in evidence.items()):
            continue
        dist[assignment[query]] += np.prod(
            [f.table[tuple(assignment[v] for v in f.variables)] for f in factors])
    return dist / dist.sum()


def all_queries(variables: list[str], domains: dict[str, list[str]] = DOMAINS
                ) -> Iterable[tuple[str, dict[str, int]]]:
    """Every (query variable, evidence assignment) pair on a set of variables.

    Evidence ranges over every subset of the other variables and every value
    combination of that subset (including no evidence).

    Args:
        variables: Network variables.
        domains: Variable -> list of values.

    Yields:
        (query, evidence) pairs.
    """
    for query in variables:
        others = [v for v in variables if v != query]
        for r in range(len(others) + 1):
            for subset in itertools.combinations(others, r):
                for values in itertools.product(*(range(len(domains[v])) for v in subset)):
                    yield query, dict(zip(subset, values))


def check_ve_against_enumeration(cpts: dict[str, Factor],
                                 domains: dict[str, list[str]] = DOMAINS) -> tuple[int, float]:
    """Compare VE (with every elimination order) to enumeration for every query.

    Args:
        cpts: The network.
        domains: Variable -> list of values.

    Returns:
        (number of query/order combinations checked, largest absolute difference).
    """
    variables = list(cpts)
    n_checked, max_diff = 0, 0.0
    for query, evidence in all_queries(variables, domains):
        exact = enumerate_query(query, evidence, cpts.values(), domains)
        hidden = [v for v in variables if v != query and v not in evidence]
        for order in itertools.permutations(hidden):
            approx = ve_query(query, evidence, cpts.values(), order).table
            max_diff = max(max_diff, float(np.abs(approx - exact).max()))
            n_checked += 1
    return n_checked, max_diff


# --------------------------------------------------------------------------
# Data and learning
# --------------------------------------------------------------------------

def add_bn_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add discretized deadline_level and sleep_level columns (stress_level already exists).

    Computed from the raw values, so weeks without sleep data get NaN sleep_level
    (they are left out of the counts that involve L, never imputed).

    Args:
        df: Modelling table from data_utils.prepare_data().

    Returns:
        Copy with deadline_level and sleep_level columns.
    """
    out = df.copy()
    d = np.digitize(out["deadlines_total"], [DEADLINE_SOME_MIN, DEADLINE_MANY_MIN])
    out["deadline_level"] = np.array(DEADLINE_LEVELS, dtype=object)[d]
    sleep = out["sleep_hours_mean"]
    l_idx = np.digitize(sleep.fillna(0), [SLEEP_ADEQUATE_MIN, SLEEP_LONG_MIN])
    out["sleep_level"] = np.where(sleep.notna(), np.array(SLEEP_LEVELS, dtype=object)[l_idx], None)
    return out


def row_distributions(df: pd.DataFrame, fuzzy_stress: bool = True) -> dict[str, np.ndarray]:
    """Per-row distribution over each variable's values, used as (fractional) counts.

    D and L are observed exactly (one-hot rows; all-NaN rows where L is missing).
    S uses the fuzzy memberships of stress_mean (they sum to 1), or one-hot hard
    levels if ``fuzzy_stress`` is False.

    Args:
        df: Table with add_bn_columns() applied.
        fuzzy_stress: Count stress with fuzzy memberships (default) or hard bins.

    Returns:
        Dict variable -> array of shape (n_rows, n_values).
    """
    def one_hot(column: str, levels: list[str]) -> np.ndarray:
        values = df[column].to_numpy()
        out = np.array([[float(v == level) for level in levels] for v in values])
        out[pd.isna(values)] = np.nan
        return out.reshape(len(df), len(levels))

    stress = (membership_matrix(df[TARGET_REG].to_numpy()) if fuzzy_stress
              else one_hot(COLUMNS["S"], STRESS_LEVELS))
    return {"D": one_hot(COLUMNS["D"], DEADLINE_LEVELS), "S": stress,
            "L": one_hot(COLUMNS["L"], SLEEP_LEVELS)}


def fit_cpts(df: pd.DataFrame, structure: Structure = CHAIN, fuzzy_stress: bool = True,
             laplace: float = LAPLACE) -> dict[str, Factor]:
    """Learn the CPTs of a network from (fractional) counts with Laplace smoothing.

    Why fuzzy counts for stress: with hard bins, a week at 2.49 counts fully as
    "low" and a week at 2.51 fully as "medium", so the CPTs depend on an
    arbitrary cut-off. With fuzzy memberships the week at 2.6 adds 0.4 to low and
    0.6 to medium, so nearby weeks are counted alike, and the rare "low" class
    (14% of weeks with hard bins) also collects partial counts from the many weeks
    just above 2.5, which gives it more stable probability estimates.

    The count for a (child, parents) configuration is the sum over rows of the
    product of the row's distributions over those variables. Rows missing any
    involved variable (e.g. no sleep data for L) are skipped for that CPT.

    Args:
        df: Training table with add_bn_columns() applied.
        structure: Variable -> parents.
        fuzzy_stress: Use fuzzy stress memberships as counts.
        laplace: Pseudo-count added to every cell.

    Returns:
        Dict variable -> CPT factor over (variable, *parents); each column
        P(variable | parents) sums to 1.
    """
    dists = row_distributions(df, fuzzy_stress)
    cpts: dict[str, Factor] = {}
    for child, parents in structure.items():
        variables = (child, *parents)
        arrays = [dists[v] for v in variables]
        complete = ~np.any([np.isnan(a).any(axis=1) for a in arrays], axis=0)
        letters = "abcdefgh"[:len(variables)]
        spec = ",".join(f"n{c}" for c in letters) + "->" + letters
        counts = np.einsum(spec, *(a[complete] for a in arrays)) + laplace
        cpts[child] = Factor(variables, counts / counts.sum(axis=0, keepdims=True))
    return cpts


def posterior(cpts: dict[str, Factor], query: str, evidence: dict[str, str]) -> np.ndarray:
    """P(query | evidence) with evidence given by value names (missing values ignored).

    Args:
        cpts: The network.
        query: Query variable.
        evidence: Variable -> value name; None/NaN values are treated as unobserved.

    Returns:
        Distribution over the query's values.
    """
    observed = {v: DOMAINS[v].index(x) for v, x in evidence.items() if isinstance(x, str)}
    return ve_query(query, observed, cpts.values()).table


def log_likelihood(cpts: dict[str, Factor], rows: pd.DataFrame) -> np.ndarray:
    """Log P(D, S, L) of each fully observed row (hard levels); NaN if L is missing.

    Args:
        cpts: The network.
        rows: Rows with add_bn_columns() applied.

    Returns:
        Log-likelihood per row.
    """
    out = np.full(len(rows), np.nan)
    for i, (_, row) in enumerate(rows.iterrows()):
        values = {v: row[COLUMNS[v]] for v in cpts}
        if not all(isinstance(x, str) for x in values.values()):
            continue
        idx = {v: DOMAINS[v].index(x) for v, x in values.items()}
        out[i] = sum(np.log(f.table[tuple(idx[v] for v in f.variables)]) for f in cpts.values())
    return out


def cpt_frame(cpt: Factor) -> pd.DataFrame:
    """Format a CPT as a table: one row per parent configuration, one column per value.

    Args:
        cpt: CPT factor over (child, *parents).

    Returns:
        DataFrame of P(child | parents).
    """
    child, parents = cpt.variables[0], cpt.variables[1:]
    table = np.moveaxis(cpt.table, 0, -1).reshape(-1, len(DOMAINS[child]))
    if parents:
        index = pd.MultiIndex.from_product([DOMAINS[p] for p in parents],
                                           names=[f"{p}=" for p in parents])
    else:
        index = pd.Index(["(prior)"])
    return pd.DataFrame(table, index=index,
                        columns=[f"P({child}={x})" for x in DOMAINS[child]])
