"""Model and baseline builders for weekly stress prediction.

Every model is described by a ModelSpec. Its ``fit(train, seen)`` function receives

* ``train``: rows of the training students (already imputed), and
* ``seen``: the held-out student's first k weeks (empty for k = 0),

and returns a ``predict(rows) -> np.ndarray`` function. Population models ignore
``seen``; personalized models (Step 4) can use it through the same interface.
Hyperparameters are tuned inside ``fit`` with GroupKFold over training students.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_utils import TARGET_CLF, TARGET_REG, features

RANDOM_STATE: int = 0
N_INNER_FOLDS: int = 5

TREE_GRID: dict[str, list[int]] = {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [5, 10]}
KNN_GRID: dict[str, list[int]] = {"knn__n_neighbors": [5, 10, 15, 25]}

PredictFn = Callable[[pd.DataFrame], np.ndarray]
FitFn = Callable[[pd.DataFrame, pd.DataFrame], PredictFn]


@dataclass(frozen=True)
class ModelSpec:
    """A named model or baseline that the LOSO loop can train and evaluate.

    Attributes:
        name: Name used in result tables.
        task: "regression" or "classification".
        fit: Function (train, seen) -> predict function.
        uses_seen: True if the model uses the held-out student's seen weeks. If
            False, the LOSO loop fits it once per student and reuses it for all k.
    """

    name: str
    task: str
    fit: FitFn
    uses_seen: bool = False

    @property
    def target(self) -> str:
        """Name of the target column this model predicts."""
        return TARGET_REG if self.task == "regression" else TARGET_CLF


# --------------------------------------------------------------------------
# Tuning helper
# --------------------------------------------------------------------------

def tune(
    estimator: BaseEstimator,
    grid: dict[str, list[Any]],
    train: pd.DataFrame,
    target: str,
    scoring: str,
) -> BaseEstimator:
    """Tune an estimator with GroupKFold (grouped by student) and refit on all of ``train``.

    Args:
        estimator: Unfitted scikit-learn estimator or pipeline.
        grid: Hyperparameter grid for GridSearchCV.
        train: Training rows (must contain ``uid``, FEATURES and ``target``).
        target: Target column name.
        scoring: scikit-learn scoring string used to pick the best parameters.

    Returns:
        The best estimator, refit on all training rows.
    """
    search = GridSearchCV(
        estimator, grid, cv=GroupKFold(n_splits=N_INNER_FOLDS), scoring=scoring, refit=True
    )
    search.fit(features(train), train[target].to_numpy(), groups=train["uid"].to_numpy())
    return search.best_estimator_


def sklearn_predictor(model: BaseEstimator) -> PredictFn:
    """Wrap a fitted scikit-learn model as a predict function over table rows.

    Args:
        model: A fitted estimator.

    Returns:
        Function mapping a table to model predictions.
    """
    return lambda rows: model.predict(features(rows))


def constant_predictor(value: Any) -> PredictFn:
    """Return a predict function that outputs the same value for every row.

    Args:
        value: The constant prediction.

    Returns:
        Function mapping a table to an array filled with ``value``.
    """
    return lambda rows: np.full(len(rows), value, dtype=object if isinstance(value, str) else float)


# --------------------------------------------------------------------------
# Regression baselines
# --------------------------------------------------------------------------

def fit_global_mean(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Baseline: predict the mean stress of the training students.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Constant predict function.
    """
    return constant_predictor(float(train[TARGET_REG].mean()))


def fit_week_mean(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Baseline: predict the training students' mean stress for the same week of term.

    Falls back to the global training mean for a week with no training data.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function looking up the row's week.
    """
    week_means = train.groupby("week")[TARGET_REG].mean()
    overall = float(train[TARGET_REG].mean())
    return lambda rows: rows["week"].map(week_means).fillna(overall).to_numpy(dtype=float)


def fit_running_mean(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Baseline: predict the mean of the held-out student's own seen weeks.

    For k = 0 (no seen weeks) it falls back to the global training mean.

    Args:
        train: Training rows (used only for the k = 0 fallback).
        seen: The held-out student's first k weeks.

    Returns:
        Constant predict function.
    """
    if seen.empty:
        return fit_global_mean(train, seen)
    return constant_predictor(float(seen[TARGET_REG].mean()))


# --------------------------------------------------------------------------
# Population regression models
# --------------------------------------------------------------------------

def fit_tree_regressor(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population decision tree regressor, depth/leaf size tuned by grouped CV on MAE.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the tuned tree.
    """
    model = tune(DecisionTreeRegressor(random_state=RANDOM_STATE), TREE_GRID,
                 train, TARGET_REG, "neg_mean_absolute_error")
    return sklearn_predictor(model)


def fit_knn_regressor(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population k-NN regressor on standardized features, k tuned by grouped CV on MAE.

    The scaler is part of the pipeline, so it is fit on training data only (and
    refit inside each inner fold).

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the tuned k-NN.
    """
    pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor())])
    model = tune(pipe, KNN_GRID, train, TARGET_REG, "neg_mean_absolute_error")
    return sklearn_predictor(model)


# --------------------------------------------------------------------------
# Classification baseline and models
# --------------------------------------------------------------------------

def fit_majority(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Baseline: predict the most common stress level among training students.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Constant predict function.
    """
    return constant_predictor(train[TARGET_CLF].mode().iloc[0])


def fit_tree_classifier(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population decision tree classifier, tuned by grouped CV on macro-F1.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the tuned tree.
    """
    model = tune(DecisionTreeClassifier(random_state=RANDOM_STATE), TREE_GRID,
                 train, TARGET_CLF, "f1_macro")
    return sklearn_predictor(model)


def fit_knn_classifier(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population k-NN classifier on standardized features, tuned by grouped CV on macro-F1.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the tuned k-NN.
    """
    pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])
    model = tune(pipe, KNN_GRID, train, TARGET_CLF, "f1_macro")
    return sklearn_predictor(model)


def fit_naive_bayes(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population Gaussian Naive Bayes classifier (no hyperparameters to tune).

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the fitted model.
    """
    model = GaussianNB().fit(features(train), train[TARGET_CLF].to_numpy())
    return sklearn_predictor(model)


def population_regression_specs() -> list[ModelSpec]:
    """All regression baselines and population models evaluated in Step 3.

    Returns:
        List of ModelSpec objects.
    """
    return [
        ModelSpec("baseline_global_mean", "regression", fit_global_mean),
        ModelSpec("baseline_week_mean", "regression", fit_week_mean),
        ModelSpec("baseline_running_mean", "regression", fit_running_mean, uses_seen=True),
        ModelSpec("population_tree", "regression", fit_tree_regressor),
        ModelSpec("population_knn", "regression", fit_knn_regressor),
    ]


def population_classification_specs() -> list[ModelSpec]:
    """All classification baselines and population models evaluated in Step 3.

    Returns:
        List of ModelSpec objects.
    """
    return [
        ModelSpec("baseline_majority", "classification", fit_majority),
        ModelSpec("population_tree_clf", "classification", fit_tree_classifier),
        ModelSpec("population_knn_clf", "classification", fit_knn_classifier),
        ModelSpec("population_nb", "classification", fit_naive_bayes),
    ]
