"""Model and baseline builders for weekly stress prediction.

Every model is described by a ModelSpec. Its ``fit(train, seen)`` function receives

* ``train``: rows of the training students (already imputed), and
* ``seen``: the held-out student's first k weeks (empty for k = 0),

and returns a ``predict(rows) -> np.ndarray`` function. Population models ignore
``seen``; personalized models (Step 4) can use it through the same interface.
Hyperparameters are tuned inside ``fit`` with GroupKFold over training students.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_utils import FEATURES, TARGET_CLF, TARGET_REG, features, split_seen_test

RANDOM_STATE: int = 0
N_INNER_FOLDS: int = 5

TREE_GRID: dict[str, list[int]] = {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [5, 10]}
KNN_GRID: dict[str, list[int]] = {"knn__n_neighbors": [5, 10, 15, 25]}
RIDGE_GRID: dict[str, list[float]] = {"ridge__alpha": [0.01, 0.1, 1, 10, 100, 1000]}

# Personalization (Step 4)
# Candidate weights of the held-out student's own weeks. Row blends duplicate rows
# (k-NN), so their weights must be integers; shrinkage accepts any positive weight.
ROW_W_GRID: list[float] = [1, 2, 5, 10, 20, 50]
SHRINKAGE_W_GRID: list[float] = [0.25, 0.5, 1, 2, 5, 10, 20]
RIDGE_ALPHA: float = 1.0
MIN_RIDGE_WEEKS: int = 3  # individual_ridge needs at least this many own weeks
SHRINKAGE_C: float = 1.0  # prior strength of the population prediction in blend_shrinkage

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
        target_col: Optional target column overriding the task default (e.g.
            a discretized sleep level for the Bayesian network).
    """

    name: str
    task: str
    fit: FitFn
    uses_seen: bool = False
    target_col: Optional[str] = None

    @property
    def target(self) -> str:
        """Name of the target column this model predicts."""
        if self.target_col is not None:
            return self.target_col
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

# Tuned population models, keyed by the exact training table. The same training
# students are reused for every k (and every w), so tuning runs once per table.
_POPULATION_CACHE: dict[tuple[str, str], BaseEstimator] = {}


def _table_key(name: str, train: pd.DataFrame) -> tuple[str, str]:
    """Build a cache key from a model name and the content of a training table.

    Args:
        name: Model name.
        train: Training rows.

    Returns:
        (name, content hash) tuple.
    """
    digest = hashlib.sha1(
        pd.util.hash_pandas_object(train[["uid", *FEATURES, TARGET_REG]], index=False)
        .to_numpy().tobytes()
    ).hexdigest()
    return name, digest


def tuned_population_tree(train: pd.DataFrame) -> DecisionTreeRegressor:
    """Decision tree regressor tuned by grouped CV on MAE and fit on ``train`` (cached).

    Args:
        train: Training rows.

    Returns:
        The fitted, tuned tree.
    """
    key = _table_key("tree", train)
    if key not in _POPULATION_CACHE:
        _POPULATION_CACHE[key] = tune(DecisionTreeRegressor(random_state=RANDOM_STATE),
                                      TREE_GRID, train, TARGET_REG, "neg_mean_absolute_error")
    return _POPULATION_CACHE[key]


def tuned_population_knn(train: pd.DataFrame) -> Pipeline:
    """Standardized k-NN regressor tuned by grouped CV on MAE and fit on ``train`` (cached).

    The scaler is part of the pipeline, so it is fit on training data only (and
    refit inside each inner fold).

    Args:
        train: Training rows.

    Returns:
        The fitted, tuned pipeline (scaler + k-NN).
    """
    key = _table_key("knn", train)
    if key not in _POPULATION_CACHE:
        pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor())])
        _POPULATION_CACHE[key] = tune(pipe, KNN_GRID, train, TARGET_REG,
                                      "neg_mean_absolute_error")
    return _POPULATION_CACHE[key]


def tuned_population_ridge(train: pd.DataFrame) -> Pipeline:
    """Standardized ridge regression, alpha tuned by grouped CV on MAE, fit on ``train`` (cached).

    Unlike k-NN and the tree, a linear model extrapolates: stress keeps changing
    by the same amount per extra deadline or hour of sleep beyond the range of
    the training data, which the what-if presets rely on.

    Args:
        train: Training rows.

    Returns:
        The fitted, tuned pipeline (scaler + ridge).
    """
    key = _table_key("ridge", train)
    if key not in _POPULATION_CACHE:
        pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
        _POPULATION_CACHE[key] = tune(pipe, RIDGE_GRID, train, TARGET_REG,
                                      "neg_mean_absolute_error")
    return _POPULATION_CACHE[key]


def ridge_coefficients(model: Pipeline) -> pd.Series:
    """Ridge coefficients in original units (stress change per one unit of each feature).

    The pipeline standardizes features, so a coefficient b on the standardized
    scale corresponds to b / sd per original unit.

    Args:
        model: Fitted scaler + ridge pipeline.

    Returns:
        Series feature -> coefficient, plus "intercept" (stress at all features = 0).
    """
    scaler, ridge = model.named_steps["scale"], model.named_steps["ridge"]
    coef = ridge.coef_ / scaler.scale_
    intercept = ridge.intercept_ - float(np.sum(coef * scaler.mean_))
    return pd.Series([*coef, intercept], index=[*FEATURES, "intercept"])


def centre_within_students(rows: pd.DataFrame) -> pd.DataFrame:
    """Subtract each student's own means from their features and stress.

    Args:
        rows: Rows of one or more students (uid, FEATURES, TARGET_REG; imputed).

    Returns:
        Copy in which FEATURES and TARGET_REG are within-student deviations.
    """
    cols = [*FEATURES, TARGET_REG]
    out = rows.copy()
    out[cols] = rows[cols] - rows.groupby("uid")[cols].transform("mean")
    return out


@dataclass(frozen=True)
class WithinStudentModel:
    """Population model with shared within-student ("fixed effects") slopes.

        pop_pred(x) = grand_mean_y + slopes . (x - grand_mean_x)

    The slopes say how a student's stress moves when THEIR OWN deadlines,
    sleep or week change; the grand means put an unseen student at the
    average level. The student's own level is left to the TD offset.

    Attributes:
        slopes: Stress change per unit of each feature (original units).
        grand_mean_x: Mean of each feature over the training rows.
        grand_mean_y: Mean stress over the training rows.
        alpha: Ridge penalty chosen by grouped CV.
        n_rows: Number of training rows.
    """

    slopes: np.ndarray
    grand_mean_x: np.ndarray
    grand_mean_y: float
    alpha: float
    n_rows: int

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict stress for a feature matrix (columns in FEATURES order).

        Args:
            x: Array of shape (n_rows, len(FEATURES)).

        Returns:
            Predicted stress per row.
        """
        return self.grand_mean_y + (np.asarray(x, dtype=float) - self.grand_mean_x) @ self.slopes

    def coefficients(self) -> pd.Series:
        """Slopes in original units, indexed by feature."""
        return pd.Series(self.slopes, index=FEATURES)


def tuned_population_within(train: pd.DataFrame) -> WithinStudentModel:
    """Within-student ridge: shared slopes fit on student-centred data (cached).

    Why: the load effect only exists WITHIN students. Across all student-weeks,
    deadlines and stress are unrelated (r = -0.03), because students with many
    deadlines are not more stressed on average; but within a student, a week
    with more deadlines than usual is a more stressful week (r = +0.24,
    p < 0.001, on the 34 filtered students). A population model fit on raw rows
    (k-NN, ridge) therefore learns a flat or negative deadline effect.
    Centring each training student's features and stress by their own means
    removes the between-student differences, so ridge learns only the
    within-student slopes. No intercept is fit: centred data has mean 0.

    Only the training students are centred (each by their own means); the
    held-out student's means are never used. Their level comes from the
    training grand mean (k = 0) plus, in td_offset_within, the TD offset.

    The ridge penalty alpha is tuned by GroupKFold over training students on
    the centred data (MAE of within-student deviations). Features are scaled
    (not centred again) inside the pipeline; slopes are converted back to
    original units.

    Args:
        train: Training rows (imputed).

    Returns:
        The fitted WithinStudentModel.
    """
    key = _table_key("within", train)
    if key not in _POPULATION_CACHE:
        centred = centre_within_students(train)
        pipe = Pipeline([("scale", StandardScaler(with_mean=False)),
                         ("ridge", Ridge(fit_intercept=False))])
        best = tune(pipe, RIDGE_GRID, centred, TARGET_REG, "neg_mean_absolute_error")
        slopes = best.named_steps["ridge"].coef_ / best.named_steps["scale"].scale_
        _POPULATION_CACHE[key] = WithinStudentModel(
            slopes=slopes, grand_mean_x=features(train).mean(axis=0),
            grand_mean_y=float(train[TARGET_REG].mean()),
            alpha=float(best.named_steps["ridge"].alpha), n_rows=len(train))
    return _POPULATION_CACHE[key]


def fit_within_regressor(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Within-student population model with offset 0: grand mean + shared slopes.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function.
    """
    model = tuned_population_within(train)
    return lambda rows: model.predict(features(rows))


def fit_tree_regressor(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population decision tree regressor, depth/leaf size tuned by grouped CV on MAE.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the tuned tree.
    """
    return sklearn_predictor(tuned_population_tree(train))


def fit_ridge_regressor(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population ridge regression on standardized features, alpha tuned by grouped CV on MAE.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the tuned ridge model.
    """
    return sklearn_predictor(tuned_population_ridge(train))


def fit_knn_regressor(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Population k-NN regressor on standardized features, k tuned by grouped CV on MAE.

    Args:
        train: Training rows.
        seen: Ignored.

    Returns:
        Predict function of the tuned k-NN.
    """
    return sklearn_predictor(tuned_population_knn(train))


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
        ModelSpec("population_ridge", "regression", fit_ridge_regressor),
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


# --------------------------------------------------------------------------
# Step 4: individual models (held-out student's own seen weeks only)
# --------------------------------------------------------------------------

def fit_individual_ridge(train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
    """Ridge regression (alpha = RIDGE_ALPHA) trained only on the student's seen weeks.

    Features are standardized on the seen weeks (ridge's penalty is scale-
    dependent). With fewer than MIN_RIDGE_WEEKS seen weeks it falls back to the
    student's running mean (and to the global training mean for k = 0).

    Args:
        train: Training rows (used only by the k = 0 fallback).
        seen: The held-out student's first k weeks.

    Returns:
        Predict function.
    """
    if len(seen) < MIN_RIDGE_WEEKS:
        return fit_running_mean(train, seen)
    model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=RIDGE_ALPHA))])
    model.fit(features(seen), seen[TARGET_REG].to_numpy())
    return sklearn_predictor(model)


# --------------------------------------------------------------------------
# Step 4: weighted blends (population data + the student's seen weeks)
# --------------------------------------------------------------------------

def personalize_rows_knn(pop: Pipeline, train: pd.DataFrame, seen: pd.DataFrame,
                         w: float) -> PredictFn:
    """k-NN trained on all training students plus the student's seen rows weighted w times.

    KNeighborsRegressor has no ``sample_weight``, so weighting is implemented by
    duplicating each of the student's k seen rows ``w`` times (w must be an
    integer). Duplicates make the student's own weeks more likely to be among the
    nearest neighbours and give them w votes each in the neighbour average. The
    number of neighbours comes from the population tuning (``pop``); the scaler
    is refit on the combined rows.

    Args:
        pop: Tuned population k-NN pipeline (fit on ``train``).
        train: Training rows (other students).
        seen: The held-out student's first k weeks.
        w: Weight of each seen row = number of copies (positive integer).

    Returns:
        Predict function; equals the population k-NN when ``seen`` is empty.
    """
    if w != int(w) or w < 1:
        raise ValueError(f"blend_rows_knn needs a positive integer weight, got w={w}")
    if seen.empty:
        return sklearn_predictor(pop)
    combined = pd.concat([train, *([seen] * int(w))], ignore_index=True)
    model = clone(pop).fit(features(combined), combined[TARGET_REG].to_numpy())
    return sklearn_predictor(model)


def personalize_rows_tree(pop: DecisionTreeRegressor, train: pd.DataFrame,
                          seen: pd.DataFrame, w: float) -> PredictFn:
    """Decision tree trained on training students plus the student's seen rows with sample_weight w.

    Depth and leaf size come from the population tuning (``pop``). Note that
    ``min_samples_leaf`` counts rows, not weight, so a leaf can still be made
    of a few heavily weighted rows.

    Args:
        pop: Tuned population tree (fit on ``train``).
        train: Training rows (other students).
        seen: The held-out student's first k weeks.
        w: Weight of each seen row (training rows have weight 1).

    Returns:
        Predict function; equals the population tree when ``seen`` is empty.
    """
    if seen.empty:
        return sklearn_predictor(pop)
    combined = pd.concat([train, seen], ignore_index=True)
    weights = np.r_[np.ones(len(train)), np.full(len(seen), float(w))]
    model = clone(pop).fit(features(combined), combined[TARGET_REG].to_numpy(),
                           sample_weight=weights)
    return sklearn_predictor(model)


def personalize_shrinkage(pop: Pipeline, train: pd.DataFrame, seen: pd.DataFrame,
                          w: float) -> PredictFn:
    """Shrink the population k-NN prediction towards the student's own mean.

        pred = (c * pop_pred + w * k * personal_mean) / (c + w * k),   c = SHRINKAGE_C

    This is a precision-weighted average of two estimates: the population
    prediction counts as ``c`` pseudo-observations and each of the student's k
    seen weeks counts as ``w`` observations. With k = 0 it is exactly the
    population model; as k grows, trust shifts towards the personal mean, and
    faster for larger w (the personal share is w*k / (c + w*k), e.g. 0.75 for
    w = 1, k = 3 and 0.98 for w = 20, k = 3). Unlike the personal mean alone it
    keeps the population model's week-to-week variation (scaled by c / (c + w*k)).

    Args:
        pop: Tuned population k-NN pipeline (fit on ``train``).
        train: Training rows (unused beyond ``pop``; kept for a uniform interface).
        seen: The held-out student's first k weeks.
        w: Weight of each seen week relative to the population prior.

    Returns:
        Predict function.
    """
    k = len(seen)
    if k == 0:
        return sklearn_predictor(pop)
    personal_mean = float(seen[TARGET_REG].mean())
    c = SHRINKAGE_C
    return lambda rows: (c * pop.predict(features(rows)) + w * k * personal_mean) / (c + w * k)


@dataclass(frozen=True)
class Blend:
    """A weighted blend of a population model and the held-out student's seen weeks.

    Attributes:
        name: Base name used in result tables.
        population: Function returning the tuned population model for a training table.
        personalize: Function (pop, train, seen, w) -> predict function.
        w_grid: Candidate values of the blend parameter w (for TD models: alpha).
        k0_is_population: True if, with no seen weeks, every w gives the plain
            population model (so nothing needs tuning at k = 0).
    """

    name: str
    population: Callable[[pd.DataFrame], BaseEstimator]
    personalize: Callable[[BaseEstimator, pd.DataFrame, pd.DataFrame, float], PredictFn]
    w_grid: list[float]
    k0_is_population: bool = True

    def fit(self, train: pd.DataFrame, seen: pd.DataFrame, w: float) -> PredictFn:
        """Fit the blend with a fixed weight w.

        Args:
            train: Training rows.
            seen: The held-out student's first k weeks.
            w: Weight of the student's seen weeks.

        Returns:
            Predict function.
        """
        return self.personalize(self.population(train), train, seen, w)

    def fixed(self, w: float) -> FitFn:
        """Return a ModelSpec-compatible fit function with w fixed.

        Args:
            w: Weight of the student's seen weeks.

        Returns:
            Function (train, seen) -> predict function.
        """
        return lambda train, seen: self.fit(train, seen, w)


BLENDS: list[Blend] = [
    Blend("blend_rows_knn", tuned_population_knn, personalize_rows_knn, ROW_W_GRID),
    Blend("blend_rows_tree", tuned_population_tree, personalize_rows_tree, ROW_W_GRID),
    Blend("blend_shrinkage", tuned_population_knn, personalize_shrinkage, SHRINKAGE_W_GRID),
]


@dataclass
class TunedBlend:
    """A blend whose weight w is chosen inside each LOSO round, without the held-out student.

    For a given k, the training students are split with GroupKFold
    (N_INNER_FOLDS folds). Each inner validation student is treated exactly like
    the outer held-out student: their first k weeks are "seen" (or, with
    ``split``/``split_arg`` set, whatever split the outer loop uses), the blend is fit
    on the inner training students plus those weeks, and their remaining weeks
    are predicted. The w with the lowest pooled inner MAE is then used to fit the
    blend on all training students plus the outer student's seen weeks. Only
    ``train`` is used for the choice; the outer ``seen`` rows are not.

    Attributes:
        blend: The blend to tune.
        split: Function (student rows, split_arg) -> (seen, test) used for the
            inner simulation. Default: first k available weeks.
        split_arg: Fixed argument for ``split``; if None, the number of outer
            seen weeks k is used.
        choices: Log of (k, chosen w), one entry per tuned call.
    """

    blend: Blend
    split: Callable[[pd.DataFrame, int], tuple[pd.DataFrame, pd.DataFrame]] = split_seen_test
    split_arg: Optional[int] = None
    choices: list[tuple[int, float]] = field(default_factory=list)

    @property
    def w_grid(self) -> list[float]:
        """Candidate weights, taken from the blend."""
        return self.blend.w_grid

    def select_w(self, train: pd.DataFrame, k: int) -> float:
        """Choose w by simulating the outer split on inner folds of ``train``.

        Args:
            train: Training rows (other students only).
            k: Number of seen weeks of the outer held-out student (used as the
                split argument unless ``split_arg`` is set).

        Returns:
            The weight with the lowest pooled inner MAE (ties -> smallest w).
        """
        abs_errors: dict[float, list[np.ndarray]] = {w: [] for w in self.w_grid}
        folds = GroupKFold(n_splits=N_INNER_FOLDS).split(train, groups=train["uid"])
        for inner_idx, val_idx in folds:
            inner_train = train.iloc[inner_idx]
            pop = self.blend.population(inner_train)
            for _, student in train.iloc[val_idx].groupby("uid"):
                seen, test = self.split(student, k if self.split_arg is None else self.split_arg)
                if test.empty:
                    continue
                y = test[TARGET_REG].to_numpy()
                for w in self.w_grid:
                    pred = self.blend.personalize(pop, inner_train, seen, w)(test)
                    abs_errors[w].append(np.abs(pred - y))
        inner_mae = {w: float(np.concatenate(errs).mean()) for w, errs in abs_errors.items()}
        return min(self.w_grid, key=lambda w: inner_mae[w])

    def __call__(self, train: pd.DataFrame, seen: pd.DataFrame) -> PredictFn:
        """Fit the blend with w tuned on the training students (ModelSpec fit interface).

        Args:
            train: Training rows (other students).
            seen: The held-out student's first k weeks.

        Returns:
            Predict function. For k = 0, if every w gives the population model,
            no tuning is done.
        """
        k = len(seen)
        if k == 0 and self.blend.k0_is_population:
            return self.blend.fit(train, seen, self.w_grid[0])
        w = self.select_w(train, k)
        self.choices.append((k, w))
        return self.blend.fit(train, seen, w)


# --------------------------------------------------------------------------
# Step 5: TD-style personal offset on top of the population k-NN
# --------------------------------------------------------------------------

ALPHA_GRID: list[float] = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]  # TD learning rates


def population_residuals(pop: BaseEstimator, rows: pd.DataFrame) -> np.ndarray:
    """Residuals actual - population prediction for a student's rows, in week order.

    Args:
        pop: Population model fit without this student.
        rows: The student's rows (with the target).

    Returns:
        Array of residuals ordered by week.
    """
    ordered = rows.sort_values("week")
    return ordered[TARGET_REG].to_numpy(dtype=float) - pop.predict(features(ordered))


def td_offset(residuals: np.ndarray, alpha: float, start: float = 0.0) -> float:
    """Learn a personal offset from residuals with the TD / exponential-moving-average rule.

        offset <- offset + alpha * (residual_t - offset),   starting at offset = 0

    This is the TD(0) value update from the reinforcement learning lecture,
    V <- V + alpha * (target - V), where the "value" being learned is the
    student's typical deviation from the population model and each week's
    residual is the target. alpha is the learning rate: alpha = 1 keeps only the
    latest residual, small alpha averages over many weeks. Because it starts at 0,
    after k weeks the offset is sum_i alpha * (1 - alpha)^(k - i) * residual_i,
    whose weights sum to 1 - (1 - alpha)^k < 1: the offset is shrunk towards
    0 (= trust the population) when few weeks are known, and recent weeks count most.

    Args:
        residuals: Residuals in time order.
        alpha: Learning rate in (0, 1].
        start: Initial offset.

    Returns:
        The final offset.
    """
    offset = start
    for residual in residuals:
        offset += alpha * (residual - offset)
    return float(offset)


def personalize_td_offset(pop: Pipeline, train: pd.DataFrame, seen: pd.DataFrame,
                          alpha: float) -> PredictFn:
    """Population k-NN plus a TD-learned offset from the seen weeks, frozen for the test weeks.

        pred_t = pop_pred_t + offset,   offset = td_offset(residuals of seen weeks, alpha)

    With k = 0 the offset is 0, so this is exactly the population model.

    Works with any fitted population model (k-NN for td_offset, ridge for
    td_offset_ridge, within-student slopes for td_offset_within).

    Args:
        pop: Tuned population model (fit without this student).
        train: Training rows (unused beyond ``pop``; kept for a uniform interface).
        seen: The held-out student's first k weeks.
        alpha: TD learning rate.

    Returns:
        Predict function.
    """
    offset = td_offset(population_residuals(pop, seen), alpha) if len(seen) else 0.0
    return lambda rows: pop.predict(features(rows)) + offset


def personalize_td_online(pop: Pipeline, train: pd.DataFrame, seen: pd.DataFrame,
                          alpha: float) -> PredictFn:
    """One-step-ahead TD offset that keeps learning through the test weeks.

    DIFFERENT SETTING from the frozen models: the offset is learned from the
    seen weeks and then updated after every test week, so week t is predicted
    with pop_pred_t + offset learned from all of the student's weeks before t.
    The returned predict function therefore reads the actual stress of the
    rows it predicts (only to update after each prediction, never for the
    prediction itself). Its errors are not directly comparable to models whose
    knowledge is frozen after k weeks.

    Args:
        pop: Tuned population k-NN pipeline (fit without this student).
        train: Training rows (unused beyond ``pop``).
        seen: The held-out student's first k weeks.
        alpha: TD learning rate.

    Returns:
        Predict function over a student's later weeks (any row order).
    """
    start = td_offset(population_residuals(pop, seen), alpha) if len(seen) else 0.0

    def predict(rows: pd.DataFrame) -> np.ndarray:
        base = pop.predict(features(rows))
        actual = rows[TARGET_REG].to_numpy(dtype=float)
        preds = np.empty(len(rows))
        offset = start
        for i in np.argsort(rows["week"].to_numpy(), kind="stable"):
            preds[i] = base[i] + offset  # predict before seeing week i's stress
            offset += alpha * ((actual[i] - base[i]) - offset)
        return preds

    return predict


TD_OFFSET = Blend("td_offset", tuned_population_knn, personalize_td_offset, ALPHA_GRID)
TD_OFFSET_RIDGE = Blend("td_offset_ridge", tuned_population_ridge, personalize_td_offset,
                        ALPHA_GRID)
TD_OFFSET_WITHIN = Blend("td_offset_within", tuned_population_within, personalize_td_offset,
                         ALPHA_GRID)
TD_ONLINE = Blend("td_offset_online", tuned_population_knn, personalize_td_online, ALPHA_GRID,
                  k0_is_population=False)
