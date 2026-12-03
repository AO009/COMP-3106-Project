"""Leave-one-student-out (LOSO) evaluation loop and metrics.

For each student s, the model is trained on all other students and tested on s.
The parameter k is the number of s's earliest weeks (with a stress response)
treated as already seen; test rows are s's remaining weeks. Population models
ignore the seen weeks but are scored on the same test rows, so results for all
models at a given k are directly comparable.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data_utils import STRESS_LEVELS, impute_from_train
from models import ModelSpec, PredictFn

K_VALUES: list[int] = [0, 1, 2, 3, 4, 5]


def split_seen_test(student: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one student's rows into their first k weeks (seen) and the rest (test).

    Args:
        student: Rows of a single student (only weeks with a target).
        k: Number of earliest available weeks treated as seen.

    Returns:
        (seen, test) DataFrames.
    """
    ordered = student.sort_values("week")
    return ordered.iloc[:k], ordered.iloc[k:]


def run_loso(df: pd.DataFrame, spec: ModelSpec, ks: Iterable[int] = K_VALUES) -> pd.DataFrame:
    """Run leave-one-student-out evaluation of one model for several values of k.

    Missing sleep features are imputed with medians of the training students only.
    Models with ``spec.uses_seen == False`` are fit once per held-out student and
    reused for every k (their training data does not depend on k).

    Args:
        df: Modelling table from data_utils.prepare_data().
        spec: The model to evaluate.
        ks: Values of k to evaluate.

    Returns:
        Long table of predictions with columns model, k, uid, week, y_true, y_pred.
    """
    ks = list(ks)
    records: list[pd.DataFrame] = []
    for uid in df["uid"].unique():
        train, student = impute_from_train(df[df["uid"] != uid], df[df["uid"] == uid])
        shared_predict: PredictFn | None = None
        if not spec.uses_seen:
            shared_predict = spec.fit(train, student.iloc[:0])
        for k in ks:
            seen, test = split_seen_test(student, k)
            if test.empty:
                continue
            predict = shared_predict if shared_predict is not None else spec.fit(train, seen)
            records.append(pd.DataFrame({
                "model": spec.name,
                "k": k,
                "uid": uid,
                "week": test["week"].to_numpy(),
                "y_true": test[spec.target].to_numpy(),
                "y_pred": predict(test),
            }))
    return pd.concat(records, ignore_index=True)


def regression_metrics(preds: pd.DataFrame) -> dict[str, float]:
    """Compute pooled MAE, RMSE, Pearson r and per-student-averaged MAE.

    Args:
        preds: Prediction rows (y_true, y_pred, uid) for one model and one k.

    Returns:
        Dict with keys MAE, RMSE, r, per_student_MAE. r is NaN if the
        predictions are constant (e.g. the global-mean baseline).
    """
    y = preds["y_true"].to_numpy(dtype=float)
    p = preds["y_pred"].to_numpy(dtype=float)
    err = p - y
    r = float(pearsonr(y, p)[0]) if np.ptp(p) > 0 else float("nan")
    per_student = (preds.assign(abs_err=np.abs(err)).groupby("uid")["abs_err"].mean())
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "r": r,
        "per_student_MAE": float(per_student.mean()),
    }


def classification_metrics(preds: pd.DataFrame) -> dict[str, float]:
    """Compute pooled accuracy and macro-F1 over the stress levels.

    Args:
        preds: Prediction rows (y_true, y_pred) for one model and one k.

    Returns:
        Dict with keys accuracy, macro_F1.
    """
    y, p = preds["y_true"].astype(str), preds["y_pred"].astype(str)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_F1": float(f1_score(y, p, labels=STRESS_LEVELS, average="macro", zero_division=0)),
    }


def pooled_confusion(preds: pd.DataFrame) -> np.ndarray:
    """Pooled confusion matrix with rows = true level, columns = predicted level.

    Args:
        preds: Prediction rows (y_true, y_pred) for one model and one k.

    Returns:
        3x3 array ordered as STRESS_LEVELS (low, medium, high).
    """
    return confusion_matrix(preds["y_true"].astype(str), preds["y_pred"].astype(str),
                            labels=STRESS_LEVELS)


def summarize(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    """Compute metrics for every (model, k) in a prediction table.

    Args:
        preds: Output of run_loso() (possibly several models concatenated).
        task: "regression" or "classification".

    Returns:
        One row per (model, k) with the task's metrics.
    """
    metric_fn = regression_metrics if task == "regression" else classification_metrics
    rows = [{"model": model, "k": k, **metric_fn(group)}
            for (model, k), group in preds.groupby(["model", "k"], sort=False)]
    return pd.DataFrame(rows)
