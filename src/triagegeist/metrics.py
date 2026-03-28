from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    urgent_cutoff: int = 2,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    urgent_mask = y_true <= urgent_cutoff
    predicted_urgent_mask = y_pred <= urgent_cutoff
    return {
        "quadratic_weighted_kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        "linear_weighted_kappa": cohen_kappa_score(y_true, y_pred, weights="linear"),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "accuracy": accuracy_score(y_true, y_pred),
        "adjacent_accuracy": np.mean(np.abs(y_pred - y_true) <= 1),
        "urgent_recall": np.mean(y_pred[urgent_mask] <= urgent_cutoff),
        "urgent_precision": (
            np.mean(y_true[predicted_urgent_mask] <= urgent_cutoff)
            if predicted_urgent_mask.any()
            else 0.0
        ),
        "undertriage_rate": np.mean(y_pred > y_true),
        "overtriage_rate": np.mean(y_pred < y_true),
        "mean_absolute_error": np.mean(np.abs(y_pred - y_true)),
    }


def compute_group_metrics(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_columns: Iterable[str],
    min_group_size: int = 100,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in group_columns:
        if column not in frame.columns:
            continue
        for group_value, group_frame in frame.groupby(column):
            if len(group_frame) < min_group_size:
                continue
            metrics = compute_classification_metrics(
                y_true=group_frame["_y_true"].to_numpy(),
                y_pred=group_frame["_y_pred"].to_numpy(),
            )
            rows.append(
                {
                    "group_column": column,
                    "group_value": group_value,
                    "n_rows": len(group_frame),
                    **metrics,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "group_column",
                "group_value",
                "n_rows",
                "quadratic_weighted_kappa",
                "linear_weighted_kappa",
                "macro_f1",
                "weighted_f1",
                "accuracy",
                "adjacent_accuracy",
                "urgent_recall",
                "urgent_precision",
                "undertriage_rate",
                "overtriage_rate",
                "mean_absolute_error",
            ]
        )
    return pd.DataFrame(rows).sort_values(["group_column", "quadratic_weighted_kappa"], ascending=[True, False])


def optimize_ordinal_thresholds(probabilities: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    expected_value = _expected_value(probabilities)

    def objective(thresholds: np.ndarray) -> float:
        ordered = np.sort(thresholds)
        predictions = np.digitize(expected_value, ordered) + 1
        return -cohen_kappa_score(y_true, predictions, weights="quadratic")

    initial = np.array([1.5, 2.5, 3.5, 4.5])
    result = minimize(objective, initial, method="Nelder-Mead", options={"maxiter": 5000})
    return np.sort(result.x)


def apply_ordinal_thresholds(probabilities: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    expected_value = _expected_value(probabilities)
    return np.digitize(expected_value, np.sort(thresholds)) + 1


def _expected_value(probabilities: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        safe_probabilities = np.asarray(probabilities, dtype=float)
        safe_probabilities = np.nan_to_num(safe_probabilities, nan=0.0, posinf=1.0, neginf=0.0)
        safe_probabilities = np.clip(safe_probabilities, 0.0, 1.0)
        row_sums = safe_probabilities.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        safe_probabilities = safe_probabilities / row_sums
        return safe_probabilities @ np.arange(1, safe_probabilities.shape[1] + 1)
