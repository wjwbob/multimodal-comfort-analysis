"""Evaluation utilities for comfort classification experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score


def comfort_label(score: float, low_cutoff: float = 45, high_cutoff: float = 70) -> int:
    """Map a continuous comfort score to low (1), medium (2), or high (3)."""
    if low_cutoff >= high_cutoff:
        raise ValueError("low_cutoff must be smaller than high_cutoff.")
    if score < low_cutoff:
        return 1
    if score <= high_cutoff:
        return 2
    return 3


def classification_summary(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    labels: tuple[int, ...] = (1, 2, 3),
) -> dict[str, float]:
    """Calculate accuracy, macro F1, and per-class F1."""
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.shape != prediction.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and have the same shape.")

    result = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "f1_macro": float(
            f1_score(truth, prediction, labels=list(labels), average="macro", zero_division=0)
        ),
    }
    per_class = f1_score(
        truth, prediction, labels=list(labels), average=None, zero_division=0
    )
    result.update(
        {
            f"f1_class_{label}": float(value)
            for label, value in zip(labels, per_class, strict=True)
        }
    )
    return result


def participant_metrics(
    frame: pd.DataFrame,
    participant_column: str = "Participant_ID",
    truth_column: str = "True_Label",
    prediction_column: str = "Predicted_Label",
) -> pd.DataFrame:
    """Calculate classification metrics independently for each participant."""
    required = {participant_column, truth_column, prediction_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    rows = []
    for participant, group in frame.groupby(participant_column, sort=True):
        row = {participant_column: participant}
        row.update(classification_summary(group[truth_column], group[prediction_column]))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_t_test(first: pd.Series, second: pd.Series) -> dict[str, float]:
    """Run a paired t-test and report Cohen's dz on aligned non-missing values."""
    aligned = pd.concat([first, second], axis=1).dropna()
    if len(aligned) < 2:
        raise ValueError("At least two paired observations are required.")
    difference = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    statistic, p_value = stats.ttest_rel(aligned.iloc[:, 0], aligned.iloc[:, 1])
    standard_deviation = difference.std(ddof=1)
    effect_size = (
        float(difference.mean() / standard_deviation)
        if standard_deviation > 0
        else float("nan")
    )
    return {
        "t": float(statistic),
        "p": float(p_value),
        "degrees_of_freedom": float(len(aligned) - 1),
        "cohens_dz": effect_size,
    }
