"""Metrics implemented directly from their definitions.

Keeping these local (instead of importing a library) makes the report checkable
by hand: every number can be traced to a counting rule in this file.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def _as_vectors(y_true: Sequence[float], y_score: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if y.size != s.size:
        raise ValueError(f"y_true has {y.size} rows but y_score has {s.size}")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("y_true must be binary 0/1")
    return y, s


def _binary_pair(y_true: Sequence[int], y_pred: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(y_pred).reshape(-1)
    if y.size != p.size:
        raise ValueError(f"y_true has {y.size} rows but y_pred has {p.size}")
    if not np.all(np.isin(y, (0, 1))) or not np.all(np.isin(p, (0, 1))):
        raise ValueError("y_true and y_pred must be binary 0/1")
    return y, p


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int]) -> np.ndarray:
    """Rows = actual (0 then 1), columns = predicted (0 then 1)."""
    y, p = _binary_pair(y_true, y_pred)
    matrix = np.zeros((2, 2), dtype=np.int64)
    for actual, predicted in zip(y, p):
        matrix[int(actual), int(predicted)] += 1
    return matrix


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y, p = _binary_pair(y_true, y_pred)
    if y.size == 0:
        raise ValueError("accuracy is undefined for zero rows")
    return float(np.mean(y == p))


def precision(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y, p = _binary_pair(y_true, y_pred)
    predicted_positive = int(np.sum(p == 1))
    if predicted_positive == 0:
        return 0.0
    return float(np.sum((p == 1) & (y == 1)) / predicted_positive)


def recall(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y, p = _binary_pair(y_true, y_pred)
    actual_positive = int(np.sum(y == 1))
    if actual_positive == 0:
        return 0.0
    return float(np.sum((p == 1) & (y == 1)) / actual_positive)


def f1_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return float(2 * p * r / (p + r))


def specificity(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y, p = _binary_pair(y_true, y_pred)
    actual_negative = int(np.sum(y == 0))
    if actual_negative == 0:
        return 0.0
    return float(np.sum((p == 0) & (y == 0)) / actual_negative)


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    return 0.5 * (recall(y_true, y_pred) + specificity(y_true, y_pred))


def _average_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks with ties sharing their mean rank."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    position = 0
    while position < scores.size:
        end = position
        while end + 1 < scores.size and sorted_scores[end + 1] == sorted_scores[position]:
            end += 1
        mean_rank = 0.5 * (position + end) + 1.0
        ranks[order[position : end + 1]] = mean_rank
        position = end + 1
    return ranks


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic.

    Equivalent to the trapezoidal area under the TPR-vs-FPR curve, but computed
    from ranks so it is exact and threshold-free.
    """
    y, s = _as_vectors(y_true, y_score)
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    u = float(np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0)
    return u / (n_pos * n_neg)


def log_loss(y_true: Sequence[int], y_prob: Sequence[float], epsilon: float = 1e-15) -> float:
    y, p = _as_vectors(y_true, y_prob)
    p = np.clip(p, epsilon, 1.0 - epsilon)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    y, p = _as_vectors(y_true, y_prob)
    return float(np.mean((p - y) ** 2))


def classification_metrics(
    y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5
) -> Dict[str, float]:
    """All reported metrics for one split at one decision threshold."""
    y = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = confusion_matrix(y, predictions)
    return {
        "n": int(y.size),
        "positives": int(np.sum(y == 1)),
        "positive_rate": float(np.mean(y)) if y.size else 0.0,
        "threshold": float(threshold),
        "accuracy": accuracy(y, predictions),
        "balanced_accuracy": balanced_accuracy(y, predictions),
        "precision": precision(y, predictions),
        "recall": recall(y, predictions),
        "f1": f1_score(y, predictions),
        "specificity": specificity(y, predictions),
        "roc_auc": roc_auc(y, probabilities),
        "log_loss": log_loss(y, probabilities),
        "brier": brier_score(y, probabilities),
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
    }


def threshold_sweep(
    y_true: Sequence[int], y_prob: Sequence[float], thresholds: Sequence[float] | None = None
) -> list[Dict[str, float]]:
    """Precision/recall/F1 at a grid of thresholds (validation data only)."""
    if thresholds is None:
        thresholds = [round(0.05 * step, 2) for step in range(1, 20)]
    rows = []
    for threshold in thresholds:
        metrics = classification_metrics(y_true, y_prob, threshold)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "accuracy": metrics["accuracy"],
            }
        )
    return rows


def choose_threshold(
    y_true: Sequence[int], y_prob: Sequence[float], default: float = 0.5, grid: Sequence[float] | None = None
) -> Tuple[float, list[Dict[str, float]]]:
    """F1-maximising threshold on validation data; ties go to the default.

    The test split is never used here - that is what keeps the reported test
    number an honest estimate.
    """
    sweep = threshold_sweep(y_true, y_prob, grid)
    best = max(sweep, key=lambda row: (row["f1"], -abs(row["threshold"] - default)))
    return float(best["threshold"]), sweep
