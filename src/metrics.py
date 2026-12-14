"""Classification metrics shared by individual and ensemble evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def _f(x: float) -> float:
    return float(x)


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute overall, macro/weighted, and per-class classification metrics."""

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true_arr.shape}, y_pred={y_pred_arr.shape}")
    if labels is None:
        labels = sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))
    labels = [int(x) for x in labels]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average=None,
        zero_division=0,
    )
    per_class = []
    for idx, cls in enumerate(labels):
        mask = y_true_arr == cls
        per_class.append(
            {
                "class": int(cls),
                "support": int(support[idx]),
                "precision": _f(precision[idx]),
                "recall": _f(recall[idx]),
                "f1": _f(f1[idx]),
                "correct": int(np.sum((y_true_arr == cls) & (y_pred_arr == cls))),
                "errors": int(np.sum((y_true_arr == cls) & (y_pred_arr != cls))),
            }
        )

    return {
        "n_samples": int(y_true_arr.shape[0]),
        "labels": labels,
        "accuracy": _f(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": _f(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "precision_macro": _f(precision_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "recall_macro": _f(recall_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "f1_macro": _f(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "precision_weighted": _f(precision_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)),
        "recall_weighted": _f(recall_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)),
        "f1_weighted": _f(f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist(),
    }


def metrics_summary_row(name: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model": name,
        "n_samples": metrics["n_samples"],
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_weighted": metrics["f1_weighted"],
    }


def per_class_dataframe_rows(name: str, metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"model": name, **row} for row in metrics["per_class"]]
