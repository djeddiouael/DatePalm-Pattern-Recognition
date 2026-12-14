"""Alignment helpers for sample-level model predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.data_loader import LoadedPrediction


@dataclass
class AlignedPredictions:
    sample_ids: np.ndarray
    y_true: np.ndarray
    models: list[str]
    predictions: dict[str, np.ndarray]
    probabilities: dict[str, np.ndarray | None]
    frames: dict[str, pd.DataFrame]
    missing_models: list[str] = field(default_factory=list)
    class_labels: list[int] = field(default_factory=list)

    def prediction_matrix(self) -> np.ndarray:
        return np.column_stack([self.predictions[m] for m in self.models])

    def to_frame(self) -> pd.DataFrame:
        data = {
            "sample_id": self.sample_ids,
            "true_label": self.y_true,
        }
        for model in self.models:
            data[f"{model}__prediction"] = self.predictions[model]
        for model in self.models:
            probs = self.probabilities.get(model)
            if probs is not None:
                for j, cls in enumerate(self.class_labels):
                    data[f"{model}__prob_{cls}"] = probs[:, j]
        return pd.DataFrame(data)


def align_loaded_predictions(
    loaded: Mapping[str, LoadedPrediction],
    *,
    requested_models: Sequence[str] | None = None,
    expected_sample_ids: Sequence[str] | None = None,
    expected_labels: np.ndarray | None = None,
    class_labels: Sequence[int] | None = None,
) -> AlignedPredictions:
    """Align prediction frames by sample_id without reordering labels.

    All selected models must cover exactly the same sample identifiers. If a
    requested model is absent it is reported in ``missing_models``; callers
    decide whether a partial ensemble is acceptable.
    """

    available = {name: pred for name, pred in loaded.items() if name in set(requested_models or loaded.keys())}
    if requested_models is not None:
        missing = [m for m in requested_models if m not in available]
    else:
        missing = []
    if not available:
        raise ValueError("No prediction inputs are available for alignment")

    first_name = next(iter(available))
    first = available[first_name].frame
    sample_ids = first["sample_id"].astype(str).to_numpy()
    y_true = first["true_label"].to_numpy(dtype=np.int64)

    if expected_sample_ids is not None:
        expected = np.asarray([str(x) for x in expected_sample_ids])
        if len(expected) != len(sample_ids) or not np.array_equal(expected, sample_ids):
            raise ValueError("Prediction sample order does not match the official split order")
    if expected_labels is not None:
        expected_y = np.asarray(expected_labels, dtype=np.int64)
        if not np.array_equal(expected_y, y_true):
            raise ValueError("Prediction true_label column does not match official labels")

    predictions: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray | None] = {}
    frames: dict[str, pd.DataFrame] = {}
    observed = set(y_true.tolist())
    for pred in available.values():
        observed.update(int(x) for x in pred.frame["prediction"].tolist())
        for col in pred.frame.columns:
            if str(col).startswith("prob_"):
                observed.add(int(str(col).split("_", 1)[1]))
    if class_labels is not None:
        classes = sorted(set(int(x) for x in class_labels))
    else:
        classes = sorted(observed)

    for name, pred in available.items():
        frame = pred.frame.copy()
        frames[name] = frame
        if not np.array_equal(frame["sample_id"].astype(str).to_numpy(), sample_ids):
            # The loader normally guarantees order, but verify again here.
            if set(frame["sample_id"].astype(str)) != set(sample_ids):
                raise ValueError(f"{name}: sample_id set differs from other models")
            order = frame["sample_id"].astype(str).map({sid: i for i, sid in enumerate(sample_ids)})
            if order.isna().any():
                raise ValueError(f"{name}: unmapped sample_id values")
            frame = frame.iloc[order.to_numpy()]
            frames[name] = frame
        if not np.array_equal(frame["true_label"].to_numpy(dtype=np.int64), y_true):
            raise ValueError(f"{name}: true labels differ from reference predictions")
        predictions[name] = frame["prediction"].to_numpy(dtype=np.int64)

        prob_cols = sorted([c for c in frame.columns if str(c).startswith("prob_")])
        if prob_cols:
            prob_indices = sorted(int(str(c).split("_", 1)[1]) for c in prob_cols)
            if prob_indices != classes:
                # Reindex probability columns if needed.
                probs = np.zeros((len(frame), len(classes)), dtype=np.float64)
                for col in prob_cols:
                    idx = int(str(col).split("_", 1)[1])
                    if idx in classes:
                        probs[:, classes.index(idx)] = frame[col].to_numpy(dtype=np.float64)
                probabilities[name] = probs
            else:
                probabilities[name] = frame[prob_cols].to_numpy(dtype=np.float64)
        else:
            probabilities[name] = None

    return AlignedPredictions(
        sample_ids=np.asarray(sample_ids, dtype=object),
        y_true=y_true,
        models=list(available.keys()),
        predictions=predictions,
        probabilities=probabilities,
        frames=frames,
        missing_models=missing,
        class_labels=classes,
    )


def require_models(aligned: AlignedPredictions, cfg_models: Sequence[str], allow_partial: bool = True) -> AlignedPredictions:
    if set(aligned.models) >= set(cfg_models):
        return aligned
    if allow_partial and len(aligned.models) >= 2:
        return aligned
    missing = [m for m in cfg_models if m not in aligned.models]
    raise ValueError(
        "Not enough aligned base models for ensembling. Missing: "
        + ", ".join(missing)
        + f"; available={aligned.models}"
    )
