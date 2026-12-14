"""Hard and soft voting ensembles for aligned base predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from config.config import PhaseConfig
from src.metrics import compute_metrics, metrics_summary_row
from src.prediction_alignment import AlignedPredictions


def _weights_for(models: Sequence[str], weights: Mapping[str, float] | None) -> np.ndarray:
    if weights is None:
        return np.ones(len(models), dtype=np.float64)
    missing = [m for m in models if m not in weights]
    if missing:
        raise ValueError(f"Missing ensemble weights for: {missing}")
    w = np.asarray([float(weights[m]) for m in models], dtype=np.float64)
    if np.isnan(w).any() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Ensemble weights must be non-negative and have positive sum")
    return w


def hard_vote(
    aligned: AlignedPredictions,
    weights: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Weighted hard voting.

    Ties are resolved deterministically by the canonical class order (lowest
    class index wins). The returned frame exposes per-class vote shares and
    agreement so the decision rule is auditable.
    """

    if len(aligned.models) < 2:
        raise ValueError("Hard voting requires at least two models")
    classes = aligned.class_labels
    class_pos = {cls: i for i, cls in enumerate(classes)}
    w = _weights_for(aligned.models, weights)
    n = len(aligned.y_true)
    votes = np.zeros((n, len(classes)), dtype=np.float64)
    for j, model in enumerate(aligned.models):
        for i, pred in enumerate(aligned.predictions[model]):
            votes[i, class_pos[int(pred)]] += w[j]
    pred_idx = np.argmax(votes, axis=1)
    y_pred = np.asarray([classes[i] for i in pred_idx], dtype=np.int64)
    total_weight = w.sum()
    agreement = votes.max(axis=1) / total_weight

    data = {
        "sample_id": aligned.sample_ids,
        "true_label": aligned.y_true,
        "prediction": y_pred,
        "agreement": agreement,
    }
    for cls in classes:
        data[f"votes_class_{cls}"] = votes[:, class_pos[cls]] / total_weight
    detail = pd.DataFrame(data)
    return y_pred, detail


def soft_vote(
    aligned: AlignedPredictions,
    weights: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Weighted average of validated class-probability matrices."""

    if len(aligned.models) < 2:
        raise ValueError("Soft voting requires at least two models")
    missing_probs = [m for m in aligned.models if aligned.probabilities.get(m) is None]
    if missing_probs:
        raise ValueError(
            "Soft voting requires probability outputs for every model. Missing probabilities for: "
            + ", ".join(missing_probs)
        )
    classes = aligned.class_labels
    w = _weights_for(aligned.models, weights)
    n = len(aligned.y_true)
    avg = np.zeros((n, len(classes)), dtype=np.float64)
    for j, model in enumerate(aligned.models):
        probs = aligned.probabilities[model]
        if probs is None or probs.shape != (n, len(classes)):
            raise ValueError(f"Invalid probability matrix for {model}: shape={None if probs is None else probs.shape}")
        avg += w[j] * probs
    avg /= w.sum()
    pred_idx = np.argmax(avg, axis=1)
    y_pred = np.asarray([classes[i] for i in pred_idx], dtype=np.int64)
    sorted_probs = np.sort(avg, axis=1)
    confidence = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - (sorted_probs[:, -2] if avg.shape[1] > 1 else 0.0)

    data = {
        "sample_id": aligned.sample_ids,
        "true_label": aligned.y_true,
        "prediction": y_pred,
        "confidence": confidence,
        "probability_margin": margin,
    }
    for j, cls in enumerate(classes):
        data[f"prob_{cls}"] = avg[:, j]
    detail = pd.DataFrame(data)
    return y_pred, detail


def _evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray, class_labels: Sequence[int]) -> dict:
    return {"model": name, "metrics": compute_metrics(y_true, y_pred, labels=list(class_labels))}


def run_voting_ensemble(
    aligned: AlignedPredictions,
    cfg: PhaseConfig,
    output_dir: str | Path,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {"models": aligned.models, "missing_models": aligned.missing_models, "outputs": {}}

    if len(aligned.models) < 2:
        raise ValueError("Voting ensemble requires at least two aligned base models")

    weights = cfg.ensemble_weights
    y_hard, hard_detail = hard_vote(aligned, weights=weights)
    hard_eval = _evaluate("hard_voting", aligned.y_true, y_hard, aligned.class_labels)
    hard_detail.to_csv(out / "voting_hard_predictions.csv", index=False, float_format="%.8f")
    (out / "voting_hard_metrics.json").write_text(json.dumps(hard_eval["metrics"], indent=2), encoding="utf-8")
    results["outputs"]["hard_voting"] = {
        "predictions": str(out / "voting_hard_predictions.csv"),
        "metrics": str(out / "voting_hard_metrics.json"),
        "accuracy": hard_eval["metrics"]["accuracy"],
        "f1_macro": hard_eval["metrics"]["f1_macro"],
    }

    soft_status = "disabled"
    if cfg.enable_soft_voting:
        try:
            y_soft, soft_detail = soft_vote(aligned, weights=weights)
            soft_eval = _evaluate("soft_voting", aligned.y_true, y_soft, aligned.class_labels)
            soft_detail.to_csv(out / "voting_soft_predictions.csv", index=False, float_format="%.8f")
            (out / "voting_soft_metrics.json").write_text(json.dumps(soft_eval["metrics"], indent=2), encoding="utf-8")
            results["outputs"]["soft_voting"] = {
                "predictions": str(out / "voting_soft_predictions.csv"),
                "metrics": str(out / "voting_soft_metrics.json"),
                "accuracy": soft_eval["metrics"]["accuracy"],
                "f1_macro": soft_eval["metrics"]["f1_macro"],
            }
            soft_status = "completed"
        except ValueError as exc:
            soft_status = f"skipped: {exc}"
            (out / "voting_soft_status.txt").write_text(soft_status, encoding="utf-8")
    results["soft_voting_status"] = soft_status

    summary = pd.DataFrame(
        [
            metrics_summary_row("hard_voting", hard_eval["metrics"]),
            *([metrics_summary_row("soft_voting", soft_eval["metrics"])] if "soft_voting" in results["outputs"] else []),
        ]
    )
    summary.to_csv(out / "voting_metrics_summary.csv", index=False, float_format="%.8f")
    methodology = {
        "method": "weighted voting",
        "models": aligned.models,
        "weights": weights,
        "tie_break": "canonical class order (lowest class index)",
        "soft_voting_status": soft_status,
        "note": "Soft voting is executed only when every selected model provides validated class probabilities.",
    }
    (out / "voting_methodology.json").write_text(json.dumps(methodology, indent=2), encoding="utf-8")
    results["summary"] = summary
    return results
