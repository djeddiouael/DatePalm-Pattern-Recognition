"""Leakage-safe stacking ensemble using externally supplied OOF predictions.

The original SVM, ResNet50, and SimCLR models are not retrained here. Stacking
requires out-of-fold predictions on the official train split plus validation
predictions/probabilities. Validation labels are used only to fit the final
meta-classifier on train OOF outputs and to evaluate the stacked model on
validation; they are never used to create the base OOF predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config.config import PhaseConfig, prediction_specs, stacking_specs
from src.data_loader import LoadedPrediction, SplitData, load_prediction_specs
from src.environment import ResolvedPaths
from src.metrics import compute_metrics, metrics_summary_row
from src.prediction_alignment import AlignedPredictions, align_loaded_predictions


class MissingStackingInputsError(RuntimeError):
    def __init__(self, missing: Sequence[dict]):
        self.missing = list(missing)
        lines = ["Leakage-safe stacking inputs are incomplete."]
        for item in self.missing:
            lines.append(f"- {item['name']} ({item['kind']}): {item['error']}")
        lines.append(
            "Required: out-of-fold train predictions for each base model, plus "
            "aligned validation predictions/probabilities. In-sample train "
            "predictions and validation predictions alone are not accepted."
        )
        super().__init__("\n".join(lines))


def load_stacking_inputs(paths: ResolvedPaths, cfg: PhaseConfig, split: SplitData) -> tuple[dict[str, LoadedPrediction], dict[str, LoadedPrediction], list[dict], list[dict]]:
    """Load validation predictions and train OOF predictions for stacking."""

    val_specs = prediction_specs(cfg.simclr_variant)
    val_loaded, val_missing = load_prediction_specs(
        val_specs,
        input_roots=paths.input_roots,
        split=split,
        split_name="val",
        cfg=cfg,
    )
    oof_specs = stacking_specs()
    oof_loaded, oof_missing = load_prediction_specs(
        oof_specs,
        input_roots=paths.input_roots,
        split=split,
        split_name="train",
        cfg=cfg,
    )
    return val_loaded, oof_loaded, val_missing, oof_missing


def _one_hot(y: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    pos = {cls: i for i, cls in enumerate(classes)}
    out = np.zeros((len(y), len(classes)), dtype=np.float64)
    for i, value in enumerate(y):
        out[i, pos[int(value)]] = 1.0
    return out


def build_meta_features(
    oof_aligned: AlignedPredictions,
    val_aligned: AlignedPredictions,
    mode: str,
    class_labels: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """Build meta-features from OOF train and validation base outputs."""

    if mode == "auto":
        all_have_probs = all(
            oof_aligned.probabilities.get(m) is not None and val_aligned.probabilities.get(m) is not None
            for m in oof_aligned.models
        )
        mode = "probabilities" if all_have_probs else "one_hot"
    if mode not in {"probabilities", "one_hot"}:
        raise ValueError("stacking_meta_features must be 'auto', 'probabilities', or 'one_hot'")

    if mode == "probabilities":
        missing = [
            m
            for m in oof_aligned.models
            if oof_aligned.probabilities.get(m) is None or val_aligned.probabilities.get(m) is None
        ]
        if missing:
            raise ValueError("Probability stacking requested but probabilities are missing for: " + ", ".join(missing))
        x_train = np.concatenate([oof_aligned.probabilities[m] for m in oof_aligned.models], axis=1)
        x_val = np.concatenate([val_aligned.probabilities[m] for m in val_aligned.models], axis=1)
        names = [f"{m}__prob_{cls}" for m in oof_aligned.models for cls in class_labels]
    else:
        x_train = np.concatenate([_one_hot(oof_aligned.predictions[m], class_labels) for m in oof_aligned.models], axis=1)
        x_val = np.concatenate([_one_hot(val_aligned.predictions[m], class_labels) for m in val_aligned.models], axis=1)
        names = [f"{m}__pred_class_{cls}" for m in oof_aligned.models for cls in class_labels]

    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Train/validation meta-feature dimensions differ")
    return np.asarray(x_train, dtype=np.float64), np.asarray(x_val, dtype=np.float64), names, mode


def train_stacking_meta_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: PhaseConfig,
) -> tuple[LogisticRegression, dict]:
    """Train the logistic-regression meta-classifier.

    A stratified internal CV estimate is reported for the meta-model only; the
    base models remain frozen. The final meta-model is then fit on all OOF
    train meta-features.
    """

    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    meta = LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=cfg.random_state,
    )
    cv_pred = cross_val_predict(meta, x_train, y_train, cv=cv, method="predict")
    cv_metrics = compute_metrics(y_train, cv_pred, labels=sorted(set(y_train.tolist())))

    final_model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=cfg.random_state,
    )
    final_model.fit(x_train, y_train)
    info = {
        "meta_classifier": "LogisticRegression",
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 1000,
        "internal_cv": {
            "n_splits": cfg.cv_folds,
            "shuffle": True,
            "random_state": cfg.random_state,
            "metrics_on_oof_meta_features": cv_metrics,
        },
        "base_models_retrained": False,
    }
    return final_model, info


def run_stacking_ensemble(
    oof_loaded: Mapping[str, LoadedPrediction],
    val_loaded: Mapping[str, LoadedPrediction],
    split: SplitData,
    cfg: PhaseConfig,
    output_dir: str | Path,
    eval_split: str = "val",
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if eval_split not in ("val", "test"):
        raise ValueError("eval_split must be 'val' or 'test'")

    requested = list(cfg.ensemble_model_names)
    common = [m for m in requested if m in oof_loaded and m in val_loaded]
    missing = []
    for m in requested:
        if m not in oof_loaded:
            missing.append({"name": m, "kind": "oof_prediction", "error": "No valid OOF train predictions loaded"})
        elif m not in val_loaded:
            missing.append({"name": m, "kind": "prediction", "error": "No valid validation predictions loaded"})
    if len(common) < 2:
        raise MissingStackingInputsError(missing or [{"name": "ensemble", "kind": "stacking", "error": "Fewer than two usable base models"}])

    class_labels = sorted(set(split.class_to_idx.values()))
    oof_aligned = align_loaded_predictions(
        {m: oof_loaded[m] for m in common},
        requested_models=common,
        expected_sample_ids=split.ids("train"),
        expected_labels=split.y("train"),
        class_labels=class_labels,
    )
    val_aligned = align_loaded_predictions(
        {m: val_loaded[m] for m in common},
        requested_models=common,
        expected_sample_ids=split.ids(eval_split),
        expected_labels=split.y(eval_split),
        class_labels=class_labels,
    )

    requested_mode = cfg.stacking_meta_features
    x_train_meta, x_val_meta, feature_names, actual_mode = build_meta_features(
        oof_aligned, val_aligned, requested_mode, class_labels
    )
    y_train_meta = split.y("train")
    y_val = split.y(eval_split)

    meta_model, meta_info = train_stacking_meta_model(x_train_meta, y_train_meta, cfg)
    y_pred = meta_model.predict(x_val_meta).astype(np.int64)
    metrics = compute_metrics(y_val, y_pred, labels=class_labels)
    val_probs = meta_model.predict_proba(x_val_meta)
    # Align predict_proba columns to canonical class labels.
    prob_df = pd.DataFrame(val_probs, columns=[int(c) for c in meta_model.classes_])
    for cls in class_labels:
        if cls not in prob_df.columns:
            prob_df[cls] = 0.0
    prob_df = prob_df[class_labels]

    pred_df = pd.DataFrame(
        {
            "sample_id": val_aligned.sample_ids,
            "true_label": y_val,
            "prediction": y_pred,
            "confidence": prob_df.max(axis=1).to_numpy(),
        }
    )
    for cls in class_labels:
        pred_df[f"prob_{cls}"] = prob_df[cls].to_numpy()

    predictions_filename = f"stacking_{eval_split}_predictions.csv"
    pred_df.to_csv(out / predictions_filename, index=False, float_format="%.8f")
    (out / "stacking_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame([metrics_summary_row("stacking_logistic_regression", metrics)]).to_csv(
        out / "stacking_metrics_summary.csv", index=False, float_format="%.8f"
    )
    joblib.dump(meta_model, out / "stacking_meta_model.joblib", compress=3)
    (out / "stacking_meta_features.json").write_text(
        json.dumps({"mode": actual_mode, "feature_names": feature_names, "n_features": len(feature_names)}, indent=2),
        encoding="utf-8",
    )

    methodology = {
        "base_models": common,
        "missing_or_unused_models": missing,
        "oof_train_samples": int(len(oof_aligned.sample_ids)),
        "eval_split": eval_split,
        "eval_samples": int(len(val_aligned.sample_ids)),
        "meta_feature_mode": actual_mode,
        "requested_meta_feature_mode": requested_mode,
        "meta_classifier": meta_info,
        "leakage_controls": [
            "Base models were not retrained.",
            "Meta-classifier training uses only official train OOF base outputs and train labels.",
            f"{eval_split.capitalize()} labels are used only for final evaluation, not for meta-feature generation.",
            "The unused evaluation split was not loaded or used.",
        ],
    }
    (out / "stacking_methodology.json").write_text(json.dumps(methodology, indent=2), encoding="utf-8")
    (out / "stacking_methodology.md").write_text(
        "\n".join(
            [
                "# Stacking methodology",
                "",
                f"- Base models: {', '.join(common)}",
                f"- Meta-features: {actual_mode} ({len(feature_names)} features)",
                "- Meta-classifier: Logistic Regression (C=1.0, class_weight='balanced')",
                "- Base OOF train samples: " + str(len(oof_aligned.sample_ids)),
                f"- {eval_split.capitalize()} evaluation samples: " + str(len(val_aligned.sample_ids)),
                "",
                f"The unused evaluation split was not used. Base models were not retrained.",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "status": "completed",
        "models": common,
        "missing": missing,
        "meta_feature_mode": actual_mode,
        "metrics": metrics,
        "summary": pd.DataFrame([metrics_summary_row("stacking_logistic_regression", metrics)]),
        "predictions_path": out / predictions_filename,
        "model_path": out / "stacking_meta_model.joblib",
        "methodology": methodology,
    }
