"""Reject-option / abstention layer for SVM+LBP inference.

Scientific basis
----------------
The system is allowed to refuse classification. Every uploaded image passes
through a validation gate BEFORE the classifier is consulted:

1. **Hard validity gates** (deterministic, no calibration needed):
   - file extension / decodability  -> REJECTED "Invalid image"
   - minimum resolution and near-blank content -> REJECTED "Image quality"
2. **Domain gate (OOD)** — distance to the nearest reference feature vector.
   The reference set is the 399 official *validation* images, transformed
   with the exact training pipeline and stored scaler-transformed in
   ``models/calibration_svm_lbp.npz`` (built by ``tools/build_calibration.py``).
   Thresholds are percentiles of the validation set's own leave-one-out
   nearest-neighbour distances — validation data only, never test labels.
3. **Uncertainty gate** — the SVC's ``decision_function`` margin (OvR
   decision values; larger = farther from the decision boundary). Thresholds
   are percentiles of the validation margin distribution.

Honest limitations (documented, not hidden):
- The reference set covers only the validation split (399 images). It is a
  conservative proxy for the full training domain, not the complete dataset.
- kNN distance in HOG+LBP space detects gross domain shift (non-leaf photos,
  heavy corruption) reliably; subtle OOD cases may pass. We do NOT claim
  perfect OOD detection.
- SVC ``probability=False``: the decision margin is a distance-to-boundary
  score, NOT a calibrated probability. It is reported as such.
- "Matches a dataset sample" is reported as informational (near-zero
  distance to a reference feature) — it does not by itself reject.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.spatial import cKDTree

from . import image_utils, model_loader, preprocessing

CALIBRATION_PATH = model_loader.MODELS_DIR / "calibration_svm_lbp.npz"

# Fixed quality heuristics (NOT calibrated — conservative defaults).
MIN_IMAGE_DIM = 96          # px — smaller images lose too much detail at 128px
MIN_GRAY_STD = 8.0          # near-blank / overexposed images

STATUS_ACCEPTED = "ACCEPTED"
STATUS_UNCERTAIN = "UNCERTAIN"
STATUS_REJECTED = "REJECTED"


class CalibrationUnavailableError(RuntimeError):
    pass


class AbstentionGate:
    """Holds the calibration artifact + KD-tree; built once, reused."""

    def __init__(self, path: Path | str = CALIBRATION_PATH):
        path = Path(path)
        if not path.is_file():
            raise CalibrationUnavailableError(
                f"Calibration artifact missing: {path}. "
                "Run demo/tools/build_calibration.py to rebuild it."
            )
        data = np.load(path, allow_pickle=False)
        self.X_ref = data["X_ref"]
        self.y_ref = data["y_ref"]
        self.thresholds = json.loads(str(data["thresholds_json"]))
        self.n_val = int(data["n_val"])
        self.val_accuracy = float(data["val_accuracy"])
        self.split_sha256 = str(data["split_sha256"])
        self.tree = cKDTree(self.X_ref)


def _quality_gate(orig_size: tuple[int, int], gray: np.ndarray) -> list[dict]:
    reasons = []
    w, h = orig_size
    if min(w, h) < MIN_IMAGE_DIM:
        reasons.append({
            "code": "too_small",
            "params": {"w": w, "h": h, "min": MIN_IMAGE_DIM},
        })
    if float(gray.std()) < MIN_GRAY_STD:
        reasons.append({"code": "blank", "params": {}})
    return reasons


def screen_domain(
    model,
    gate: "AbstentionGate | None",
    image_bytes: bytes,
    filename: str = "",
) -> dict[str, Any]:
    """Model-agnostic domain gate: validity + quality + OOD distance.

    Used for deep models (ResNet50 / SimCLR) which have no SVM decision
    margin. ``model`` is only needed for its scaler step (the SVM pipeline
    artifact); pass ``model=None, gate=None`` to run validity+quality only.
    Only ``STATUS_ACCEPTED`` reports should proceed to classification.
    """
    report: dict[str, Any] = {
        "status": STATUS_ACCEPTED,
        "reasons": [],
        "checks": {},
    }

    # ---- 1. hard validity -------------------------------------------------
    try:
        image_utils.validate_upload(image_bytes, filename)
    except image_utils.InvalidImageError as exc:
        report["status"] = STATUS_REJECTED
        report["reasons"].append({"code": exc.code, "params": exc.params})
        return report

    image = image_utils.decode_image(image_bytes)
    gray = preprocessing.preprocess_image(image)
    quality_reasons = _quality_gate(image.size, gray)
    if quality_reasons:
        report["status"] = STATUS_REJECTED
        report["reasons"].extend(quality_reasons)
        return report

    # ---- 2. domain gate (needs scaler + calibration) ----------------------
    if model is None or gate is None:
        report["checks"]["domain_check"] = "skipped (no calibration)"
        return report

    features = preprocessing.extract_features(gray)
    x_scaled = model.named_steps["scaler"].transform(features.reshape(1, -1))
    dist, _idx = gate.tree.query(x_scaled, k=1)
    ood_distance = float(dist[0])
    thr = gate.thresholds
    report["checks"] = {
        "ood_distance": round(ood_distance, 3),
        "ood_reject_threshold": round(thr["ood_reject_distance"], 3),
        "ood_uncertain_threshold": round(thr["ood_uncertain_distance"], 3),
        "matches_reference_sample": bool(ood_distance < thr["duplicate_distance"]),
        "reference_set": f"{gate.n_val} validation images",
        "gate_scope": "domain-only (deep model — no SVM margin)",
    }

    if ood_distance > thr["ood_reject_distance"]:
        report["status"] = STATUS_REJECTED
        report["reasons"].append({"code": "ood_reject", "params": {}})
        return report
    if ood_distance > thr["ood_uncertain_distance"]:
        report["status"] = STATUS_UNCERTAIN
        report["reasons"].append({"code": "domain_edge", "params": {}})
        return report
    return report


def screen_image(
    model,
    gate: AbstentionGate,
    image_bytes: bytes,
    filename: str = "",
) -> dict[str, Any]:
    """Run all validation gates. Returns a gate report; does NOT classify.

    The caller must only invoke ``model.predict`` when
    ``report["status"] == STATUS_ACCEPTED``.
    """
    report: dict[str, Any] = {
        "status": STATUS_ACCEPTED,
        "reasons": [],
        "checks": {},
    }

    # ---- 1. hard validity -------------------------------------------------
    try:
        image_utils.validate_upload(image_bytes, filename)
    except image_utils.InvalidImageError as exc:
        report["status"] = STATUS_REJECTED
        report["reasons"].append({"code": exc.code, "params": exc.params})
        return report

    image = image_utils.decode_image(image_bytes)
    gray = preprocessing.preprocess_image(image)
    quality_reasons = _quality_gate(image.size, gray)
    if quality_reasons:
        report["status"] = STATUS_REJECTED
        report["reasons"].extend(quality_reasons)
        return report

    # ---- 2. features ------------------------------------------------------
    features = preprocessing.extract_features(gray)
    scaler = model.named_steps["scaler"]
    svm = model.named_steps["svm"]
    x_scaled = scaler.transform(features.reshape(1, -1))

    # ---- 3. domain gate ----------------------------------------------------
    dist, idx = gate.tree.query(x_scaled, k=1)
    ood_distance = float(dist[0])
    thr = gate.thresholds
    report["checks"] = {
        "ood_distance": round(ood_distance, 3),
        "ood_reject_threshold": round(thr["ood_reject_distance"], 3),
        "ood_uncertain_threshold": round(thr["ood_uncertain_distance"], 3),
        "matches_reference_sample": bool(ood_distance < thr["duplicate_distance"]),
        "reference_set": f"{gate.n_val} validation images",
    }

    if ood_distance > thr["ood_reject_distance"]:
        report["status"] = STATUS_REJECTED
        report["reasons"].append({"code": "ood_reject", "params": {}})
        return report

    # ---- 4. uncertainty gate ----------------------------------------------
    decision = svm.decision_function(x_scaled)[0]
    margin = float(decision.max())
    pred_idx = int(decision.argmax())
    report["checks"].update({
        "decision_margin": round(margin, 4),
        "margin_reject_threshold": round(thr["margin_reject"], 4),
        "margin_uncertain_threshold": round(thr["margin_uncertain"], 4),
        "margin_note": "SVC distance-to-boundary score, not a probability",
    })

    uncertain = []
    if margin < thr["margin_uncertain"]:
        uncertain.append({"code": "uncertainty_high", "params": {}})
    if ood_distance > thr["ood_uncertain_distance"]:
        uncertain.append({"code": "domain_edge", "params": {}})

    if margin < thr["margin_reject"]:
        report["status"] = STATUS_REJECTED
        report["reasons"].append({"code": "uncertainty_high", "params": {}})
        return report

    if uncertain:
        report["status"] = STATUS_UNCERTAIN
        report["reasons"].extend(uncertain)
        return report

    # ---- 5. accepted -------------------------------------------------------
    report["prediction"] = {
        "class_idx": pred_idx,
        "class_name": model_loader.DISPLAY_NAMES[pred_idx],
    }
    return report
