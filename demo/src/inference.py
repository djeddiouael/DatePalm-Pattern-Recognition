"""Prediction orchestration — real inference on uploaded images only.

Validation CSVs and precomputed feature matrices are never used here.
"""

from __future__ import annotations

import time
from typing import Any

from . import abstention, image_utils, model_loader, preprocessing


def _result(
    model_name: str,
    display: str,
    class_idx: int,
    latency_ms: float,
    probabilities: dict[int, float] | None = None,
) -> dict[str, Any]:
    return {
        "model": model_name,
        "model_display": display,
        "class_idx": int(class_idx),
        "class_name": model_loader.DISPLAY_NAMES[int(class_idx)],
        "description": model_loader.CLASS_DESCRIPTIONS.get(int(class_idx), ""),
        "raw_class": model_loader.IDX_TO_CLASS_NAME.get(int(class_idx), str(class_idx)),
        "probabilities": probabilities,
        "inference_time_ms": round(latency_ms, 1),
    }


def predict_svm_lbp(model, image_bytes: bytes, filename: str = "") -> dict[str, Any]:
    """Full classical pipeline: decode → preprocess → HOG+LBP → SVC."""
    start = time.perf_counter()
    image_utils.validate_upload(image_bytes, filename)
    image = image_utils.decode_image(image_bytes)
    gray = preprocessing.preprocess_image(image)
    features = preprocessing.extract_features(gray)
    pred = model.predict(features.reshape(1, -1))[0]
    latency_ms = (time.perf_counter() - start) * 1000
    # SVC(probability=False): no confidence scores — never fabricate them.
    return _result(
        "svm_lbp",
        model_loader.model_status()["svm_lbp"]["display"],
        pred,
        latency_ms,
        probabilities=None,
    )


def analyze_svm_lbp(model, gate, image_bytes: bytes, filename: str = "") -> dict:
    """Abstention-aware inference: validate first, classify only if accepted.

    Returns::

        {
          "gate":   {...status, reasons, checks...},
          "result": {...} or None   # only populated when ACCEPTED
        }
    """
    report = abstention.screen_image(model, gate, image_bytes, filename)
    out = {"gate": report, "result": None}
    if report["status"] != abstention.STATUS_ACCEPTED:
        return out
    start = time.perf_counter()
    image = image_utils.decode_image(image_bytes)
    gray = preprocessing.preprocess_image(image)
    features = preprocessing.extract_features(gray)
    pred = model.predict(features.reshape(1, -1))[0]
    latency_ms = (time.perf_counter() - start) * 1000
    out["result"] = _result(
        "svm_lbp",
        model_loader.model_status()["svm_lbp"]["display"],
        pred,
        latency_ms,
        probabilities=None,
    )
    return out


def predict_deep(model_key: str, image_bytes: bytes, filename: str = "") -> dict[str, Any]:
    """Deep-model inference (ResNet50 / SimCLR) with real softmax
    probabilities. No abstention gate — that calibration is SVM-specific."""
    from . import deep_models  # lazy: torch import is heavy
    return deep_models.predict(model_key, image_bytes, filename)
