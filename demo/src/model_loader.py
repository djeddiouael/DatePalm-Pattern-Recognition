"""Model artifact locations, class mapping, and availability status."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

DEMO_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = DEMO_DIR / "models"
SVM_LBP_PATH = MODELS_DIR / "E2_SVM.joblib"
RESNET50_PATH = MODELS_DIR / "resnet50_finetuned_best.pth"
SIMCLR_PATH = MODELS_DIR / "simclr_finetuned_best.pth"

# Official class mapping — data/splits/split_70_15_15_seed42.json
CLASS_TO_IDX = {
    "Brown_Leaf_Spot_Mycosphaerella_tassiana": 0,
    "Healthy_Leaves_Date_Palm": 1,
    "White_Cochineal_Parlatoria_blanchardi": 2,
}
IDX_TO_CLASS_NAME = {v: k for k, v in CLASS_TO_IDX.items()}

DISPLAY_NAMES = {
    0: "Brown Leaf Spot",
    1: "Healthy",
    2: "White Cochineal",
}

# Short descriptions shown in the result card
CLASS_DESCRIPTIONS = {
    0: "Fungal disease (Mycosphaerella tassiana) causing brown spotting and "
       "necrotic lesions on leaflets.",
    1: "No visible disease or pest damage detected by the model.",
    2: "Infestation by the white cochineal scale insect "
       "(Parlatoria blanchardi), appearing as white waxy deposits.",
}


class ModelUnavailableError(RuntimeError):
    """Raised when a requested model artifact is missing."""


def load_svm_lbp(path: Path | str = SVM_LBP_PATH):
    """Load the E2 SVM+LBP pipeline. Raises ModelUnavailableError if absent."""
    path = Path(path)
    if not path.is_file():
        raise ModelUnavailableError(
            f"Model artifact not found. Copy E2_SVM.joblib into demo/models/ "
            f"(expected at {path.name})."
        )
    return joblib.load(path)


def _deep_ready() -> bool:
    """True when torch/torchvision are importable (deep inference possible)."""
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except ImportError:
        return False


def model_status() -> dict[str, dict[str, Any]]:
    """Report which models are usable. `verified` means inference code for
    that model has been implemented AND its checkpoint exists."""
    verified = {"svm_lbp", "resnet50", "simclr"}
    deep_ok = _deep_ready()
    return {
        "svm_lbp": {
            "available": SVM_LBP_PATH.is_file() and "svm_lbp" in verified,
            "checkpoint_present": SVM_LBP_PATH.is_file(),
            "display": "SVM + LBP",
            "architecture": "StandardScaler → SVC (RBF, C=10) on 8260 HOG+LBP features",
            "supports_probabilities": False,
        },
        "resnet50": {
            "available": (RESNET50_PATH.is_file() and deep_ok
                          and "resnet50" in verified),
            "checkpoint_present": RESNET50_PATH.is_file(),
            "display": "ResNet50",
            "architecture": "ResNet50 (torchvision) fine-tuned, 3-class head",
            "supports_probabilities": True,
        },
        "simclr": {
            "available": (SIMCLR_PATH.is_file() and deep_ok
                          and "simclr" in verified),
            "checkpoint_present": SIMCLR_PATH.is_file(),
            "display": "SimCLR",
            "architecture": "ResNet50 encoder (2048-d) + Linear(2048→3)",
            "supports_probabilities": True,
        },
    }
