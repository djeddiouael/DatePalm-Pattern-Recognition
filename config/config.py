"""Configuration for the Phase 5–6 (Ensemble Learning & Evaluation) pipeline.

All paths are intentionally strings/None so the same configuration can be
serialized and reused on Google Colab, Kaggle, or a local machine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class InputSpec:
    """Description of one external input expected by the pipeline."""

    name: str
    kind: str  # prediction | feature | oof_prediction
    candidates: Tuple[str, ...]
    required: bool = False
    expected: bool = True
    format: str = "auto"  # auto | csv | npz | npy
    prediction_column: str | None = None
    id_columns: Tuple[str, ...] = (
        "sample_id",
        "sampleid",
        "image_id",
        "id",
        "path",
        "image_path",
        "filename",
    )
    label_columns: Tuple[str, ...] = (
        "true_label",
        "y_true",
        "label",
        "class_idx",
        "ground_truth",
    )
    probability_prefix: str = "prob_"
    positional_allowed: bool = False
    unverified_positional_allowed: bool = False
    oof_required: bool = False
    notes: str = ""


@dataclass
class PhaseConfig:
    """User-facing configuration.

    Only environment, data root, and output directory normally need to be
    changed between Colab, Kaggle, and local execution.
    """

    environment: str = "auto"  # auto | colab | kaggle | local
    repo_root: str | None = None
    phase_root: str | None = None
    data_root: str | None = None
    dataset_dir: str | None = None
    results_root: str | None = None
    output_dir: str | None = None

    split_path: str | None = None
    labels_path: str | None = None

    # Positional alignment is explicit rather than silent. Existing project
    # prediction files do not all contain sample identifiers.
    allow_positional_alignment: bool = True
    allow_unverified_positional_alignment: bool = True

    # Ensemble controls
    ensemble_model_names: Tuple[str, ...] = ("svm_lbp", "resnet50", "simclr")
    require_all_ensemble_models: bool = False
    enable_soft_voting: bool = True
    ensemble_weights: dict[str, float] | None = None
    stacking_meta_features: str = "auto"  # auto | probabilities | one_hot
    stacking_oof_attestation: bool = False

    # Analysis controls
    random_state: int = 42
    cv_folds: int = 5
    pca_components: int = 50
    visualization_components: int = 2
    tsne_input_components: int = 50
    tsne_perplexity: float = 30.0
    figure_dpi: int = 300

    # The project currently contains two SimCLR prediction variants. The
    # optimized/final variant is selected by default; set this to "initial"
    # to use simclr_val_predictions.csv instead.
    simclr_variant: str = "optimized"  # optimized | initial

    # Which split the base-model predictions are evaluated on.
    # "val" for model selection/comparison; "test" for the final-stage
    # evaluation. Stacking meta-training always uses train OOF predictions,
    # so switching to "test" remains leakage-free.
    evaluation_split: str = "val"  # val | test

    image_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")


def repo_root_from_file() -> Path:
    """Return the code root containing config/ and src/."""
    return Path(__file__).resolve().parents[1]


def default_output_dir(phase_root: Path, notebook_name: str) -> Path:
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in notebook_name)
    return phase_root / "outputs" / safe_name


def _spec(
    name: str,
    kind: str,
    candidates: Tuple[str, ...],
    **kwargs,
) -> InputSpec:
    return InputSpec(name=name, kind=kind, candidates=candidates, **kwargs)


def _with_split(candidates: Tuple[str, ...], split_name: str) -> Tuple[str, ...]:
    """Rewrite ``_val_`` filename tokens for another evaluation split."""
    if split_name == "val":
        return candidates
    return tuple(c.replace("_val_", f"_{split_name}_") for c in candidates)


def prediction_specs(simclr_variant: str = "optimized", split_name: str = "val") -> dict[str, InputSpec]:
    """Candidate files for the three required base approaches.

    Candidates are interpreted relative to each configured input root. The
    loader searches results_root first, then repo_root and data_root, and
    reports every path it checked when an input is missing.
    """

    if split_name not in ("val", "test"):
        raise ValueError("split_name must be 'val' or 'test'")

    if simclr_variant == "optimized":
        simclr_candidates = (
            "metrics/ensemble_inputs/simclr_optimized_val_predictions.csv",
            "results/metrics/ensemble_inputs/simclr_optimized_val_predictions.csv",
            "metrics/simclr_optimized_val_predictions.csv",
            "results/metrics/simclr_optimized_val_predictions.csv",
            "metrics/simclr/simclr_optimized_val_predictions.csv",
            "metrics/simclr_optimized_val_pred.npz",
            "metrics/simclr_optimized_val_predictions.npz",
        )
    elif simclr_variant == "initial":
        simclr_candidates = (
            "metrics/ensemble_inputs/simclr_val_predictions.csv",
            "results/metrics/ensemble_inputs/simclr_val_predictions.csv",
            "metrics/simclr_val_predictions.csv",
            "results/metrics/simclr_val_predictions.csv",
            "metrics/simclr/simclr_val_predictions.csv",
            "metrics/simclr_val_pred.npz",
            "metrics/simclr_val_predictions.npz",
        )
    else:
        raise ValueError("simclr_variant must be 'optimized' or 'initial'")

    return {
        "svm_lbp": _spec(
            name="svm_lbp",
            kind="prediction",
            candidates=_with_split((
                "metrics/ensemble_inputs/E2_SVM_val_predictions.csv",
                "results/metrics/ensemble_inputs/E2_SVM_val_predictions.csv",
                "metrics/ensemble_inputs/E2_SVM_pred.npz",
                "results/metrics/ensemble_inputs/E2_SVM_pred.npz",
                "metrics/lbp_comparative/E2_SVM_pred.npz",
                "results/metrics/lbp_comparative/E2_SVM_pred.npz",
                "metrics/lbp_comparative/E2_SVM_predictions.csv",
                "results/metrics/lbp_comparative/E2_SVM_predictions.csv",
                "metrics/svm_lbp_val_predictions.csv",
                "results/metrics/svm_lbp_val_predictions.csv",
            ), split_name),
            expected=True,
            unverified_positional_allowed=True,
            notes=(
                "Selected classical model from the LBP comparative study: "
                "E2 SVM (HOG 8100 + spatial LBP 160 = 8260 features)."
            ),
        ),
        "resnet50": _spec(
            name="resnet50",
            kind="prediction",
            candidates=_with_split((
                "metrics/ensemble_inputs/resnet50_val_predictions.csv",
                "results/metrics/ensemble_inputs/resnet50_val_predictions.csv",
                "metrics/ensemble_inputs/resnet50_val_pred.npz",
                "results/metrics/ensemble_inputs/resnet50_val_pred.npz",
                "metrics/resnet50_val_predictions.csv",
                "results/metrics/resnet50_val_predictions.csv",
                "metrics/resnet50_val_pred.npz",
                "results/metrics/resnet50_val_pred.npz",
                "metrics/resnet50/resnet50_val_predictions.csv",
                "results/metrics/resnet50/resnet50_val_predictions.csv",
                "metrics/resnet50_baseline_val_predictions.csv",
                "results/metrics/resnet50_baseline_val_predictions.csv",
            ), split_name),
            expected=True,
            unverified_positional_allowed=True,
            notes=(
                "Sample-level ResNet50 validation predictions/probabilities "
                "are required; the current classification report alone is "
                "not sufficient for ensemble learning."
            ),
        ),
        "simclr": _spec(
            name="simclr",
            kind="prediction",
            candidates=_with_split(simclr_candidates, split_name),
            expected=True,
            unverified_positional_allowed=True,
            notes=(
                "SimCLR variant controlled by PhaseConfig.simclr_variant. "
                "The optimized variant is the final balanced fine-tuned "
                "checkpoint exported by the SimCLR notebook."
            ),
        ),
    }


def feature_specs(split_name: str = "val") -> dict[str, InputSpec]:
    if split_name not in ("val", "test"):
        raise ValueError("split_name must be 'val' or 'test'")
    return {
        "simclr": _spec(
            name="simclr",
            kind="feature",
            candidates=_with_split((
                "metrics/ensemble_inputs/simclr_optimized_val_features.npy",
                "results/metrics/ensemble_inputs/simclr_optimized_val_features.npy",
                "metrics/simclr_optimized_val_features.npy",
                "results/metrics/simclr_optimized_val_features.npy",
                "metrics/simclr_val_features.npy",
                "results/metrics/simclr_val_features.npy",
                "metrics/simclr/simclr_optimized_val_features.npy",
            ), split_name),
            expected=True,
            unverified_positional_allowed=True,
            notes="2048-dimensional SimCLR encoder features for validation.",
        ),
        "resnet50": _spec(
            name="resnet50",
            kind="feature",
            candidates=_with_split((
                "metrics/ensemble_inputs/resnet50_val_features.npy",
                "results/metrics/ensemble_inputs/resnet50_val_features.npy",
                "metrics/resnet50_val_features.npy",
                "results/metrics/resnet50_val_features.npy",
                "metrics/resnet50/resnet50_val_features.npy",
                "metrics/resnet50_baseline_val_features.npy",
            ), split_name),
            expected=True,
            unverified_positional_allowed=True,
            notes="2048-dimensional ResNet50 validation features (ensemble_inputs export).",
        ),
        "svm_lbp": _spec(
            name="svm_lbp",
            kind="feature",
            candidates=(
                "checkpoints/features_hog_lbp.npz",
                "results/checkpoints/features_hog_lbp.npz",
                "checkpoints/lbp_comparative/lbp_spatial_validation.npz",
                "results/checkpoints/lbp_comparative/lbp_spatial_validation.npz",
            ),
            expected=True,
            unverified_positional_allowed=True,
            notes=(
                "Prefer features_hog_lbp.npz (HOG+LBP). The spatial LBP "
                "archive is a fallback and contains LBP features only."
            ),
        ),
    }


def stacking_specs() -> dict[str, InputSpec]:
    """Leakage-safe out-of-fold inputs required for stacking.

    These are deliberately separate from validation predictions. A file is
    accepted as OOF only when its name/path contains 'oof' or it carries an
    explicit is_oof flag/column.
    """

    common_oof_candidates = (
        "metrics/ensemble_inputs/{name}_train_oof_pred.npz",
        "results/metrics/ensemble_inputs/{name}_train_oof_pred.npz",
        "metrics/ensemble_inputs/{name}_train_oof_predictions.csv",
        "results/metrics/ensemble_inputs/{name}_train_oof_predictions.csv",
        "metrics/stacking_inputs/{name}_train_oof_pred.npz",
        "results/metrics/stacking_inputs/{name}_train_oof_pred.npz",
        "metrics/stacking_inputs/{name}_train_oof_predictions.csv",
        "results/metrics/stacking_inputs/{name}_train_oof_predictions.csv",
    )

    # The Member-4B ensemble export uses model-specific file stems
    # (E2_SVM for the classical SVM/LBP model).
    member4_file_stems = {
        "svm_lbp": "E2_SVM",
        "resnet50": "resnet50",
        "simclr": "simclr",
    }
    member4_oof_candidates = (
        "metrics/ensemble_inputs/{stem}_train_oof_predictions.csv",
        "results/metrics/ensemble_inputs/{stem}_train_oof_predictions.csv",
        "metrics/ensemble_inputs/{stem}_train_oof_pred.npz",
        "results/metrics/ensemble_inputs/{stem}_train_oof_pred.npz",
    )

    specs = {}
    for name in ("svm_lbp", "resnet50", "simclr"):
        stem = member4_file_stems[name]
        candidates = tuple(c.format(name=name) for c in common_oof_candidates) + tuple(
            c.format(stem=stem) for c in member4_oof_candidates
        )
        specs[name] = _spec(
            name=name,
            kind="oof_prediction",
            candidates=candidates,
            expected=True,
            oof_required=True,
            positional_allowed=False,
            unverified_positional_allowed=False,
            notes=(
                "Out-of-fold predictions on the official train split are "
                "required. In-sample train predictions are not accepted."
            ),
        )
    return specs


def config_to_dict(cfg: PhaseConfig) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}


def env_override(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default
