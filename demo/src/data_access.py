"""Read-only access to the project's experimental outputs.

All data comes from real files in the repository — nothing is fabricated.
Paths are resolved relative to the repository root (demo/'s parent).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

SPLIT_PATH = REPO_ROOT / "data" / "splits" / "split_70_15_15_seed42.json"

OUT_TEST = REPO_ROOT / "outputs" / "test_evaluation"
OUT_VAL = REPO_ROOT / "outputs" / "individual_evaluation"
OUT_ENSEMBLE_TEST = REPO_ROOT / "outputs" / "ensemble_test"
OUT_FEATURES = REPO_ROOT / "outputs" / "feature_analysis"
OUT_ERRORS = REPO_ROOT / "outputs" / "error_analysis_reporting" / "error_analysis"
RESULTS_METRICS = REPO_ROOT / "results" / "metrics"
DATASET_REPORT = REPO_ROOT / "dataset_final_report.json"

CLASS_NAMES = ["Brown Leaf Spot", "Healthy", "White Cochineal"]
CLASS_COLORS_PX = ["#92400e", "#15803d", "#d97706"]


# ---------------------------------------------------------------------------
# Dataset / split
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_split() -> dict:
    return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))


def split_counts() -> pd.DataFrame:
    """Class x split counts from the official split JSON."""
    split = load_split()
    rows = []
    for part in ("train", "val", "test"):
        counts = {0: 0, 1: 0, 2: 0}
        for item in split[part]:
            counts[int(item["class_idx"])] += 1
        for cls, name in enumerate(CLASS_NAMES):
            rows.append({"split": part.capitalize(), "class": name, "count": counts[cls]})
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def dataset_report() -> dict:
    return json.loads(DATASET_REPORT.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Metrics (test split = final evaluation)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def test_model_comparison() -> pd.DataFrame:
    """All models + ensembles on the test split."""
    return pd.read_csv(OUT_ENSEMBLE_TEST / "test_comparison.csv")


@lru_cache(maxsize=1)
def test_individual_metrics() -> pd.DataFrame:
    return pd.read_csv(OUT_TEST / "individual_metrics_summary.csv")


@lru_cache(maxsize=1)
def test_per_class_metrics() -> pd.DataFrame:
    df = pd.read_csv(OUT_TEST / "individual_metrics_per_class.csv")
    df["class_name"] = df["class"].map(lambda i: CLASS_NAMES[int(i)])
    return df


@lru_cache(maxsize=1)
def test_confusion_matrices() -> dict[str, np.ndarray]:
    """{model: 3x3 confusion matrix} for base models (test split)."""
    long = pd.read_csv(OUT_TEST / "individual_confusion_matrices.csv")
    models = sorted(long["model"].unique())
    out = {}
    for m in models:
        sub = long[long["model"] == m]
        mat = np.zeros((3, 3), dtype=int)
        for _, r in sub.iterrows():
            mat[int(r["true_class"]), int(r["predicted_class"])] = int(r["count"])
        out[m] = mat
    return out


@lru_cache(maxsize=1)
def ensemble_confusion_matrices() -> dict[str, np.ndarray]:
    """Confusion matrices for hard voting and stacking (test split)."""
    out = {}
    for name, fname in (
        ("Hard Voting", "voting_hard_metrics.json"),
        ("Stacking (LR)", "stacking_metrics.json"),
    ):
        data = json.loads((OUT_ENSEMBLE_TEST / fname).read_text(encoding="utf-8"))
        out[name] = np.array(data["confusion_matrix"], dtype=int)
    return out


@lru_cache(maxsize=1)
def ensemble_metrics_json() -> dict[str, dict]:
    out = {}
    for name, fname in (
        ("hard_voting", "voting_hard_metrics.json"),
        ("stacking_logistic_regression", "stacking_metrics.json"),
    ):
        out[name] = json.loads((OUT_ENSEMBLE_TEST / fname).read_text(encoding="utf-8"))
    return out


@lru_cache(maxsize=1)
def aligned_test_predictions() -> pd.DataFrame:
    return pd.read_csv(OUT_TEST / "aligned_test_predictions.csv")


# ---------------------------------------------------------------------------
# Feature space (validation embeddings, PCA / t-SNE coordinates)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def feature_space_comparison() -> pd.DataFrame:
    return pd.read_csv(OUT_FEATURES / "feature_space_comparison.csv")


def embedding_coords(model_dir: str, kind: str) -> pd.DataFrame | None:
    """Load PCA or t-SNE 2D coordinates for a model (resnet50|simclr|svm_lbp)."""
    path = OUT_FEATURES / model_dir / f"{kind}_2d.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    xcol = [c for c in df.columns if c.lower().startswith(("pc", "tsne"))]
    df = df.rename(columns={xcol[0]: "x", xcol[1]: "y"})
    df["class_name"] = df["true_label"].map(lambda i: CLASS_NAMES[int(i)])
    return df


def feature_analysis_summary(model_dir: str) -> dict | None:
    path = OUT_FEATURES / model_dir / "analysis_summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def pca_explained_variance() -> dict[str, pd.DataFrame]:
    """{model_dir: DataFrame(component, explained_variance_ratio, cumulative)}."""
    out = {}
    for model_dir in ("svm_lbp", "resnet50", "simclr"):
        path = OUT_FEATURES / model_dir / "pca_explained_variance.csv"
        if path.is_file():
            out[model_dir] = pd.read_csv(path)
    return out


# ---------------------------------------------------------------------------
# Ensemble internals (test split)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def voting_predictions() -> pd.DataFrame:
    return pd.read_csv(OUT_ENSEMBLE_TEST / "voting_hard_predictions.csv")


# ---------------------------------------------------------------------------
# Classification reports (text, per model)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def classification_reports() -> dict[str, str]:
    """Parse individual_classification_reports.txt into {model_key: report}."""
    path = OUT_TEST / "individual_classification_reports.txt"
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    blocks = text.split("=" * 70)
    out = {}
    for i in range(1, len(blocks) - 1, 2):
        name = blocks[i].strip()
        body = blocks[i + 1].strip()
        if name and body:
            out[name] = body
    return out


# ---------------------------------------------------------------------------
# Error analysis (validation split)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def misclassified_samples() -> pd.DataFrame:
    df = pd.read_csv(OUT_ERRORS / "misclassified_samples.csv")
    df["true_name"] = df["true_label"].map(lambda i: CLASS_NAMES[int(i)])
    df["pred_name"] = df["prediction"].map(lambda i: CLASS_NAMES[int(i)])
    return df


NAME_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}


@lru_cache(maxsize=1)
def dominant_confusions() -> pd.DataFrame:
    df = pd.read_csv(OUT_ERRORS / "dominant_confusions.csv")
    # this CSV stores class display names, not indices
    df["true_name"] = df["true_class"]
    df["pred_name"] = df["predicted_class"]
    return df


@lru_cache(maxsize=1)
def per_class_errors() -> pd.DataFrame:
    df = pd.read_csv(OUT_ERRORS / "per_class_errors.csv")
    return df


# ---------------------------------------------------------------------------
# Experiments: ResNet50 history + LBP comparative study
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def resnet50_history() -> dict:
    return json.loads((RESULTS_METRICS / "resnet50_history.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def lbp_comparative_metrics() -> pd.DataFrame:
    return pd.read_csv(
        RESULTS_METRICS / "lbp_comparative" / "comparative_scientific_metrics.csv"
    )


@lru_cache(maxsize=1)
def lbp_learning_curves() -> pd.DataFrame:
    return pd.read_csv(
        RESULTS_METRICS / "lbp_comparative" / "lbp_learning_curves_summary.csv"
    )


@lru_cache(maxsize=1)
def lbp_classification_errors() -> pd.DataFrame:
    return pd.read_csv(
        RESULTS_METRICS / "lbp_comparative" / "lbp_classification_errors.csv"
    )
