"""Publication-oriented plotting helpers for Phase 5–6 (Ensemble Learning & Evaluation)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix


def short_class_name(class_name: str) -> str:
    lowered = class_name.lower()
    if "brown" in lowered:
        return "Brown Leaf Spot"
    if "healthy" in lowered:
        return "Healthy"
    if "cochineal" in lowered or "white" in lowered:
        return "White Cochineal"
    return class_name.replace("_", " ")


def display_labels(class_to_idx: Mapping[str, int], style: str = "short") -> tuple[list[int], list[str]]:
    labels = sorted(class_to_idx.values())
    if style == "full":
        names = [next(k for k, v in class_to_idx.items() if v == idx) for idx in labels]
    else:
        names = [short_class_name(next(k for k, v in class_to_idx.items() if v == idx)) for idx in labels]
    return labels, names


def _savefig(fig, path: Path, dpi: int = 300):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int],
    class_names: Sequence[str],
    output_path: str | Path,
    title: str,
    normalize: bool = False,
    dpi: int = 300,
) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    if normalize:
        cm_display = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fmt = ".2f"
    else:
        cm_display = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 2.2), max(5, len(labels) * 1.8)))
    im = ax.imshow(cm_display, cmap="Blues")
    ax.set_xticks(range(len(labels)), class_names, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    threshold = cm_display.max() / 2 if cm_display.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm_display[i, j]
            ax.text(j, i, format(value, fmt), ha="center", va="center",
                    color="white" if value > threshold else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = Path(output_path)
    _savefig(fig, path, dpi=dpi)
    return path


def plot_confusion_grid(
    items: Mapping[str, Mapping[str, Sequence[int]]],
    labels: Sequence[int],
    class_names: Sequence[str],
    output_dir: str | Path,
    dpi: int = 300,
) -> dict[str, Path]:
    """Save individual absolute/normalized matrices and a comparative grid."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    names = list(items.keys())
    n = len(names)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))

    for normalize in (False, True):
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for i, name in enumerate(names):
            ax = axes[i // cols, i % cols]
            item = items[name]
            cm = confusion_matrix(item["y_true"], item["y_pred"], labels=list(labels))
            if normalize:
                display = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                fmt = ".2f"
            else:
                display = cm
                fmt = "d"
            im = ax.imshow(display, cmap="Blues")
            ax.set_xticks(range(len(labels)), class_names, rotation=20, ha="right", fontsize=8)
            ax.set_yticks(range(len(labels)), class_names, fontsize=8)
            ax.set_xlabel("Predicted", fontsize=9)
            ax.set_ylabel("True", fontsize=9)
            ax.set_title(name, fontsize=10)
            threshold = display.max() / 2 if display.size else 0
            for r in range(cm.shape[0]):
                for c in range(cm.shape[1]):
                    ax.text(c, r, format(display[r, c], fmt), ha="center", va="center",
                            fontsize=8, color="white" if display[r, c] > threshold else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        suffix = "normalized" if normalize else "absolute"
        path = out / f"confusion_matrices_{suffix}.png"
        fig.suptitle(f"Confusion matrices ({suffix})", fontsize=14)
        fig.tight_layout()
        _savefig(fig, path, dpi=dpi)
        paths[suffix] = path

    for name, item in items.items():
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        paths[f"individual_{safe}"] = plot_confusion_matrix(
            item["y_true"], item["y_pred"], labels, class_names,
            out / f"confusion_matrix_{safe}.png",
            title=f"Confusion matrix — {name}",
            normalize=False,
            dpi=dpi,
        )
    return paths


def plot_metrics_comparison(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    metrics: Sequence[str] | None = None,
    dpi: int = 300,
) -> Path:
    if metrics is None:
        metrics = ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"]
    plot_df = summary_df.set_index("model")[list(metrics)] * 100
    fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(plot_df.columns) + 3), 5.5))
    plot_df.plot(kind="bar", ax=ax, width=0.78)
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("Metric")
    ax.set_title("Model comparison on the validation split")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=2, fontsize=8)
    fig.tight_layout()
    path = Path(output_path)
    _savefig(fig, path, dpi=dpi)
    return path


def plot_error_examples(
    error_records: pd.DataFrame,
    output_dir: str | Path,
    class_to_idx: Mapping[str, int],
    max_examples_per_model: int = 8,
    dpi: int = 200,
) -> dict[str, Path]:
    """Plot representative misclassified images.

    ``error_records`` must contain columns: model, sample_id, true_label,
    prediction, image_path.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    labels, names = display_labels(class_to_idx, style="short")
    label_to_name = dict(zip(labels, names))

    for model, group in error_records.groupby("model", sort=False):
        records = group.head(max_examples_per_model)
        valid = records[records["image_path"].astype(str).ne("") & records["image_path"].notna()]
        if valid.empty:
            continue
        cols = min(4, len(valid))
        rows = int(np.ceil(len(valid) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for i, (_, row) in enumerate(valid.iterrows()):
            ax = axes[i // cols, i % cols]
            try:
                img = Image.open(row["image_path"]).convert("RGB")
                ax.imshow(img)
            except Exception:
                ax.text(0.5, 0.5, "Image unavailable", ha="center", va="center")
            true_name = label_to_name.get(int(row["true_label"]), str(row["true_label"]))
            pred_name = label_to_name.get(int(row["prediction"]), str(row["prediction"]))
            ax.set_title(f"{true_name} → {pred_name}", fontsize=9)
            ax.set_xlabel(Path(row["sample_id"]).name[:28], fontsize=7)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(model))
        fig.suptitle(f"Misclassification examples — {model}", fontsize=13)
        fig.tight_layout()
        path = out / f"error_examples_{safe}.png"
        _savefig(fig, path, dpi=dpi)
        paths[str(model)] = path
    return paths
