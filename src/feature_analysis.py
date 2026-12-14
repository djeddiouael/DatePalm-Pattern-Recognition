"""Feature-space analysis: PCA, t-SNE, and cross-model comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config.config import PhaseConfig
from src.data_loader import LoadedFeature
from src.visualization import display_labels, short_class_name


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def _check_alignment(features: Mapping[str, LoadedFeature], reference_ids: np.ndarray) -> None:
    for name, feat in features.items():
        if feat.sample_ids is None:
            raise ValueError(f"{name}: feature sample IDs are required for comparative analysis")
        if len(feat.sample_ids) != len(reference_ids) or not np.array_equal(feat.sample_ids.astype(str), reference_ids.astype(str)):
            raise ValueError(f"{name}: feature sample IDs do not match the reference feature set")


def _pca_transform(X: np.ndarray, n_components: int, random_state: int):
    n_components = int(max(2, min(n_components, X.shape[0] - 1, X.shape[1])))
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=random_state)
    Z = pca.fit_transform(X)
    return pca, Z


def _tsne_transform(Z: np.ndarray, perplexity: float, random_state: int) -> np.ndarray:
    n = Z.shape[0]
    if n < 3:
        raise ValueError("t-SNE requires at least 3 samples")
    p = float(min(perplexity, max(2.0, (n - 1) / 3.0)))
    tsne = TSNE(
        n_components=2,
        perplexity=p,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )
    return tsne.fit_transform(Z)


def _scatter(ax, Z, y, labels, names, title, highlight_mask=None):
    label_list = list(labels)
    for pos, cls in enumerate(label_list):
        mask = y == cls
        if highlight_mask is not None:
            mask = mask & highlight_mask
        if not np.any(mask):
            continue
        ax.scatter(Z[mask, 0], Z[mask, 1], s=18, alpha=0.8, label=names[pos])
    if highlight_mask is not None:
        err = ~highlight_mask
        if np.any(err):
            ax.scatter(Z[err, 0], Z[err, 1], s=35, facecolors="none", edgecolors="black", linewidths=0.8, label="Error")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend(fontsize=7, frameon=False)


def analyze_one_feature_set(
    name: str,
    feature: LoadedFeature,
    y_true: np.ndarray,
    class_to_idx: Mapping[str, int],
    cfg: PhaseConfig,
    output_dir: Path,
    correctness: np.ndarray | None = None,
) -> dict:
    out = output_dir / _safe(name)
    out.mkdir(parents=True, exist_ok=True)
    X = feature.matrix.astype(np.float32)
    labels, names = display_labels(class_to_idx, style="short")
    labels = np.asarray(labels)
    y = np.asarray(y_true, dtype=np.int64)

    pca, Z_pca = _pca_transform(X, cfg.pca_components, cfg.random_state)
    variance = pca.explained_variance_ratio_
    pd.DataFrame(
        {
            "component": [f"PC{i+1}" for i in range(len(variance))],
            "explained_variance_ratio": variance,
            "cumulative_explained_variance_ratio": np.cumsum(variance),
        }
    ).to_csv(out / "pca_explained_variance.csv", index=False)

    n_tsne_components = min(cfg.tsne_input_components, Z_pca.shape[1])
    Z_tsne_input = StandardScaler().fit_transform(Z_pca[:, :n_tsne_components])
    Z_tsne = _tsne_transform(Z_tsne_input, cfg.tsne_perplexity, cfg.random_state)

    pd.DataFrame(Z_pca[:, :2], columns=["PC1", "PC2"]).assign(sample_id=feature.sample_ids, true_label=y).to_csv(
        out / "pca_2d.csv", index=False
    )
    pd.DataFrame(Z_tsne, columns=["tSNE1", "tSNE2"]).assign(sample_id=feature.sample_ids, true_label=y).to_csv(
        out / "tsne_2d.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(7, 5.5))
    _scatter(ax, Z_pca[:, :2], y, labels, names, f"{name} — PCA")
    fig.tight_layout()
    fig.savefig(out / "pca_2d.png", dpi=cfg.figure_dpi, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    _scatter(ax, Z_tsne, y, labels, names, f"{name} — t-SNE")
    fig.tight_layout()
    fig.savefig(out / "tsne_2d.png", dpi=cfg.figure_dpi, bbox_inches="tight")
    plt.close(fig)

    if correctness is not None:
        correct = np.asarray(correctness, dtype=bool)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        _scatter(axes[0], Z_pca[:, :2], y, labels, names, f"{name} — PCA (errors highlighted)", highlight_mask=correct)
        _scatter(axes[1], Z_tsne, y, labels, names, f"{name} — t-SNE (errors highlighted)", highlight_mask=correct)
        fig.tight_layout()
        fig.savefig(out / "embedding_errors.png", dpi=cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)

    silhouette_input = Z_pca[:, : min(10, Z_pca.shape[1])]
    silhouette = float(silhouette_score(silhouette_input, y)) if len(set(y.tolist())) > 1 and Z_pca.shape[0] > len(set(y.tolist())) else float("nan")
    summary = {
        "model": name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "pca_components": int(Z_pca.shape[1]),
        "variance_pc1": float(variance[0]),
        "variance_pc2": float(variance[1]) if len(variance) > 1 else float("nan"),
        "variance_first10": float(np.sum(variance[: min(10, len(variance))])),
        "silhouette_pca10": silhouette,
        "tsne_perplexity": float(min(cfg.tsne_perplexity, max(2.0, (X.shape[0] - 1) / 3.0))),
        "alignment_method": feature.alignment_method,
        "source": str(feature.path),
    }
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def compare_feature_spaces(
    features: Mapping[str, LoadedFeature],
    y_true: np.ndarray,
    class_to_idx: Mapping[str, int],
    cfg: PhaseConfig,
    output_dir: Path,
) -> dict:
    """Compare available feature representations without assuming equal samples."""

    if len(features) < 2:
        return {"status": "not_enough_features", "available": list(features)}
    first = next(iter(features.values()))
    _check_alignment(features, first.sample_ids)

    summaries = []
    for name, feat in features.items():
        X = feat.matrix.astype(np.float32)
        pca, Z = _pca_transform(X, min(cfg.pca_components, 50), cfg.random_state)
        n_comp = min(10, Z.shape[1])
        sil = float(silhouette_score(Z[:, :n_comp], y_true)) if len(set(y_true.tolist())) > 1 else float("nan")
        summaries.append(
            {
                "model": name,
                "n_features": int(X.shape[1]),
                "pc1_variance": float(pca.explained_variance_ratio_[0]),
                "pc2_variance": float(pca.explained_variance_ratio_[1]) if len(pca.explained_variance_ratio_) > 1 else float("nan"),
                "first10_variance": float(np.sum(pca.explained_variance_ratio_[:n_comp])),
                "silhouette_pca10": sil,
            }
        )
    df = pd.DataFrame(summaries)
    df.to_csv(output_dir / "feature_space_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    df.set_index("model")[["pc1_variance", "pc2_variance"]].plot(kind="bar", ax=axes[0])
    axes[0].set_title("PCA variance explained")
    axes[0].set_ylabel("Ratio")
    axes[0].grid(axis="y", alpha=0.3)
    df.set_index("model")[["silhouette_pca10"]].plot(kind="bar", ax=axes[1])
    axes[1].set_title("Class separability (PCA-10 silhouette)")
    axes[1].set_ylabel("Silhouette")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_space_comparison.png", dpi=cfg.figure_dpi, bbox_inches="tight")
    plt.close(fig)
    return {"status": "completed", "comparison": summaries}


def run_feature_analysis(
    features: Mapping[str, LoadedFeature],
    y_true: np.ndarray,
    class_to_idx: Mapping[str, int],
    cfg: PhaseConfig,
    output_dir: str | Path,
    correctness: Mapping[str, np.ndarray] | None = None,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not features:
        raise ValueError("No feature matrices are available")
    reference = next(iter(features.values()))
    _check_alignment(features, reference.sample_ids)

    summaries = []
    for name, feat in features.items():
        corr = correctness.get(name) if correctness else None
        summaries.append(analyze_one_feature_set(name, feat, y_true, class_to_idx, cfg, out, correctness=corr))
    comparison = compare_feature_spaces(features, y_true, class_to_idx, cfg, out)
    pd.DataFrame(summaries).to_csv(out / "feature_analysis_summary.csv", index=False)
    return {"summaries": summaries, "comparison": comparison, "output_dir": out}
