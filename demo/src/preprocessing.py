"""Preprocessing and feature extraction — exact ports of the training code.

Sources:
  - notebooks/classical_baseline.ipynb  (grayscale 128x128, HOG params)
  - notebooks/lbp_comparative_study.ipynb (spatial LBP, E2 4x4 grid)

Do not "simplify" these functions: the SVM was trained on exactly this
feature representation.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog, local_binary_pattern

# ---------------------------------------------------------------------------
# Constants — must match the training notebooks exactly
# ---------------------------------------------------------------------------

IMG_SIZE = (128, 128)  # grayscale resize used by the classical baseline

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "feature_vector": True,
}

LBP_P = 8
LBP_R = 1
LBP_METHOD = "uniform"

# E2 configuration: spatial LBP uniform on a 4x4 grid -> 16 cells x 10 bins
E2_GRID = (4, 4)
E2_N_BINS = LBP_P + 2  # 10

N_FEATURES = 8100 + 160  # 8260

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Grayscale 128x128 uint8 image, identical to the training pipeline."""
    image = ImageOps.exif_transpose(image)
    image = image.convert("L")
    image = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    return np.array(image, dtype=np.uint8)


def extract_hog(image: np.ndarray) -> np.ndarray:
    """HOG descriptor -> 8100-dim vector (9 orient, 8x8 cell, 2x2 block)."""
    return hog(image, **HOG_PARAMS)


def _histogrammes_spatiaux(
    carte: np.ndarray, grille: tuple[int, int], n_bins: int
) -> np.ndarray:
    """Per-cell normalized histograms flattened to a dense vector.

    Port of `histogrammes_spatiaux` from notebook 04 (cell 7); the sparse
    CSR wrapper is unnecessary for a single-image dense feature vector.
    """
    h, w = carte.shape
    gh, gw = grille
    assert h % gh == 0 and w % gw == 0
    bh, bw = h // gh, w // gw

    codes = carte.astype(np.int32)
    assert codes.min() >= 0 and codes.max() < n_bins

    blocs = (
        codes.reshape(gh, bh, gw, bw)
        .transpose(0, 2, 1, 3)
        .reshape(gh * gw, -1)
    )
    indices = blocs + np.arange(gh * gw)[:, None] * n_bins
    histogrammes = np.bincount(
        indices.ravel(), minlength=gh * gw * n_bins
    ).reshape(gh * gw, n_bins)
    histogrammes = histogrammes.astype(np.float32)
    histogrammes /= bh * bw
    return histogrammes.reshape(-1)


def extract_spatial_lbp_e2(image: np.ndarray) -> np.ndarray:
    """E2 spatial LBP: uniform P=8 R=1 on 4x4 grid -> 160 dims."""
    lbp_uniform = local_binary_pattern(image, P=LBP_P, R=LBP_R, method=LBP_METHOD)
    return _histogrammes_spatiaux(lbp_uniform, E2_GRID, E2_N_BINS)


def extract_features(image: np.ndarray) -> np.ndarray:
    """HOG + spatial LBP concatenation -> exactly 8260 float32 features."""
    features_hog = extract_hog(image)
    features_lbp = extract_spatial_lbp_e2(image)
    features = np.concatenate([features_hog, features_lbp]).astype(np.float32)
    if features.shape != (N_FEATURES,):
        raise RuntimeError(
            f"Feature dimension mismatch: {features.shape}, "
            f"expected {(N_FEATURES,)}"
        )
    return features
