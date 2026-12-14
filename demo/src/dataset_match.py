"""Dataset identity matching — is this upload a known dataset image?

Uses the index built by ``tools/build_dataset_index.py``
(``models/dataset_index.npz``): per-image MD5 of raw bytes, 64-bit average
perceptual hash, filename, split and class.

Match classes (mutually exclusive, most specific first):

- ``exact``      — MD5 of uploaded bytes equals a dataset file's MD5
                   (byte-identical file) OR ahash distance == 0
                   (visually identical pixels).
- ``near_dup``   — ahash distance <= calibrated near-duplicate threshold.
- ``similar``    — ahash distance <= calibrated similar threshold.
- ``external``   — no close dataset neighbour; may still be a valid leaf
                   photo (this check is INFORMATIONAL — it never rejects).

Honest limitations:
- aHash is a coarse global descriptor: crops, heavy edits or different
  lighting of the same scene can increase distance. "external" therefore
  does NOT mean "not a dataset image" with certainty.
- Matching is by visual similarity, not semantic identity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import image_utils, model_loader

INDEX_PATH = model_loader.MODELS_DIR / "dataset_index.npz"

MATCH_EXACT = "exact"
MATCH_NEAR_DUP = "near_dup"
MATCH_SIMILAR = "similar"
MATCH_EXTERNAL = "external"
MATCH_UNAVAILABLE = "unavailable"

SPLIT_NAMES = ["train", "val", "test"]


class DatasetIndexUnavailableError(RuntimeError):
    pass


def _hamming_uint64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance between two (n,) uint64 arrays, vectorized."""
    x = np.bitwise_xor(a, b)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


class DatasetIndex:
    """Loaded once (cached by caller) — hash table + metadata."""

    def __init__(self, path: Path | str = INDEX_PATH):
        path = Path(path)
        if not path.is_file():
            raise DatasetIndexUnavailableError(
                f"Dataset index missing: {path.name}. "
                "Run demo/tools/build_dataset_index.py."
            )
        d = np.load(path, allow_pickle=False)
        self.ahash = d["ahash"]
        self.md5 = d["md5"]
        self.filename = d["filename"]
        self.split_idx = d["split_idx"]
        self.class_idx = d["class_idx"]
        self.width = d["width"]
        self.height = d["height"]
        self.thresholds = json.loads(str(d["thresholds_json"]))
        self.samples = json.loads(str(d["samples_json"]))
        self.n = int(self.thresholds.get("n_indexed", len(self.ahash)))

    def match(self, image_bytes: bytes) -> dict[str, Any]:
        """Match uploaded bytes against the dataset index."""
        md5_hex = hashlib.md5(image_bytes).hexdigest()
        img = image_utils.decode_image(image_bytes)
        h = np.uint64(image_utils.ahash64(img))

        # exact MD5 hit first (byte-identical file)
        md5_hits = np.nonzero(self.md5 == md5_hex)[0]
        if len(md5_hits):
            i = int(md5_hits[0])
            return self._hit(i, MATCH_EXACT, 0, via="md5")

        # ahash distances to all indexed images
        d = _hamming_uint64(self.ahash, np.full(len(self.ahash), h, dtype=np.uint64))
        i = int(d.argmin())
        dist = int(d[i])

        thr = self.thresholds
        if dist == 0:
            return self._hit(i, MATCH_EXACT, dist, via="ahash")
        if dist <= thr["ahash_near_dup_bits"]:
            return self._hit(i, MATCH_NEAR_DUP, dist)
        if dist <= thr["ahash_similar_bits"]:
            return self._hit(i, MATCH_SIMILAR, dist)
        return {
            "status": MATCH_EXTERNAL,
            "distance_bits": dist,
            "nearest_filename": str(self.filename[i]),
            "nearest_split": SPLIT_NAMES[int(self.split_idx[i])],
            "nearest_class_idx": int(self.class_idx[i]),
        }

    def _hit(self, i: int, status: str, dist: int, via: str = "ahash") -> dict[str, Any]:
        return {
            "status": status,
            "distance_bits": dist,
            "via": via,
            "filename": str(self.filename[i]),
            "split": SPLIT_NAMES[int(self.split_idx[i])],
            "class_idx": int(self.class_idx[i]),
        }

    def dataset_dimensions(self) -> dict[str, Any]:
        """Width/height statistics of the indexed dataset images."""
        w, h = self.width, self.height
        return {
            "n": int(len(w)),
            "width_min": int(w.min()), "width_max": int(w.max()),
            "width_mean": round(float(w.mean()), 1),
            "width_median": float(np.median(w)),
            "height_min": int(h.min()), "height_max": int(h.max()),
            "height_mean": round(float(h.mean()), 1),
            "height_median": float(np.median(h)),
        }

    def split_filenames(self, split: str) -> set[str]:
        si = SPLIT_NAMES.index(split)
        return {str(f) for f, s in zip(self.filename, self.split_idx) if int(s) == si}
