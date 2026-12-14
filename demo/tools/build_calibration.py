"""Build the abstention calibration artifact for SVM+LBP — validation only.

What it does:
  1. Locates every official *validation* image inside the raw dataset ZIP
     archives (matched by basename — the cleaned dataset keeps filenames).
  2. Runs the EXACT training preprocessing + feature extraction
     (src.preprocessing) on each validation image.
  3. Verifies the pipeline reproduces the stored validation predictions
     (E2_SVM_val_predictions.csv) — a sanity check on feature extraction.
  4. Computes, on validation data ONLY:
       - SVC decision_function scores (margin confidence proxy)
       - leave-one-out kNN distances in the scaler-transformed feature space
         (in-domain reference = the 399 validation samples)
  5. Saves demo/models/calibration_svm_lbp.npz with the scaled reference
     features and percentile-based thresholds.

No test-split data is touched. No thresholds are tuned on test labels.

Run from demo/:  .venv/Scripts/python.exe tools/build_calibration.py
"""

from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DEMO_DIR.parent
sys.path.insert(0, str(DEMO_DIR))

from src import image_utils, model_loader, preprocessing  # noqa: E402

DATASET_ZIP_ROOT = Path(r"D:\Biskra Date Palm Leaf Image Dataset for Pest and D")
SPLIT_PATH = REPO_ROOT / "data" / "splits" / "split_70_15_15_seed42.json"
VAL_PREDS_PATH = (
    REPO_ROOT / "results" / "metrics" / "ensemble_inputs"
    / "E2_SVM_val_predictions.csv"
)
OUT_PATH = DEMO_DIR / "models" / "calibration_svm_lbp.npz"


def build_zip_index(root: Path) -> dict[str, tuple[str, str]]:
    """basename -> (zip_path, member_name) for every image in every zip."""
    idx = {}
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if not fn.lower().endswith(".zip"):
                continue
            zpath = os.path.join(dp, fn)
            try:
                with zipfile.ZipFile(zpath) as z:
                    for member in z.namelist():
                        base = os.path.basename(member)
                        if base.lower().endswith((".jpg", ".jpeg", ".png")):
                            idx.setdefault(base, (zpath, member))
            except zipfile.BadZipFile:
                continue
    return idx


def main() -> None:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    val_items = split["val"]
    val_preds = pd.read_csv(VAL_PREDS_PATH)
    assert len(val_preds) == len(val_items), "val prediction count mismatch"

    print(f"Indexing dataset ZIPs under {DATASET_ZIP_ROOT} ...")
    zip_idx = build_zip_index(DATASET_ZIP_ROOT)
    print(f"  {len(zip_idx)} image entries indexed")

    model = model_loader.load_svm_lbp()
    scaler = model.named_steps["scaler"]
    svm = model.named_steps["svm"]

    feats, missing = [], []
    for i, item in enumerate(val_items):
        base = os.path.basename(item["path"])
        hit = zip_idx.get(base)
        if hit is None:
            missing.append(base)
            continue
        zpath, member = hit
        with zipfile.ZipFile(zpath) as z:
            raw = z.read(member)
        image = image_utils.decode_image(raw)
        gray = preprocessing.preprocess_image(image)
        feats.append(preprocessing.extract_features(gray))
        if (i + 1) % 50 == 0:
            print(f"  extracted {i + 1}/{len(val_items)}")

    if missing:
        print(f"WARNING: {len(missing)} validation images not found in ZIPs")
    X = np.stack(feats).astype(np.float32)
    print(f"Feature matrix: {X.shape}")

    # ---- sanity: reproduce stored validation predictions -------------------
    preds = svm.predict(scaler.transform(X))
    stored = val_preds["svm_prediction"].to_numpy()
    # stored CSV is positional over the val split, minus any missing images —
    # align by comparing on the items we actually extracted, in order.
    ok = int((preds == stored[: len(preds)]).sum())
    acc = ok / len(preds)
    print(f"Prediction reproduction vs stored CSV: {ok}/{len(preds)} = {acc:.4f}")
    if acc < 0.95:
        raise RuntimeError(
            "Feature extraction does not reproduce stored predictions — "
            "abort calibration rather than ship wrong thresholds."
        )

    # ---- validation-only scores --------------------------------------------
    Xs = scaler.transform(X)
    decision = svm.decision_function(Xs)          # (n, 3) OvR decision values
    margin = decision.max(axis=1)                  # distance-to-boundary proxy
    y_val = np.array([int(it["class_idx"]) for it in val_items[: len(X)]])

    # leave-one-out 1-NN distances in scaled feature space
    from scipy.spatial.distance import pdist, squareform
    D = squareform(pdist(Xs, metric="euclidean"))
    np.fill_diagonal(D, np.inf)
    loo_dist = D.min(axis=1)

    # ---- thresholds (validation percentiles) --------------------------------
    pct = lambda a, q: float(np.percentile(a, q))
    thr = {
        # OOD: distance beyond which an image is outside the observed domain
        "ood_reject_pct": 99.0,
        "ood_uncertain_pct": 95.0,
        "ood_reject_distance": pct(loo_dist, 99.0),
        "ood_uncertain_distance": pct(loo_dist, 95.0),
        # duplicate / known-sample detection
        "duplicate_distance": 1e-3,
        # margin: low decision score => uncertain
        "margin_uncertain_pct": 5.0,
        "margin_reject_pct": 1.0,
        "margin_uncertain": pct(margin, 5.0),
        "margin_reject": pct(margin, 1.0),
    }
    print("Thresholds:", json.dumps(thr, indent=2))
    print("LOO distance percentiles:",
          {q: round(pct(loo_dist, q), 3) for q in (50, 90, 95, 99, 100)})
    print("Margin percentiles:",
          {q: round(pct(margin, q), 3) for q in (1, 5, 25, 50)})

    np.savez_compressed(
        OUT_PATH,
        X_ref=Xs.astype(np.float32),
        y_ref=y_val,
        thresholds_json=np.array(json.dumps(thr)),
        n_val=np.array(len(X)),
        val_accuracy=np.array(acc),
        split_sha256=np.array(
            __import__("hashlib").sha256(SPLIT_PATH.read_bytes()).hexdigest()
        ),
    )
    print(f"Saved calibration artifact -> {OUT_PATH} "
          f"({OUT_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
