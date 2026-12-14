"""Build the dataset identity index — perceptual hashes + split metadata.

What it does:
  1. Locates every official split image (train/val/test) inside the raw
     dataset ZIP archives on the local data drive (matched by basename —
     the cleaned dataset keeps filenames).
  2. For each image computes:
       - MD5 of the raw file bytes      -> "exact file match"
       - 64-bit average perceptual hash -> "visually identical / near-duplicate"
       - pixel width / height           -> dataset dimension statistics
       - split assignment + class_idx   -> provenance of a matched upload
  3. Calibrates a "similar image" threshold from the dataset's own
     nearest-neighbour hash distances (leave-one-out, no external data).
  4. Extracts 3 representative sample images per class into
     demo/assets/samples/ for the Dataset Explorer gallery.
  5. Saves demo/models/dataset_index.npz.

Run from demo/:  .venv/Scripts/python.exe tools/build_dataset_index.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

DEMO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DEMO_DIR.parent
sys.path.insert(0, str(DEMO_DIR))

DATASET_ZIP_ROOT = Path(r"D:\Biskra Date Palm Leaf Image Dataset for Pest and D")
SPLIT_PATH = REPO_ROOT / "data" / "splits" / "split_70_15_15_seed42.json"
OUT_PATH = DEMO_DIR / "models" / "dataset_index.npz"
SAMPLES_DIR = DEMO_DIR / "assets" / "samples"
N_SAMPLES_PER_CLASS = 3

SPLIT_NAMES = ["train", "val", "test"]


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


def ahash64(img: Image.Image) -> int:
    """64-bit average hash: 8x8 grayscale, bit = pixel > image mean."""
    g = img.convert("L").resize((8, 8), Image.BILINEAR)
    px = np.asarray(g, dtype=np.float32)
    bits = (px > px.mean()).astype(np.uint8)
    v = 0
    for row in bits:
        for b in row:
            v = (v << 1) | int(b)
    return v


def hamming(a: np.ndarray, b: int) -> np.ndarray:
    return np.unpackbits(
        (a ^ np.uint64(b)).view(np.uint8).reshape(-1, 8), axis=1
    ).sum(axis=1)


def main() -> None:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    items = []
    for si, name in enumerate(SPLIT_NAMES):
        for it in split[name]:
            items.append({**it, "split_idx": si, "split": name})
    print(f"{len(items)} official split images "
          f"(train={len(split['train'])} val={len(split['val'])} test={len(split['test'])})")

    print(f"Indexing dataset ZIPs under {DATASET_ZIP_ROOT} ...")
    zip_idx = build_zip_index(DATASET_ZIP_ROOT)
    print(f"  {len(zip_idx)} image entries indexed")

    hashes, md5s, names, splits, classes, widths, heights = [], [], [], [], [], [], []
    missing = []
    sample_picked: dict[int, list[tuple[str, bytes]]] = {0: [], 1: [], 2: []}

    for i, item in enumerate(items):
        base = os.path.basename(item["path"])
        hit = zip_idx.get(base)
        if hit is None:
            missing.append(base)
            continue
        zpath, member = hit
        with zipfile.ZipFile(zpath) as z:
            raw = z.read(member)
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except Exception:
            missing.append(base)
            continue
        w, h = img.size
        hashes.append(ahash64(img))
        md5s.append(hashlib.md5(raw).hexdigest())
        names.append(base)
        splits.append(int(item["split_idx"]))
        classes.append(int(item["class_idx"]))
        widths.append(w)
        heights.append(h)

        # pick first N samples per class for the gallery
        ci = int(item["class_idx"])
        if len(sample_picked[ci]) < N_SAMPLES_PER_CLASS and item["split"] == "val":
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=88)
            sample_picked[ci].append((base, buf.getvalue()))

        if (i + 1) % 500 == 0:
            print(f"  processed {i + 1}/{len(items)}")

    if missing:
        print(f"WARNING: {len(missing)} split images not decodable/found in ZIPs")

    H = np.array(hashes, dtype=np.uint64)
    print(f"Hash matrix: {H.shape}")

    # ---- calibrate "similar" threshold: LOO nearest-neighbour ahash distance -
    print("Calibrating similarity threshold (leave-one-out nearest neighbour) ...")
    # vectorized hamming via bit tricks on chunks to bound memory
    n = len(H)
    loo = np.empty(n, dtype=np.int32)
    for s in range(0, n, 256):
        e = min(s + 256, n)
        chunk = H[s:e]
        # xor broadcast: (chunk, H) -> uint64 -> unpack bits -> sum
        x = np.bitwise_xor(chunk[:, None], H[None, :])
        d = np.unpackbits(x.view(np.uint8).reshape(e - s, n, 8), axis=2).sum(axis=2)
        for r in range(e - s):
            d[r, s + r] = 1 << 30
        loo[s:e] = d.min(axis=1)
    pct = lambda q: float(np.percentile(loo, q))
    thr_similar = pct(95.0)   # 95% of dataset self-matches are below this
    thr_near_dup = pct(50.0)
    print(f"  LOO ahash distance percentiles: p50={pct(50):.0f} "
          f"p95={pct(95):.0f} p99={pct(99):.0f} max={loo.max()}")
    print(f"  -> similar threshold = {thr_similar:.0f} bits, "
          f"near-duplicate threshold = {thr_near_dup:.0f} bits")

    # ---- write sample images ----------------------------------------------
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    class_names = ["brown_leaf_spot", "healthy", "white_cochineal"]
    samples_meta = {}
    for ci, lst in sample_picked.items():
        for j, (base, data) in enumerate(lst):
            fname = f"{class_names[ci]}_{j + 1}.jpg"
            (SAMPLES_DIR / fname).write_bytes(data)
            samples_meta[fname] = {"class_idx": ci, "source_name": base}
    print(f"Wrote {len(samples_meta)} sample images -> {SAMPLES_DIR}")

    np.savez_compressed(
        OUT_PATH,
        ahash=H,
        md5=np.array(md5s),
        filename=np.array(names),
        split_idx=np.array(splits, dtype=np.int8),
        class_idx=np.array(classes, dtype=np.int8),
        width=np.array(widths, dtype=np.int32),
        height=np.array(heights, dtype=np.int32),
        thresholds_json=np.array(json.dumps({
            "ahash_similar_bits": thr_similar,
            "ahash_near_dup_bits": thr_near_dup,
            "loo_p50": pct(50.0), "loo_p95": pct(95.0), "loo_p99": pct(99.0),
            "loo_max": float(loo.max()),
            "n_indexed": int(n),
        })),
        samples_json=np.array(json.dumps(samples_meta)),
        split_sha256=np.array(
            hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest()
        ),
    )
    print(f"Saved dataset index -> {OUT_PATH} "
          f"({OUT_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
