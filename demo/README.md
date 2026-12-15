# DatePalm AI — Interactive Demo

Professional Streamlit application for the **Biskra Date Palm Leaf** disease
classification research project (Master 2 — Intelligence Artificielle
Appliquée). Upload a leaf image and get a real prediction from the trained
models — plus a full interactive view of the research: dataset statistics,
feature-space embeddings, model performance, confusion matrices, error
analysis, ensembles, batch analysis, history, and training experiments.

**Classes:** Brown Leaf Spot · Healthy · White Cochineal

> Academic research prototype — not a certified agricultural diagnostic
> system.

## Pages

The whole interface is **trilingual — Français (default) / English /
العربية** — selectable in the sidebar (RTL layout is applied automatically in
Arabic). Light/dark themes with automatic `prefers-color-scheme` detection
and a persisted toggle. All strings live in `src/i18n.py` + `src/i18n_fr.py`;
abstention reasons are emitted as codes and translated in the UI.

| Page | Content |
|---|---|
| Home | Real-time system monitoring dashboard: model health, artifact checklist, live session activity, alerts |
| Disease Detection | Upload → validation gate → dataset matching → real SVM+LBP inference + preprocessing pipeline visualization |
| Batch Analysis | Multi-image upload; per-image validation, dataset match, gate status, predictions, filterable results, CSV export |
| Live Comparison | Run all available models on one image, compare outputs |
| Dataset Explorer | Official split distributions, class balance, cleaning report, file integrity, image dimensions, sample gallery, interactive filters |
| Feature Space | Interactive PCA / t-SNE embeddings, PCA scree plot, per-visualization scientific explanations |
| Model Performance | Test-split metrics, radar chart, per-class F1, confusion matrices, classification reports, SVM margin analysis |
| Ensembles | Hard voting & stacking metrics, probability distributions, base-model agreement analysis |
| Error Analysis | Confusion pairs, per-class error rates, misclassified samples, cross-model error overlap |
| Experiments | ResNet50 training curves, LBP comparative study, learning curves |
| History | Persistent SQLite log of every analysis (file, model, prediction, gate status, match, latency) |
| Transparency | Research Transparency & Limitations — verified facts vs assumptions vs unavailable info |
| About / Technical Info | Project description, pipeline specs, class mapping |

## Structure

```
demo/
├── app.py               # entry point — st.navigation multipage app
├── pages/               # one module per page
├── src/
│   ├── inference.py     # prediction orchestration (real inference only)
│   ├── abstention.py    # validation gate: validity + OOD + uncertainty
│   ├── dataset_match.py # perceptual-hash dataset identity matching
│   ├── history.py       # SQLite analysis history
│   ├── activity.py      # live session activity counters
│   ├── preprocessing.py # exact training preprocessing (128×128 gray, HOG+LBP)
│   ├── model_loader.py  # artifacts, class map, availability status
│   ├── image_utils.py   # upload validation / decoding
│   ├── data_access.py   # read-only access to repo experiment outputs
│   ├── i18n.py          # EN + AR strings + language dispatch (FR default)
│   ├── i18n_fr.py       # French string dictionary
│   └── ui.py            # shared stylesheet, theme toggle, components
├── assets/styles.css    # design system (light + dark)
├── assets/samples/      # 9 real dataset images (3 per class) for display
├── models/
│   ├── E2_SVM.joblib              # SVM+LBP pipeline (~58 MB)
│   ├── calibration_svm_lbp.npz    # abstention reference features + thresholds (~11 MB)
│   └── dataset_index.npz          # pHash/MD5 index of 2,659 archive images (~0.1 MB)
├── data/history.db      # SQLite analysis history (created at runtime)
├── tools/
│   ├── build_calibration.py       # rebuilds the calibration artifact (validation only)
│   └── build_dataset_index.py     # rebuilds the dataset hash index + samples
├── requirements.txt
└── README.md
```

## Dataset identity matching

`tools/build_dataset_index.py` scans the raw dataset ZIPs once and stores a
compact index (`models/dataset_index.npz`): per-image MD5, 64-bit average
perceptual hash (aHash), filename, split and class — plus width/height stats
and 9 extracted sample images. At inference time an upload is classified as:

| Status | Meaning |
|---|---|
| `exact` | byte-identical (MD5) or visually identical (aHash distance 0) |
| `near_dup` | aHash distance ≤ 8 bits (LOO-calibrated) |
| `similar` | aHash distance ≤ 15 bits |
| `external` | no close neighbour — **informational only, never rejects** |

Matching answers "is this a known dataset image, and which split?" — it does
NOT decide suitability. The abstention gate remains the authority on whether
a prediction is shown.

## Abstention (reject option)

The system **never forces a classification**. Every upload passes a
validation gate before the classifier runs:

| Gate | Method | Threshold source |
|---|---|---|
| Validity | decodability, extension, min 96 px, non-blank content | deterministic |
| Domain (OOD) | 1-NN distance in scaler-transformed HOG+LBP space vs 399 validation reference features | 95th / 99th percentile of validation leave-one-out distances |
| Uncertainty | SVC `decision_function` margin (distance-to-boundary — **not** a probability) | 5th / 1st percentile of validation margins |

- `ACCEPTED` → disease class shown. `UNCERTAIN` / `REJECTED` →
  *"Classification not performed"* with explicit reasons.
- Calibration used **validation data only**; test labels were never touched.
- Limitations: the reference set is the validation split, not the full
  dataset; kNN distance catches gross domain shift but subtle OOD cases may
  pass — perfect OOD detection is not claimed.
- Rebuild the artifact with `python tools/build_calibration.py` (requires
  the raw dataset ZIPs; it verifies reproduction of stored validation
  predictions first — currently 398/399 agreement).

## Models

| Model | Status | Notes |
|---|---|---|
| SVM + LBP (E2) | ✅ Live | `StandardScaler → SVC(RBF, C=10)` on 8,260 HOG+spatial-LBP features. No probabilities (`probability=False`). |
| ResNet50 | ✅ Live | `resnet50_finetuned_best.pth` (~94 MB, Git LFS). ImageNet normalization, 256→224 crop, real softmax probabilities. |
| SimCLR | ✅ Live | `simclr_finetuned_best.pth` (~94 MB, Git LFS) — ResNet50 encoder + Linear(2048→3). Real softmax probabilities. |

Deep checkpoints are stored with **Git LFS** (`demo/models/*.pth` in
`.gitattributes`) — clone with `git lfs install` first. Both models share
the domain gate (validity + quality + kNN OOD distance) and the perceptual
dataset match: an `external` image is never classified by any model.

All charts/tables on the research pages use **real exported artifacts**
(`outputs/`, `results/metrics/`, `data/splits/`). Validation/test prediction
CSVs are used only for *historical analysis pages* — never as live
predictions on uploaded images.

## Run locally

```bash
cd demo
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app defaults to **French**; switch to English or العربية in the sidebar.

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. share.streamlit.io → **New app** → select repo.
3. **Main file:** `demo/app.py` · **Requirements:** `demo/requirements.txt`.
4. Deploy — the `*.streamlit.app` URL is public.

### Notes & limitations

- `demo/models/` ships all three checkpoints (~250 MB total): `E2_SVM.joblib`
  as a regular blob, the two `.pth` files via **Git LFS**. Streamlit Cloud
  supports LFS; the first build installs CPU-only torch (~200 MB) so it is
  slower than before.
- CPU-only is sufficient: SVM+LBP ≈ 0.3–0.5 s/image, ResNet50/SimCLR ≈ 1–2 s
  on CPU after the one-time model load (~10 s).
- Apps sleep after inactivity; first load is slow (torch import + model
  weights).
- `demo/assets/test_cases/` contains ready-made inputs for the jury demo:
  `in_domain_dataset_sample.jpg` (exact match → classified),
  `external_nonleaf.jpg` (OOD-rejected), `corrupted_truncated.jpg` and
  `corrupted_too_small.jpg` (rejected), `not_an_image.jpg` (invalid).
- `demo/data/history.db` is a local runtime artefact (SQLite); it is not
  required for the app to run.

## Disclaimer

Academic research prototype — not a certified agricultural diagnostic
system. See the **Transparency** page for verified facts vs assumptions vs
unavailable information.
