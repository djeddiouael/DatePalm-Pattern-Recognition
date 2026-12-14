# DatePalm-Recognition-Research

Research project on **robust and explainable recognition of date palm leaf
diseases and pests under real-field conditions** using Pattern Recognition,
Self-Supervised Learning, and Ensemble Methods.

## Research question

> Can self-supervised representations and ensemble learning improve the
> generalization and reliability of date palm leaf disease recognition
> under real-world conditions, compared with conventional supervised
> approaches?

## Context

- **Crop:** Date Palm (*Phoenix dactylifera*)
- **Region:** Biskra, Algeria
- **Classes:**
  - Healthy
  - White Cochineal
  - Brown Leaf Spot

## Dataset

The **Biskra Date Palm Leaf Image Dataset** (academic use).

- **Size:** ~2,659 images in the official split
  (train 1861 / validation 399 / test 399, 70/15/15, seed 42)
- **Split file:** `data/splits/split_70_15_15_seed42.json` (authoritative
  labels and sample IDs, `class_to_idx` included)
- **License:** Academic use only.

## Project phases

| Phase | Content | Deliverables |
|---|---|---|
| 1–2 | Dataset audit, integrity & leakage checks, classical baseline | `notebooks/dataset_audit.ipynb`, `notebooks/classical_baseline.ipynb`, `results/metrics/baseline_*` |
| 3 | LBP comparative study | `notebooks/lbp_comparative_study.ipynb`, `results/metrics/lbp_comparative/` |
| 4 | Supervised ResNet50 + self-supervised SimCLR | `notebooks/resnet50_supervised.ipynb`, `notebooks/simclr_self_supervised.ipynb`, `results/metrics/*_val_predictions.csv`, `*_val_features.npy`, `*_train_oof_predictions.csv` |
| **5–6** | **Ensemble learning + evaluation & analysis** — *DJEDDI Ouael* | `notebooks/data_validation.ipynb` → `test_evaluation.ipynb`, `config/`, `src/` (12 modules), `outputs/`, `docs/` |

Phase 5–6 combines the three base models (SVM+LBP, ResNet50, SimCLR)
through **hard voting** and a **leakage-safe stacking** ensemble (no base
model is retrained), then runs the unified evaluation: metrics, confusion
matrices, feature-space analysis (PCA/t-SNE), error analysis, and the
final test-split report.

## Key results — Phase 5–6

### Validation split (n = 399) — model selection

| Model / ensemble | Accuracy | Macro F1 |
|---|---:|---:|
| SVM + LBP | 0.9223 | 0.9203 |
| ResNet50 | 1.0000 | 1.0000 |
| SimCLR (optimized) | 1.0000 | 1.0000 |
| Hard voting | 1.0000 | 1.0000 |
| Stacking (Logistic Regression, one-hot OOF) | 1.0000 | 1.0000 |

### Test split (n = 399) — final stage, run once

| Model / ensemble | Accuracy | Macro F1 |
|---|---:|---:|
| SVM + LBP | 0.9023 | 0.9003 |
| ResNet50 | 0.9950 | 0.9950 |
| SimCLR (optimized) | 0.9950 | 0.9949 |
| **Hard voting** | **0.9975** | **0.9975** |
| **Stacking (LR, one-hot OOF)** | **0.9975** | **0.9975** |

Soft voting is skipped by design: no model exports class probabilities.

## Repository structure

```
.
├── README.md                     ← this file
├── LICENSE
├── requirements.txt              ← all project dependencies
├── .gitignore
│
├── data/
│   └── splits/
│       └── split_70_15_15_seed42.json   ← official 70/15/15 split
│
├── docs/                         ← Phase 5–6 documentation
│   ├── NOTEBOOKS_GUIDE.md        ← plain-language guide to each notebook
│   └── MISSING_DATA.md           ← input audit (what exists / what is missing)
│
├── config/
│   └── config.py                 ← paths, input specs, ensemble/analysis settings
│
├── src/                          ← Phase 5–6 pipeline modules
│   ├── environment.py            ← Colab / Kaggle / local path resolution
│   ├── data_loader.py            ← prediction & feature loading + alignment
│   ├── data_validation.py        ← integrity checks + validation reports
│   ├── prediction_alignment.py
│   ├── metrics.py
│   ├── individual_evaluation.py
│   ├── voting_ensemble.py        ← hard & soft voting
│   ├── stacking_ensemble.py      ← leakage-safe stacking (LR meta-model)
│   ├── feature_analysis.py       ← PCA / t-SNE / silhouette
│   ├── error_analysis.py
│   └── visualization.py
│
├── notebooks/                    ← all project notebooks (executed, with outputs)
│   ├── dataset_audit.ipynb            ┐
│   ├── classical_baseline.ipynb       │
│   ├── lbp_comparative_study.ipynb    ├─ Phases 1–4 (team stages)
│   ├── resnet50_supervised.ipynb   │
│   └── simclr_self_supervised.ipynb ┘
│   ├── data_validation.ipynb          ┐
│   ├── individual_evaluation.ipynb    │
│   ├── ensemble_learning.ipynb        │
│   ├── feature_analysis.ipynb         ├─ Phase 5–6 (DJEDDI Ouael)
│   ├── error_analysis_reporting.ipynb │
│   └── test_evaluation.ipynb          ┘  ← final test stage (run once)
│
├── outputs/                      ← generated metrics, figures, reports
│   ├── data_validation/ … test_evaluation/   ← per-notebook reports
│   ├── ensemble/                 ← validation voting + stacking artifacts
│   ├── ensemble_test/            ← test-split voting + stacking artifacts
│   ├── all_figures_contact_sheet.png
│   └── README.md                 ← outputs index
│
└── results/                      ← teammate stage outputs
    ├── metrics/                  ← baseline, LBP, ResNet50, SimCLR metrics
    │   └── ensemble_inputs/ ← prediction / feature / OOF exports
    ├── figures/
    └── checkpoints/
```

## Getting started

```bash
git clone https://github.com/yasserderbale/DatePalm-Recognition-Research.git
cd DatePalm-Recognition-Research
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then open the notebooks in Jupyter/Colab/Kaggle. Phase 5–6 notebooks are
self-contained: each re-runs the validation layer at startup. Execution
order for Phase 5–6: `01` → `06` (see `docs/NOTEBOOKS_GUIDE.md`).
Notebook `test_evaluation.ipynb` is the **final stage** — run once.

## Phase 5–6 details (DJEDDI Ouael — Master 2 I2A, UMBB)

- **Author:** DJEDDI Ouael — Master 2 I2A, UMBB (Faculty of Sciences,
  Computer Science Department)
- **Inputs:** official split JSON, per-model val/test predictions,
  feature matrices, and train OOF predictions — all under
  `results/metrics/ensemble_inputs/` (audit in
  `docs/MISSING_DATA.md`)
- **Safety rules:** test split used once for final evaluation only;
  stacking meta-model trained on train OOF only; positional alignment is
  always validated against `true_label`; missing inputs are reported,
  never fabricated
- **Docs:** `docs/NOTEBOOKS_GUIDE.md` (what each notebook does),
  `docs/MISSING_DATA.md` (input audit)

## Interactive platform (`demo/`)

A bilingual/trilingual Streamlit research platform lives in `demo/` —
see `demo/README.md`. It exposes dataset exploration, preprocessing,
feature-space analysis, model/ensemble evaluation, error analysis,
batch inference with a calibrated abstention gate, persistent history,
and a Research Transparency & Limitations page. Only the SVM+LBP model
has a runnable checkpoint in the repo; ResNet50/SimCLR inference stays
disabled until `.pth` weights are provided.

## License

See `LICENSE`.
