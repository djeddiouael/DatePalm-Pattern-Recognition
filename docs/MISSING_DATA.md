# Missing / required inputs audit

This file records the inputs that the Phase 5–6 (Ensemble Learning & Evaluation) pipeline can consume and the
inputs that are still required for a complete three-model ensemble. Paths are
suggestions; the loader searches `results_root`, `repo_root`, `data_root`, and
`/kaggle/input` for the candidate names defined in `config/config.py`.

**Update:** commit `808ee04` ("Add Member 4B Ensemble files") added
`results/metrics/ensemble_inputs/` with validation predictions, ResNet50
features, and train OOF predictions for all three models. All of them were
verified to align row-by-row with the official split
(`split_70_15_15_seed42.json`): `true_label` sequences match exactly.

## Authoritative split

- `data/splits/split_70_15_15_seed42.json` — present in the repository.
  Provides `class_to_idx`, train/val/test `path` + `class_idx`.

## Validation predictions

| Model | File used | Status | Notes |
|---|---|---|---|
| `svm_lbp` | `results/metrics/ensemble_inputs/E2_SVM_val_predictions.csv` (`true_label`, `svm_prediction`) | **Present** | 399 rows, true labels verified against val split |
| `resnet50` | `results/metrics/ensemble_inputs/resnet50_val_predictions.csv` (`true_label`, `resnet50_prediction`) | **Present** | 399 rows, true labels verified |
| `simclr` | `results/metrics/ensemble_inputs/simclr_optimized_val_predictions.csv` (`true_label`, `simclr_prediction`) | **Present** | identical to `results/metrics/simclr_optimized_val_predictions.csv` |

All three files embed `true_label`, so alignment is validated positionally
against the official split (`positional_true_label_validated`). None contains
`sample_id` columns; see "Sample identifiers" below.

### Probabilities — still missing

Soft voting requires class-probability columns (`prob_0`, `prob_1`, `prob_2`
or class-name equivalents) for **every** selected model. None of the
`ensemble_inputs` prediction files contains probabilities, so soft
voting will be skipped with an explicit report. To enable it, re-export each
model's validation predictions with `predict_proba`/softmax columns.

### Sample identifiers — optional improvement

None of the prediction files contains `sample_id`. Alignment is currently
safe because `true_label` sequences were verified against the split, but
adding `sample_id` (`Class_Name/file.ext`) to future exports would make the
alignment fully explicit.

## Validation feature matrices

| Model | File used | Status |
|---|---|---|
| `simclr` | `results/metrics/ensemble_inputs/simclr_optimized_val_features.npy` (399×2048) | **Present** (also at `results/metrics/`) |
| `resnet50` | `results/metrics/ensemble_inputs/resnet50_val_features.npy` (399×2048) | **Present** |
| `svm_lbp` | `results/checkpoints/features_hog_lbp.npz` (`X_val`) | **Present** |

## Stacking out-of-fold inputs — now present

Leakage-safe stacking requires **train out-of-fold** predictions for each
base model. The Member-4B export provides them under
`results/metrics/ensemble_inputs/`:

- `E2_SVM_train_oof_predictions.csv` (`true_label`, `svm_oof_prediction`, 1861 rows)
- `resnet50_train_oof_predictions.csv` (`true_label`, `resnet50_oof_prediction`, 1861 rows)
- `simclr_train_oof_predictions.csv` (`true_label`, `simclr_oof_prediction`, 1861 rows)

All three were verified row-by-row against the official **train** split.
Filenames contain `oof`, satisfying the OOF certification. No probability
columns are present, so stacking falls back to one-hot meta-features (the
default `stacking_meta_features="auto"` behaviour). Adding OOF probability
columns would enable probability-based meta-features.

Alternative locations still accepted: `results/metrics/ensemble_inputs/` and
`results/metrics/stacking_inputs/` with `{model}_train_oof_pred.npz` /
`{model}_train_oof_predictions.csv` names.

## Final-stage test evaluation

The pipeline supports `EVALUATION_SPLIT = "test"` in every notebook's setup
cell. In test mode the loader looks for `*_test_predictions.csv` /
`*_test_pred.npz` / `*_test_features.*` variants (the `_val_` filename token
is rewritten automatically). Labels come from the split JSON.

**Required teammate exports for the final stage:**

- `results/metrics/ensemble_inputs/E2_SVM_test_predictions.csv`
- `results/metrics/ensemble_inputs/resnet50_test_predictions.csv`
- `results/metrics/ensemble_inputs/simclr_optimized_test_predictions.csv`
- (optional) `*_test_features.npy` for test-split feature analysis

Each file needs 399 rows with `true_label` matching the official **test**
split order. Stacking still trains its meta-model on train OOF predictions
only, so test evaluation remains leakage-free.

**Dedicated notebook:** `notebooks/test_evaluation.ipynb` performs the
final-stage evaluation (`EVALUATION_SPLIT = "test"`, outputs under
`outputs/test_evaluation/` and `outputs/ensemble_test/`). Notebooks 01–05
keep `"val"` for model selection — do not flip them to test.

**Status: all three test exports received and verified** (399 rows each,
`true_label` matching the official test split order). Notebook 06 has been
executed once — final test results are in the README table and
`outputs/ensemble_test/test_comparison.csv`. Do not re-run it for tuning.

## Still missing / optional

- **Class probabilities** for all three models (validation + OOF) → enables
  soft voting and probability-based stacking meta-features.
- **`sample_id` columns** in prediction CSVs → stronger alignment audit.
- **`dataset_clean/` images** → only needed to render misclassified-example
  image grids in `error_analysis_reporting.ipynb`; all other analyses
  run without it.

## Who should provide them (if probabilities/IDs are wanted)

- Classical SVM/LBP stage: re-export `predict_proba` outputs.
- ResNet50 stage: export softmax probabilities alongside predictions.
- SimCLR stage: export softmax probabilities alongside predictions.
