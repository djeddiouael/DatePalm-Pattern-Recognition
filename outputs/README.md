# Outputs

Generated artifacts are written here by the Phase 5–6 (Ensemble Learning & Evaluation) notebooks. Nothing in
this directory is source code. Each notebook is self-contained: it re-runs
data validation at startup and saves a validation snapshot inside its own
output folder, so `data_validation_report.*` files appear once per notebook.
That duplication is intentional and keeps every notebook reproducible on its
own.

## Current contents (complete three-model run)

All three base models are now available via
`results/metrics/ensemble_inputs/` (Member-4B export). Validation
status: `PASS_WITH_WARNINGS` (0 errors, 4 warnings — mostly missing
probabilities, `sample_id` columns, and `dataset_clean/`).

### `data_validation/`

- `data_validation_report.md` / `.json` — full validation report.
- `data_validation_issues.csv` — machine-readable issue list.
- `input_inventory.csv` / `.json` — every candidate input path and whether it
  was found.

### `individual_evaluation/`

- `individual_metrics_summary.csv` — accuracy/precision/recall/F1 per model.
- `individual_metrics_per_class.csv` — per-class metrics.
- `individual_classification_reports.txt` — sklearn text reports.
- `individual_confusion_matrices.csv` — confusion matrices as tables.
- `aligned_validation_predictions.csv` — aligned `sample_id`, `y_true`,
  `y_pred` per model.
- `metrics_<model>.json` — full metric payload per model.
- `figures/` — per-model confusion matrices plus absolute/normalized
  comparison figures.
- `data_validation_report.*` / `data_validation_issues.csv` — this notebook's
  own validation snapshot.

### `ensemble_learning/`

- `ensemble_run_summary.json` — voting + stacking run summary.
- `data_validation_report.*` / `data_validation_issues.csv` — validation
  snapshot.

### `ensemble/` (shared ensemble artifacts)

- `voting_hard_predictions.csv`, `voting_hard_metrics.json`,
  `voting_metrics_summary.csv`, `voting_methodology.json` — hard voting.
- `voting_soft_status.txt` — soft voting skipped: no probability columns in
  any model's predictions.
- `stacking_val_predictions.csv`, `stacking_metrics.json`,
  `stacking_metrics_summary.csv`, `stacking_meta_features.json`,
  `stacking_meta_model.joblib`, `stacking_methodology.md` / `.json` —
  leakage-safe stacking (Logistic Regression meta-model trained on train OOF
  predictions, one-hot meta-features).
- `ensemble_comparison.csv`, `ensemble_metrics_comparison.png` — unified
  comparison of all models + ensembles.
- `ensemble_status.txt` — run status notes.

### `feature_analysis/`

- `feature_analysis_summary.csv` / `feature_analysis_summary_display.csv` —
  PCA/t-SNE/silhouette summary per feature set.
- `feature_space_comparison.csv` / `.png` — three-way feature comparison.
- `simclr/`, `resnet50/`, `svm_lbp/` — per-feature `pca_2d.*`, `tsne_2d.*`,
  `pca_explained_variance.csv`, `embedding_errors.png`,
  `analysis_summary.json`.
- `data_validation_report.*` / `data_validation_issues.csv` — validation
  snapshot.

### `error_analysis_reporting/`

- `final_report.md` — consolidated final report.
- `final_model_comparison.csv` / `.md` — unified comparison table including
  ensembles, with deltas vs best individual model.
- `final_metrics_comparison.png` — bar-chart comparison.
- `run_manifest.json` — inputs, versions, timestamps, warnings.
- `error_analysis/` — `error_analysis_report.md`,
  `misclassified_samples.csv` (31 records, all from `svm_lbp`),
  `per_class_errors.csv`, `model_weakness_by_class.csv`,
  `dominant_confusions.csv`, `sample_level_predictions.csv`.
- `figures/confusion_matrices/` — final confusion-matrix figures for all
  models + ensembles.
- `data_validation_report.*` / `data_validation_issues.csv` — validation
  snapshot.

### `test_evaluation/` (final test-split run, n = 399)

- `individual_metrics_summary.csv` / `individual_metrics_per_class.csv` /
  `individual_classification_reports.txt` — per-model test metrics.
- `individual_confusion_matrices.csv`, `metrics_<model>.json`,
  `aligned_test_predictions.csv`.
- `test_report.md` — final test report with leakage controls.
- `figures/` — per-model confusion matrices (absolute + normalized).
- `data_validation_report.*` / `data_validation_issues.csv` — validation
  snapshot (test mode).

### `ensemble_test/` (test-split ensemble artifacts)

- `test_comparison.csv`, `test_metrics_comparison.png` — final comparison:
  SVM+LBP 0.9023, ResNet50 0.9950, SimCLR 0.9949, hard voting 0.9975,
  stacking 0.9975.
- `voting_hard_predictions.csv`, `voting_hard_metrics.json`,
  `voting_metrics_summary.csv`, `voting_methodology.json` — hard voting.
- `voting_soft_status.txt` — soft voting skipped: no probability columns.
- `stacking_test_predictions.csv`, `stacking_metrics.json`,
  `stacking_metrics_summary.csv`, `stacking_meta_features.json`,
  `stacking_meta_model.joblib`, `stacking_methodology.md` / `.json` —
  leakage-safe stacking applied to test (meta-model trained on train OOF
  only).

### Root of `outputs/`

- `all_figures_contact_sheet.png` — one contact-sheet image containing every
  generated figure, for quick visual review.
- `README.md` — this file.

## Still missing / optional

- **Class probabilities** for all three models (validation + OOF) → enables
  soft voting and probability-based stacking meta-features.
- **`sample_id` columns** in prediction CSVs → stronger alignment audit.
- **`dataset_clean/` images** → only needed to render misclassified-example
  image grids; all other analyses run without it.

See `../docs/MISSING_DATA.md` for details.

If `OUTPUT_DIR` is overridden in a notebook, outputs go to that directory
instead and this index will not apply.
