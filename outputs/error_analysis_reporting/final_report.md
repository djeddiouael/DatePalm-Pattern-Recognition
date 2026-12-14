# Phase 5–6 (Ensemble Learning & Evaluation) final report

## Scope
- Phase 5: voting and leakage-safe stacking ensembles.
- Phase 6: individual metrics, confusion matrices, feature analysis, error analysis, and comparative reporting.
- This report covers the **validation split** (model selection). The final
  **test-split** evaluation is reported separately in
  `outputs/test_evaluation/test_report.md` and
  `outputs/ensemble_test/test_comparison.csv`.
- The test split was not used for training or stacking meta-training.

## Data status
- Environment: `local`
- Split: `C:\Users\dell\DatePalm-Recognition-Research\data\splits\split_70_15_15_seed42.json` (sha256 `b45a7901d6bc26a34e321520fe5e2e864b429d286db963fd2708cd067155b270`)
- Dataset directory: `None`
- Validation status: `PASS_WITH_WARNINGS` (0 errors, 4 warnings)
- Labels source: `C:\Users\dell\DatePalm-Recognition-Research\results\metrics\val_labels.npy`

## Aligned models
- `svm_lbp`
- `resnet50`
- `simclr`

## Missing inputs

- none
- none
- none

## Best validation result
- Model: `resnet50`
- Accuracy: 1.000000
- Macro F1: 1.000000

## Generated outputs
- Notebook output: `C:\Users\dell\DatePalm-Recognition-Research\outputs\error_analysis_reporting`
- Shared ensemble output: `C:\Users\dell\DatePalm-Recognition-Research\outputs\ensemble`
- Individual evaluation output: `C:\Users\dell\DatePalm-Recognition-Research\outputs\individual_evaluation`
- Error analysis output: `C:\Users\dell\DatePalm-Recognition-Research\outputs\error_analysis_reporting\error_analysis`

## Limitations
- Soft voting and stacking require probability outputs and train OOF predictions respectively; unavailable inputs are documented rather than fabricated.
- Positional alignment is explicitly reported when sample IDs are absent.
