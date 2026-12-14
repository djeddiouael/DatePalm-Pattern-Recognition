# Phase 5–6 (Ensemble Learning & Evaluation) Data Validation Report

**Status:** `PASS_WITH_WARNINGS`
**Errors:** 0
**Warnings:** 4

| Severity | Check | Source | Message |
|---|---|---|---|
| INFO | split_file | C:\Users\dell\DatePalm-Recognition-Research\data\splits\split_70_15_15_seed42.json | Official split loaded |
| WARNING | dataset_dir | C:\Users\dell\DatePalm-Recognition-Research\data | Image dataset directory was not found; image-level error examples will be unavailable |
| INFO | labels | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\val_labels.npy | Validation labels loaded and matched to split |
| INFO | prediction_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\E2_SVM_val_predictions.csv | Prediction input loaded for svm_lbp |
| INFO | prediction_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_val_predictions.csv | Prediction input loaded for resnet50 |
| INFO | prediction_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_optimized_val_predictions.csv | Prediction input loaded for simclr |
| INFO | feature_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_optimized_val_features.npy | Feature input loaded for simclr |
| WARNING | feature_alignment | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_optimized_val_features.npy | simclr: positional feature alignment is unverified; no sample IDs were present |
| INFO | feature_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_val_features.npy | Feature input loaded for resnet50 |
| WARNING | feature_alignment | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_val_features.npy | resnet50: positional feature alignment is unverified; no sample IDs were present |
| INFO | feature_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\checkpoints\features_hog_lbp.npz | Feature input loaded for svm_lbp |
| WARNING | feature_alignment | C:\Users\dell\DatePalm-Recognition-Research\results\checkpoints\features_hog_lbp.npz | svm_lbp: positional feature alignment is unverified; no sample IDs were present |
| INFO | stacking_oof_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\E2_SVM_train_oof_predictions.csv | OOF stacking input loaded for svm_lbp |
| INFO | stacking_oof_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_train_oof_predictions.csv | OOF stacking input loaded for resnet50 |
| INFO | stacking_oof_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_train_oof_predictions.csv | OOF stacking input loaded for simclr |
