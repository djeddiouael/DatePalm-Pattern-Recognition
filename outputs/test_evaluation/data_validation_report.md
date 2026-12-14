# Phase 5–6 (Ensemble Learning & Evaluation) Data Validation Report

**Status:** `PASS_WITH_WARNINGS`
**Errors:** 0
**Warnings:** 5

| Severity | Check | Source | Message |
|---|---|---|---|
| INFO | split_file | C:\Users\dell\DatePalm-Recognition-Research\data\splits\split_70_15_15_seed42.json | Official split loaded |
| INFO | evaluation_split |  | Base-model predictions evaluated on 'test' split |
| WARNING | dataset_dir | C:\Users\dell\DatePalm-Recognition-Research\data | Image dataset directory was not found; image-level error examples will be unavailable |
| WARNING | labels | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\val_labels.npy | Using class_idx values from the official split JSON as labels |
| INFO | labels | split_json | Test labels loaded and matched to split |
| INFO | prediction_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\E2_SVM_test_predictions.csv | Prediction input loaded for svm_lbp |
| INFO | prediction_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_test_predictions.csv | Prediction input loaded for resnet50 |
| INFO | prediction_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_optimized_test_predictions.csv | Prediction input loaded for simclr |
| INFO | feature_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_optimized_val_features.npy | Feature input loaded for simclr |
| WARNING | feature_alignment | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_optimized_val_features.npy | simclr: positional feature alignment is unverified; no sample IDs were present |
| INFO | feature_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_val_features.npy | Feature input loaded for resnet50 |
| WARNING | feature_alignment | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_val_features.npy | resnet50: positional feature alignment is unverified; no sample IDs were present |
| WARNING | feature_missing | svm_lbp | Missing feature input 'svm_lbp'. Searched:<br>  C:\Users\dell\DatePalm-Recognition-Research\results\checkpoints\features_hog_lbp.npz<br>  C:\Users\dell\DatePalm-Recognition-Research\checkpoints\features_hog_lbp.npz<br>  C:\Users\dell\DatePalm-Recognition-Research\results\results\checkpoints\features_hog_lbp.npz<br>  C:\Users\dell\DatePalm-Recognition-Research\results\checkpoints\features_hog_lbp.npz<br>  C:\Users\dell\DatePalm-Recognition-Research\results\checkpoints\lbp_comparative\lbp_spatial_validation.npz<br>  C:\Users\dell\DatePalm-Recognition-Research\checkpoints\lbp_comparative\lbp_spatial_validation.npz<br>  C:\Users\dell\DatePalm-Recognition-Research\results\results\checkpoints\lbp_comparative\lbp_spatial_validation.npz<br>  C:\Users\dell\DatePalm-Recognition-Research\results\checkpoints\lbp_comparative\lbp_spatial_validation.npz |
| INFO | stacking_oof_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\E2_SVM_train_oof_predictions.csv | OOF stacking input loaded for svm_lbp |
| INFO | stacking_oof_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\resnet50_train_oof_predictions.csv | OOF stacking input loaded for resnet50 |
| INFO | stacking_oof_loaded | C:\Users\dell\DatePalm-Recognition-Research\results\metrics\ensemble_inputs\simclr_train_oof_predictions.csv | OOF stacking input loaded for simclr |
