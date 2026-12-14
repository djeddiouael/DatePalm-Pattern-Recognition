# Error analysis

- Samples: 399
- Models compared: svm_lbp, resnet50, simclr
- Misclassified sample records: 31

## Per-model error counts
- svm_lbp: 31 / 399
- resnet50: 0 / 399
- simclr: 0 / 399
- hard_voting: 0 / 399
- stacking_logistic_regression: 0 / 399

## Dominant confusion patterns

- svm_lbp: White Cochineal → Healthy (11, 35.48% of model errors)
- svm_lbp: Healthy → White Cochineal (9, 29.03% of model errors)
- svm_lbp: White Cochineal → Brown Leaf Spot (5, 16.13% of model errors)
- svm_lbp: Brown Leaf Spot → White Cochineal (3, 9.68% of model errors)
- svm_lbp: Brown Leaf Spot → Healthy (2, 6.45% of model errors)
- svm_lbp: Healthy → Brown Leaf Spot (1, 3.23% of model errors)
