# Stacking methodology

- Base models: svm_lbp, resnet50, simclr
- Meta-features: one_hot (9 features)
- Meta-classifier: Logistic Regression (C=1.0, class_weight='balanced')
- Base OOF train samples: 1861
- Validation evaluation samples: 399

The test split was not used. Base models were not retrained.