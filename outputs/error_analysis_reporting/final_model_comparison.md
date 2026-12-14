# Final model comparison

- Samples evaluated: 399
- Base models aligned: svm_lbp, resnet50, simclr
- Ensemble prediction sets: hard_voting, stacking_logistic_regression

| model | n_samples | accuracy | balanced_accuracy | precision_macro | recall_macro | f1_macro | f1_weighted | accuracy_delta_vs_best_individual | f1_macro_delta_vs_best_individual |
|---|---|---|---|---|---|---|---|---|---|
| svm_lbp | 399 | 0.9223057644110275 | 0.9200817104042911 | 0.920679012345679 | 0.9200817104042911 | 0.920258684469854 | 0.922102428695466 | -0.07769423558897248 | -0.07974131553014596 |
| resnet50 | 399 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| simclr | 399 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| hard_voting | 399 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| stacking_logistic_regression | 399 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |

Positive deltas mean improvement over the best individual base model on the validation split.
