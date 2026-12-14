# Final test-split evaluation report

- Generated: 2026-12-12T18:04:51.956552+00:00
- Evaluation split: `test` (399 samples)
- Models evaluated: svm_lbp, resnet50, simclr
- Split sha256: `c290aa994ac52ba0a2699e78b527c39b7931e1cd330d05f989423c84cfb963f6`

## Results

| model                        |   n_samples |   accuracy |   balanced_accuracy |   precision_macro |   recall_macro |   f1_macro |   precision_weighted |   recall_weighted |   f1_weighted |
|:-----------------------------|------------:|-----------:|--------------------:|------------------:|---------------:|-----------:|---------------------:|------------------:|--------------:|
| svm_lbp                      |         399 |   0.902256 |            0.900178 |          0.900586 |       0.900178 |   0.900251 |             0.902002 |          0.902256 |      0.901994 |
| resnet50                     |         399 |   0.994987 |            0.995127 |          0.994829 |       0.995127 |   0.994969 |             0.995007 |          0.994987 |      0.994988 |
| simclr                       |         399 |   0.994987 |            0.994808 |          0.995002 |       0.994808 |   0.994896 |             0.995005 |          0.994987 |      0.994987 |
| hard_voting                  |         399 |   0.997494 |            0.997475 |          0.997354 |       0.997475 |   0.997405 |             0.997514 |          0.997494 |      0.997494 |
| stacking_logistic_regression |         399 |   0.997494 |            0.997475 |          0.997354 |       0.997475 |   0.997405 |             0.997514 |          0.997494 |      0.997494 |

## Leakage controls

- Base models were not retrained.
- Stacking meta-classifier was trained only on official train OOF predictions.
- The test split was used once, for final evaluation only.

Artifacts: `C:\Users\dell\DatePalm-Recognition-Research\outputs\ensemble_test` and `C:\Users\dell\DatePalm-Recognition-Research\outputs\test_evaluation`
