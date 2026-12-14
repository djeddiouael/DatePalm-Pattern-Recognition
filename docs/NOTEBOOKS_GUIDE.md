# Notebooks Guide — What each notebook does

Plain-language walkthrough of the five notebooks, in execution order.
Each notebook is self-contained: it re-checks all inputs at startup, so you
can re-run any of them independently after fixing missing files.

---

## data_validation.ipynb — "Are my inputs valid?"

**Goal:** verify every file the pipeline needs *before* doing any analysis.

**What it does, step by step:**

1. **Environment setup** — finds the code root, the project root (the folder
   containing `data/splits/` and `results/`), and the output folder. Works
   on local machine, Google Colab (Drive), and Kaggle automatically.
2. **Loads the official split** — `split_70_15_15_seed42.json` gives the
   authoritative sample IDs, labels, and class mapping
   (`Brown_Leaf_Spot=0`, `Healthy=1`, `White_Cochineal=2`).
3. **Hunts for every expected input** — validation predictions, feature
   matrices, and train out-of-fold files for the three models, searching
   `results/metrics/ensemble_inputs/` and fallback locations.
4. **Validates each file** — row counts (399 val / 1861 train), label
   sequences matching the split exactly, duplicate IDs, probability sanity
   (rows sum to 1), OOF certification for stacking inputs, etc.
5. **Writes a report** — `outputs/data_validation/` contains
   `data_validation_report.md/.json`, `data_validation_issues.csv`, and
   `input_inventory.csv/.json` listing every path checked.

**What to look at:** the final status line — `PASS`, `PASS_WITH_WARNINGS`,
or `FAIL`. Warnings are acceptable (e.g. missing probabilities); errors must
be fixed first.

---

## individual_evaluation.ipynb — "How good is each model alone?"

**Goal:** evaluate the three base models individually on the validation
split — no ensemble yet.

**What it does:**

1. Re-runs validation (same as notebook 01).
2. **Aligns predictions** — every model's prediction file is matched to the
   official 399 validation samples. Because the CSVs have no `sample_id`,
   alignment is validated through the embedded `true_label` column
   (`positional_true_label_validated`).
3. **Computes metrics** — accuracy, balanced accuracy, precision/recall/F1
   (macro + weighted + per-class) for each model.
4. **Draws confusion matrices** — one per model plus absolute/normalized
   comparison figures.
5. **Saves everything** — metrics CSV/JSON, text reports, aligned
   predictions table, and figures under
   `outputs/individual_evaluation/`.

**Result on current data:** SVM+LBP ≈ 0.922, ResNet50 = 1.000,
SimCLR = 1.000.

---

## ensemble_learning.ipynb — "Do ensembles beat the individuals?"

**Goal:** Phase 5 — combine the three models two different ways.

**What it does:**

1. Re-runs validation and aligns all model predictions on the same 399
   samples.
2. **Hard voting** — majority vote of the three hard predictions.
   (Soft voting is attempted only if *all* models export class
   probabilities — currently skipped, see `voting_soft_status.txt`.)
3. **Leakage-safe stacking** —
   - Loads each model's **train out-of-fold** predictions (1861 rows) —
     these are predictions made on held-out folds, so the meta-model never
     sees in-sample predictions.
   - Builds meta-features (one-hot predictions here, since no
     probabilities are exported).
   - Trains a **Logistic Regression meta-classifier** with
     Stratified K-Fold on the OOF data only.
   - Applies the meta-model to the validation predictions.
   - The **test split is never touched**.
4. **Compares everything** — individuals vs hard voting vs stacking in one
   table + bar chart, saved to `outputs/ensemble/` (including the trained
   `stacking_meta_model.joblib` and methodology notes).

**Result on current data:** hard voting = 1.000, stacking = 1.000.

---

## feature_analysis.ipynb — "What do the learned features look like?"

**Goal:** Phase 6 — compare the *feature representations* of the three
approaches, not just their predictions.

**What it does:**

1. Loads the validation feature matrices:
   - SimCLR: 399 × 2048
   - ResNet50: 399 × 2048
   - SVM+LBP: 399 × 8110 (HOG + spatial LBP)
2. Verifies every matrix has exactly the 399 validation samples before
   comparing — feature files never assume row order.
3. For each model: **PCA** (50 components, explained-variance table) and
   **t-SNE** 2-D embedding, colored by true class and by correctness.
4. **Feature-space comparison** — silhouette scores on PCA-10 features and a
   side-by-side summary figure.

**Result on current data:** deep features (SimCLR ≈ 0.303, ResNet50 ≈
0.311 silhouette) separate classes far better than LBP features (≈ 0.041).

---

## error_analysis_reporting.ipynb — "Where do models fail, and what is the final verdict?"

**Goal:** Phase 6 — final comparative report for the whole project.

**What it does:**

1. Re-runs validation, reloads individual metrics **and** the ensemble
   artifacts produced by notebook 03 (`outputs/ensemble/`).
2. **Error analysis** — for every model + ensemble: misclassified samples,
   per-class error rates, model weakness by class, dominant confusion
   patterns (e.g. which class gets confused into which).
3. **Representative error images** — only if `dataset_clean/` is reachable;
   skipped cleanly otherwise (current run: 31 errors, all from SVM+LBP).
4. **Final report** — `final_report.md`, `final_model_comparison.csv/.md`
   (with deltas vs the best individual model), `final_metrics_comparison.png`,
   `run_manifest.json` (inputs, versions, timestamps, warnings), and
   per-model confusion matrices.

**This is the notebook to show/write from** — it contains the definitive
comparison table of all five approaches.

---

## test_evaluation.ipynb — "The final verdict on unseen data"

**Goal:** Phase 5–6 final stage — the single official evaluation on the
**test split** (399 samples, never touched before).

**Status: completed.** All three `*_test_predictions.csv` exports were
received, verified against the split, and the notebook was executed once.
Final test results: SVM+LBP 0.9023, ResNet50 0.9950, SimCLR 0.9949,
hard voting **0.9975**, stacking **0.9975** — see the README results table.

**What it does:**

1. Re-runs validation with `EVALUATION_SPLIT = "test"` — predictions load from
   `*_test_predictions.csv`, labels come from the split JSON.
2. Individual metrics for every model on test.
3. Hard voting (+ soft voting if probabilities ever arrive) and the
   leakage-safe stacking pipeline applied to test — the meta-model is still
   trained on train OOF only.
4. Writes `test_comparison.csv`, `test_metrics_comparison.png`, and
   `test_report.md`; ensemble artifacts go to `outputs/ensemble_test/` so
   validation outputs are never overwritten.

**Do not re-run it for tuning** — the test split has already served its
purpose.

---

## Final-stage test evaluation

Notebooks 01–05 keep `EVALUATION_SPLIT = "val"` (model selection happens on
validation). Notebook **06** is the dedicated final-stage run with
`EVALUATION_SPLIT = "test"` — already executed once with the received
`*_test_predictions.csv` files (see `docs/MISSING_DATA.md`). In test mode:

- predictions/metrics/ensembles are computed on the 399 test samples,
- labels come from the split JSON,
- stacking still uses train OOF predictions only (no leakage),
- ensemble artifacts are written to `outputs/ensemble_test/`.

Do **not** iterate on test — run it once, report it, done.

## Quick FAQ

- **Why does every notebook print the validation report?** So each one can
  run standalone — no hidden state between notebooks.
- **Why is soft voting skipped?** None of the exported prediction files
  contains class probabilities. Add `prob_0/1/2` columns to unlock it.
- **Why "positional" alignment?** Prediction CSVs have no `sample_id`;
  alignment is proven safe because `true_label` sequences match the split
  exactly.
- **Where are the pictures?** All figures are saved under `outputs/` —
  start with `outputs/all_figures_contact_sheet.png` for a one-image
  overview.
