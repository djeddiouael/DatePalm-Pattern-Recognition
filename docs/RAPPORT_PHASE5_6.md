# Phase 5–6 — Dossier de données pour le rapport

> Toutes les informations nécessaires à la rédaction du rapport pour la
> partie **Phase 5 (Apprentissage d'ensembles)** et **Phase 6 (Évaluation &
> Analyse)** du projet DatePalm-Recognition-Research.

**Auteur :** DJEDDI Ouael — Master 2 I2A, UMBB
(Faculty of Sciences, Computer Science Department)

---

## 1. Contexte du projet

- **Projet :** Pipeline complet de Reconnaissance de Formes, du descripteur
  à l'évaluation — classification des maladies des feuilles de palmier datier.
- **Classes (3) :** Brown Leaf Spot (idx 0), Healthy (idx 1),
  White Cochineal (idx 2).
- **Dataset :** Biskra Date Palm Leaf Image Dataset (usage académique),
  région de Biskra, Algérie.
- **Split officiel :** `data/splits/split_70_15_15_seed42.json` —
  70/15/15, seed 42 :

| Split | Images | Brown | Healthy | Cochineal |
|---|---:|---:|---:|---:|
| train | 1861 | 665 | 614 | 582 |
| validation | 399 | 143 | 132 | 124 |
| **test** | **399** | **142** | **132** | **125** |

- **Modèles de base (fournis par les autres phases, non ré-entraînés) :**
  - `svm_lbp` — SVM + descripteur LBP (approche classique)
  - `resnet50` — ResNet50 supervisé
  - `simclr` — SimCLR auto-supervisé (variante "optimized")

## 2. Objectifs de la phase

### Phase 5 — Ensemble Learning

- Combiner les sorties des trois modèles de base sans ré-entraînement.
- Implémenter le **Hard Voting** (vote majoritaire, poids configurables)
  et le **Soft Voting** (moyenne des probabilités — activé uniquement si
  tous les modèles exportent des probabilités).
- Implémenter un **Stacking** *leakage-safe* : meta-modèle
  (Régression Logistique) entraîné uniquement sur les prédictions
  **out-of-fold (OOF) du train**, jamais sur la validation ni le test.

### Phase 6 — Evaluation & Analysis

- Métriques unifiées : accuracy, balanced accuracy, precision/recall/F1
  (macro, weighted, par classe), matrices de confusion.
- Analyse de l'espace de features : PCA 2D, t-SNE 2D, silhouette score —
  comparaison SimCLR vs ResNet50 vs LBP.
- Analyse d'erreurs : échantillons mal classés, erreurs par classe,
  patterns de confusion dominants.
- Rapport final : `final_report.md`, `final_model_comparison.csv/.md`,
  `run_manifest.json`, figures de publication.
- **Évaluation finale unique sur le test split** (n=399).

## 3. Méthodologie (points à défendre oralement)

1. **Couche de validation des entrées** (`data_validation.py`) : chaque
   notebook re-vérifie au démarrage — split JSON, predictions CSV/NPZ,
   features, OOF — avant toute analyse. Statut : `PASS_WITH_WARNINGS`
   (0 erreur, warnings = probabilités/`sample_id`/`dataset_clean` absents).
2. **Alignement des prédictions** (`prediction_alignment.py`) : les CSV
   n'ont pas de `sample_id` → alignement **positionnel validé** par
   comparaison exacte des séquences `true_label` avec le split officiel.
   Méthode rapportée : `positional_true_label_validated`.
3. **Stacking sans fuite** : les meta-features proviennent des prédictions
   OOF train (1861 échantillons, 3-fold) ; le meta-modèle est ensuite
   appliqué aux prédictions du split évalué. Aucune information du split
   évalué ne participe à l'entraînement.
4. **Protocole test** : le test a été utilisé **une seule fois**, pour
   l'évaluation finale (notebook 06). La sélection des modèles se fait sur
   la validation.
5. **Aucune donnée fabriquée** : les entrées manquantes sont documentées
   (`docs/MISSING_DATA.md`), jamais remplacées.

## 4. Résultats

### Validation (n = 399) — sélection des modèles

| Modèle / ensemble | Accuracy | Macro F1 |
|---|---:|---:|
| SVM + LBP | 0.9223 | 0.9203 |
| ResNet50 | 1.0000 | 1.0000 |
| SimCLR (optimized) | 1.0000 | 1.0000 |
| Hard voting | 1.0000 | 1.0000 |
| Stacking (LR, one-hot OOF) | 1.0000 | 1.0000 |

### Test (n = 399) — évaluation finale

| Modèle / ensemble | Accuracy | Macro F1 | Erreurs |
|---|---:|---:|---:|
| SVM + LBP | 0.9023 | 0.9003 | ~39 |
| ResNet50 | 0.9950 | 0.9950 | 2 |
| SimCLR | 0.9949 | 0.9949 | 2 |
| **Hard voting** | **0.9975** | **0.9975** | **1** |
| **Stacking (LR)** | **0.9975** | **0.9975** | **1** |

**Lecture :** sur le test, les ensembles atteignent 0.9975 — une seule
erreur sur 399 — surpassant chaque modèle individuel. L'écart
validation→test est faible (~0,3–0,5 pt), ce qui indique des résultats
stables.

### Analyse de features (validation)

| Feature set | silhouette (approx.) |
|---|---:|
| SimCLR | ~0.303 |
| ResNet50 | ~0.311 |
| SVM + LBP | ~0.041 |

→ Les features profondes (SimCLR/ResNet50) séparent nettement mieux les
classes que les features LBP classiques.

### Analyse d'erreurs (validation)

- 31 erreurs au total, **toutes issues de svm_lbp** — ResNet50 et SimCLR
  sans erreur sur la validation.
- Confusions dominantes et détails :
  `outputs/error_analysis_reporting/error_analysis/`.

## 5. Livrables (chemins dans le repo)

| Élément | Chemin |
|---|---|
| Notebooks Phase 5–6 (exécutés) | `notebooks/data_validation.ipynb` → `test_evaluation.ipynb` |
| Modules pipeline | `src/` (12 fichiers), `config/config.py` |
| Guide des notebooks | `docs/NOTEBOOKS_GUIDE.md` |
| Audit des entrées | `docs/MISSING_DATA.md` |
| Résultats validation | `outputs/02…05_*/`, `outputs/ensemble/` |
| Résultats test | `outputs/test_evaluation/`, `outputs/ensemble_test/` |
| Rapport final (val) | `outputs/error_analysis_reporting/final_report.md` |
| Rapport test | `outputs/test_evaluation/test_report.md` |
| Comparaison finale test | `outputs/ensemble_test/test_comparison.csv` |
| Toutes les figures | `outputs/all_figures_contact_sheet.png` |
| README projet | `README.md` (section Phase 5–6) |

## 6. Limites & points de vigilance (à mentionner dans le rapport)

- **Soft voting non évalué** : aucun modèle n'exporte de probabilités
  (SVM sans `predict_proba`, pas de softmax exporté). Le code est prêt ;
  il s'activera si les probabilités sont fournies.
- **Alignement positionnel** : pas de `sample_id` dans les exports →
  alignement validé par `true_label`, sûr mais moins auditable qu'un ID
  explicite.
- **100 % sur validation** pour ResNet50/SimCLR : l'audit a détecté 68
  paires quasi-dupliquées dans la validation — le test (99,5–99,75 %)
  donne une image plus réaliste.
- **L'ensemble n'ajoute pas de gain sur validation** (déjà parfait) ; le
  gain réel apparaît sur le test (0,9975 vs 0,9950).
- **Pas de tests statistiques** (IC, McNemar) dans cette phase —
  non implémenté.
- `dataset_clean/` non présent → les grilles d'images d'erreurs sont
  désactivées (le reste fonctionne sans).

## 7. Environnement d'exécution

- Compatible **local / Google Colab / Kaggle** (`ENVIRONMENT` dans la
  première cellule de chaque notebook ; `REPO_ROOT`, `DATA_ROOT`,
  `RESULTS_ROOT`, `OUTPUT_DIR`, `EVALUATION_SPLIT` configurables).
- Dépendances : voir `requirements.txt` (numpy, pandas, scikit-learn,
  matplotlib, Pillow, joblib, scipy — fournis par Colab/Kaggle).
