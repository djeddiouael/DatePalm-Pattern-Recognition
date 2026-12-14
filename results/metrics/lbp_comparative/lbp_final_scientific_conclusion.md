# Conclusion scientifique de l'étude comparative LBP

## 1. Protocole expérimental

Quatre configurations LBP ont été combinées
avec 8 100 caractéristiques HOG et évaluées
avec deux classificateurs classiques :

- SVM avec noyau RBF et C = 10.
- Random Forest avec 200 arbres.

Huit expériences principales ont été réalisées
sur 1 861 images d'entraînement et 399 images
de validation.

Les huit modèles et leurs prédictions ont été
vérifiés avec succès.

## 2. Modèle recommandé

Le modèle E2 — SVM obtient
les meilleures performances numériques parmi
les huit expériences étudiées.

- LBP : 160.
- HOG : 8 100.
- Total : 8260.
- Accuracy :
  92,23 %.
- Balanced Accuracy :
  92,01 %.
- F1-score macro :
  92,03 %.
- Generalization Gap :
  7,77 points.
- Temps de fit :
  117,30 s.
- Erreurs : 31 sur 399.

## 3. Alternative dépassant 102 400 LBP

Le modèle E4 — Random Forest
constitue la meilleure alternative évaluée
respectant cette contrainte dimensionnelle.

- LBP : 131072.
- Total : 139172.
- Accuracy :
  88,47 %.
- F1-score macro :
  88,26 %.
- Temps de fit :
  33,27 s.
- Erreurs : 46 sur 399.

L'écart d'Accuracy entre les deux modèles est
de 3,76 points en faveur
du modèle recommandé.

## 4. Analyse statistique

Test exact de McNemar avec correction de Holm :

- E2-SVM contre E1-SVM :
  p = 0.375000.
  Différence non significative au seuil de 5 %.

- E2-SVM contre E4-SVM :
  p = 0.005525.
  Différence significative au seuil de 5 %.

- E2-SVM contre E4-Random Forest :
  p = 0.047405.
  Différence significative au seuil de 5 %.

La supériorité numérique de E2-SVM sur E1-SVM
n'est pas statistiquement établie.

Les comparaisons restent exploratoires,
car la validation a également servi à
sélectionner les modèles.

L'indépendance des observations n'a pas été
formellement démontrée.

## 5. Analyse du surapprentissage

Les 36 entraînements partiels montrent une
amélioration de l'Accuracy de validation
avec l'augmentation des données.

Pour E2-SVM, le Generalization Gap diminue
de 16,46
à 7,77 points.

Le surapprentissage potentiel persiste,
mais la généralisation s'améliore dans
l'intervalle étudié.

## 6. Analyse des erreurs

La classe la plus difficile pour E2-SVM est
White Cochineal, avec un Recall
de 87,10 %.

Les descripteurs de haute dimension peuvent
améliorer le Recall de certaines classes,
sans améliorer les performances globales.

L'inspection visuelle préliminaire suggère
des difficultés liées à l'éclairage, aux
textures, aux arrière-plans et à la perte
potentielle d'informations chromatiques.

Ces hypothèses ne constituent pas des
causes démontrées. L'interprétation écrite
des trois planches reste à compléter.

## 7. Conclusion générale

L'augmentation du nombre de caractéristiques
LBP ne garantit pas une amélioration des
performances de classification.

Dans les conditions expérimentales étudiées,
la configuration spatiale compacte E2 offre
le meilleur compromis observé entre Accuracy,
F1-score macro, Balanced Accuracy et
Generalization Gap.

La configuration E4 reste une alternative
si la contrainte dimensionnelle est obligatoire.

## 8. Limites et perspectives

- Validation fixe et sélection exploratoire.
- Absence d'évaluation finale indépendante.
- Effet isolé de la dimension non démontré,
  car les configurations LBP diffèrent aussi
  par leur grille, leur méthode et leur rayon.
- Conservation des informations chromatiques.
- Étude de résolutions plus élevées.
- Segmentation des régions d'intérêt.
- Optimisation de la régularisation.
- Acquisition de données supplémentaires.
- Vérification du split commun avec l'équipe.

La sélection est établie sur la validation.
Elle ne constitue pas un résultat final de test.

L'ensemble de test de 399 images reste réservé
à l'évaluation finale commune du projet.
