# Interprétation des Learning Curves

Les courbes d'apprentissage ont été construites
avec 36 entraînements partiels et trois résultats
complets précédemment audités.

Les sous-ensembles sont stratifiés et imbriqués.
Trois répétitions sont réalisées pour chaque
taille partielle, sur une validation fixe.


## E1 — SVM

- Accuracy à 20 % :
  81,45 %.
- Accuracy à 100 % :
  91,48 %.
- Gain d'Accuracy :
  10,03 points.
- Generalization Gap initial :
  18,55 points.
- Generalization Gap final :
  8,52 points.
- Gain entre 80 % et 100 % :
  0,92 points.


## E2 — SVM

- Accuracy à 20 % :
  83,54 %.
- Accuracy à 100 % :
  92,23 %.
- Gain d'Accuracy :
  8,69 points.
- Generalization Gap initial :
  16,46 points.
- Generalization Gap final :
  7,77 points.
- Gain entre 80 % et 100 % :
  1,17 points.


## E4 — Random Forest

- Accuracy à 20 % :
  81,87 %.
- Accuracy à 100 % :
  88,47 %.
- Gain d'Accuracy :
  6,60 points.
- Generalization Gap initial :
  18,13 points.
- Generalization Gap final :
  11,53 points.
- Gain entre 80 % et 100 % :
  1,84 points.


## Interprétation générale

Les performances de validation progressent avec
la quantité de données d'entraînement pour les
trois modèles étudiés.

Le modèle E2-SVM présente les meilleures
performances numériques à toutes les tailles
étudiées.

La réduction progressive du Generalization Gap
suggère une amélioration de la généralisation.

Cependant, l'Accuracy d'entraînement reste
égale à 100 %, ce qui indique la persistance
d'un surapprentissage potentiel.

L'ajout de données diversifiées constitue une
perspective pertinente, sans garantie de gain
au-delà des tailles expérimentées.

Les écarts-types mesurent la variabilité entre
les trois sous-échantillons et ne constituent
pas des intervalles de confiance.

Le point à 100 % correspond à un seul résultat
original audité. Son écart-type est indéfini.

L'ensemble de test n'a pas été utilisé.
