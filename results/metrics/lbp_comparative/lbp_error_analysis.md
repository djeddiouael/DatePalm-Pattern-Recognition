# 16. Analyse approfondie des erreurs

## Performances du meilleur modèle E2-SVM

- Images évaluées : 399.
- Prédictions correctes : 368.
- Erreurs : 31.
- Classe la plus difficile : White Cochineal.
- Recall de cette classe : 87.10 %.

## Confusions dominantes

Les confusions entre Healthy et White Cochineal
représentent 20 erreurs
sur 31, soit
64.52 %.

Le modèle prédit comme saines
13 images malades.

Il prédit comme malades
10 images saines.

## Analyse statistique

Comparaison E2-SVM et E1-SVM :
p-value corrigée = 0.375000.

Aucune différence statistiquement significative n'est établie au seuil de 5 % après correction de Holm.

Cette analyse reste exploratoire, car les modèles
ont été comparés et sélectionnés sur la validation.
L'indépendance des observations n'est pas démontrée.

## Interprétation

L'augmentation de la dimension du descripteur
modifie la distribution des erreurs entre les classes.

Une représentation compacte peut améliorer
le compromis global de classification sans
être optimale pour chaque classe individuelle.

Les variations de texture, d'éclairage et de
symptômes constituent des hypothèses à examiner
par une inspection visuelle des images mal classées.

Les matrices de confusion seules ne permettent
pas d'établir les causes exactes des erreurs.

L'ensemble de test n'a pas été utilisé.
Aucun nouvel entraînement n'a été effectué.
