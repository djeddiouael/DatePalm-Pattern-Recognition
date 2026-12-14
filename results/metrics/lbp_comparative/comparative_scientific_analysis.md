# 13. Analyse scientifique comparative des résultats

## 13.1. Sélection du meilleur modèle

Le meilleur modèle sur la validation est
**E2 — SVM**.

Il utilise 160 caractéristiques LBP
et 8260 caractéristiques au total.

- Accuracy : 92,23 %.
- F1-score macro : 92,03 %.
- Balanced Accuracy : 92,01 %.

Le meilleur modèle respectant le seuil strict de
102 400 caractéristiques LBP est **E4 — Random Forest**.

- LBP : 131072.
- Accuracy : 88,47 %.
- F1-score macro : 88,26 %.
- Balanced Accuracy : 88,26 %.

Meilleure configuration SVM :
E2 — SVM (92,23 %).

Meilleure configuration Random Forest :
E2 — Random Forest (89,47 %).

## 13.2. Analyse du surapprentissage

Le Generalization Gap est calculé en points
de pourcentage :

100 × (Accuracy train - Accuracy validation).

Le modèle E2 — SVM présente un écart de
7,77 points, contre
11,53 points pour
E4 — Random Forest.

Un écart élevé constitue un indice de
surapprentissage potentiel, mais ne suffit pas
à en identifier la cause.

## 13.3. Coût computationnel

Le modèle le plus rapide à entraîner est
E3 — Random Forest : 30,76 secondes.

E2-SVM nécessite 117,30 secondes,
contre 871,56 secondes pour E4-SVM.

Ces durées mesurent uniquement l'appel fit
dans l'environnement Colab utilisé.

## 13.4. Conclusion scientifique intermédiaire

L'écart d'Accuracy entre E2-SVM et E4-SVM
est de 6,02 points en faveur de E2
si cet écart est positif.

Les résultats expérimentaux montrent que
l'augmentation du nombre de caractéristiques LBP
ne garantit pas une amélioration des performances.

Dans les conditions étudiées, le choix du modèle
doit reposer sur les résultats de validation
plutôt que sur la seule dimension du descripteur.

Les configurations diffèrent également par la grille,
la méthode LBP et le rayon. L'effet de la dimension
seule n'est donc pas isolé.

La comparaison V1/V2 doit tenir compte de
StandardScaler(with_mean=False) et de son effet
possible sur gamma=scale du SVM.

La significativité statistique des écarts
n'a pas encore été établie.

La sélection reste provisoire jusqu'à la vérification
des modèles et des prédictions sauvegardées ainsi
qu'à la confirmation du split par l'équipe.

L'ensemble de test n'est pas utilisé dans cette analyse.

Source : lbp_comparative_results.csv

SHA-256 : 4e5ca5b29fbb9636abe89f0596194fec772ca390cc5d04378e277ef89bb2017b
