# Analyse qualitative des erreurs

## Observations préliminaires — Planche 1

L'inspection visuelle des premières images mal
classées par E2-SVM révèle plusieurs difficultés
potentielles :

- Variations importantes de luminosité et de contraste.
- Présence d'ombres et d'arrière-plans complexes.
- Perte potentielle d'informations chromatiques
  lors de la conversion en niveaux de gris.
- Perte possible de détails fins lors du
  redimensionnement à 128 x 128 pixels.
- Déformation possible des proportions originales.
- Similarité potentielle des textures entre classes.

## Perspectives d'amélioration

- Intégration de descripteurs de couleur.
- Conservation du rapport d'aspect des images.
- Étude de résolutions spatiales plus élevées.
- Segmentation des régions d'intérêt (ROI).
- Étude de la robustesse aux variations d'éclairage.

Ces observations constituent des hypothèses
qualitatives et non des causes démontrées.

Cette analyse préliminaire concerne uniquement
la première planche de visualisation.

Aucune modification du protocole expérimental
n'a été effectuée.
