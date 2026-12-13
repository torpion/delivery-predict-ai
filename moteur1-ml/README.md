# Moteur 1 : prédiction des retards de livraison (machine learning)

**Objectif :** au moment où le client passe commande, estimer si la livraison arrivera **après la date promise**, afin d'alerter l'équipe logistique.

## Notebooks

| Notebook | Contenu |
|---|---|
| `01_exploration` | Exploration des 9 tables Olist : volumes, période, doublons, taux de retard, évolution dans le temps |
| `02_preparation_moteur1` | Cible `en_retard`, variables connues au moment de l'achat (panier, vendeur, distance, paiement, délai promis), découpage temporel |
| `03_modeles_moteur1` | Prétraitement, métriques adaptées aux classes rares, seuil par capacité (12 % d'alertes), comparaison de 5 approches, stabilité mois par mois |

## Démarche

- **Classes déséquilibrées** (environ 7 % de retards) : rappel, précision, lift, PR-AUC et ROC-AUC plutôt que l'exactitude.
- **Découpage temporel** : entraînement de janvier 2017 à mars 2018, validation d'avril à mai 2018, test de juin à août 2018.
- **Pas de fuite de données** : seules les variables connues à l'achat sont utilisées, et le prétraitement est appris sur l'entraînement uniquement.
- **Coût métier** : un retard non détecté coûte 10, une fausse alerte coûte 1.

## Résultats sur le test (12 % de commandes alertées)

| Modèle | ROC-AUC | PR-AUC | Rappel | Précision | Coût / 1 000 commandes |
|---|---|---|---|---|---|
| Règle métier (distance) | 0,400 | 0,032 | 13,8 % | 4,2 % | 426 |
| **Régression logistique** | **0,756** | **0,127** | **39,0 %** | **11,7 %** | **326** |
| Random Forest | 0,598 | 0,046 | 16,1 % | 4,8 % | 417 |
| XGBoost | 0,609 | 0,050 | 17,0 % | 5,1 % | 414 |
| MLP (PyTorch) | 0,708 | 0,094 | 30,4 % | 9,1 % | 361 |

Sans aucune alerte, le coût est de 361 pour 1 000 commandes. La **régression logistique** est retenue : meilleur rappel, coût le plus bas et performance la plus stable d'un mois à l'autre.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Télécharger le dataset Olist (Kaggle : *Brazilian E-Commerce Public Dataset by Olist*) et placer les 9 fichiers CSV dans `data/` (voir `data/LISEZ-MOI.txt`).

## Reproduire

Depuis ce dossier, exécuter les notebooks dans l'ordre : 01, 02, 03.

- `outputs/moteur1_dataset.csv` (23 Mo) n'est pas versionné : il est régénéré par le notebook 02.
- `outputs/modeles/` contient les modèles entraînés et leur configuration (seuils de décision), produits par le notebook 03.
