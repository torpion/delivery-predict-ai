# Moteur 2 : cause des avis clients négatifs (deep learning)

**Objectif :** quand un client est mécontent (note de 1 à 3), identifier **pourquoi** à partir du texte de son avis, rédigé en portugais. Quatre causes sont possibles :

| Étiquette | Signification |
|---|---|
| `retard` | Colis arrivé trop tard, ou pas encore arrivé |
| `etat_colis` | Produit abîmé, incomplet, défectueux ou différent de l'annonce |
| `suivi_communication` | Pas de suivi de la commande, pas de réponse du vendeur |
| `autre` | Qualité perçue, prix, avis vague |

## Notebooks

| Notebook | Contenu |
|---|---|
| `04_etiquetage_moteur2` | Taxonomie, étiquetage automatique par mots-clés, 1 000 avis pré-annotés par IA puis relus (700 entraînement, 150 validation, 150 test), conversion du texte en nombres |
| `05_baseline_bilstm_moteur2` | Baselines (règles, TF-IDF + régression logistique) et BiLSTM : fonction de perte, courbes d'apprentissage |
| `06_bertimbau_moteur2` | Fine-tuning de BERTimbau, 3 graines aléatoires, expérience sur la qualité des étiquettes (relues ou automatiques) |

## Résultats sur le test (150 avis relus)

| Modèle | F1 macro | IC 95 % | Exactitude |
|---|---|---|---|
| Règles (mots-clés) | 0,673 | 0,559 – 0,766 | 0,713 |
| TF-IDF + régression logistique | 0,674 | 0,564 – 0,761 | 0,713 |
| TF-IDF (700 avis relus seuls) | 0,697 | 0,591 – 0,789 | 0,787 |
| BiLSTM | 0,668 | 0,552 – 0,758 | 0,700 |
| **BERTimbau fine-tuné (700 avis relus)** | **0,808** | **0,697 – 0,890** | **0,860** |

Sur 3 graines aléatoires, BERTimbau obtient un F1 macro moyen de 0,786 (écart-type 0,049).

**La qualité des étiquettes compte plus que leur volume.** BERTimbau entraîné sur les 13 986 avis à étiquettes automatiques n'obtient que 0,655, contre 0,808 avec les 700 avis relus seuls.

## Annotation

Les fichiers `outputs/avis_*_annotes.csv` contiennent l'étiquette automatique, la proposition de l'IA avec sa justification, puis l'étiquette retenue après relecture (`etiquette_validee`) et les remarques d'harmonisation.

**Limite :** la relecture s'est faite avec la proposition de l'IA visible, sans réannotation indépendante à l'aveugle.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Télécharger le dataset Olist (Kaggle : *Brazilian E-Commerce Public Dataset by Olist*) et placer `olist_order_reviews_dataset.csv` dans `data/`.

## Reproduire

Depuis ce dossier, exécuter les notebooks dans l'ordre : 04, 05, 06.

- Les avis annotés sont fournis dans `outputs/`. Le notebook 04 les réutilise sans refaire l'annotation.
- Le modèle BERTimbau fine-tuné (`outputs/modeles/bertimbau_moteur2/`, 436 Mo) n'est pas versionné, car il dépasse la limite de 100 Mo de GitHub. Il est régénéré par le notebook 06, en 40 minutes environ sur un Mac à puce Apple.
