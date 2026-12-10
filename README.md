# DeliveryPredict AI 2.0

Projet de certification **RNCP38616** (Alyra), blocs 03 (machine learning) et 05 (deep learning), sur les données e-commerce brésiliennes **Olist**.

Deux moteurs :
- **Moteur 1 (ML, données tabulaires)** : prédire, au moment de la commande, si une livraison arrivera après la date promise.
- **Moteur 2 (DL, texte)** : classer les avis clients négatifs selon leur cause (`retard`, `etat_colis`, `suivi_communication`, `autre`).

## Notebooks et compétences

| Notebook | Contenu | Compétences |
|---|---|---|
| `01_exploration` | Exploration des données Olist | — |
| `02_preparation_moteur1` | Cible, variables connues à la commande, découpage temporel | B03 C2 |
| `03_modeles_moteur1` | Prétraitement (section 2), règle, régression logistique, Random Forest, XGBoost, MLP | B03 C1, C2, C3 |
| `03b_ameliorations_moteur1` | Réglages, historique vendeur, dérive de concept, règles d'alerte | B03 C1, C3 |
| `04_etiquetage_moteur2` | Étiquetage des avis, annotation relue, conversion texte → nombres (section 9) | B05 C1 |
| `05_baseline_bilstm_moteur2` | TF-IDF + régression logistique, BiLSTM (perte, courbes d'apprentissage) | B05 C2, C3 |
| `06_bertimbau_moteur2` | Fine-tuning de BERTimbau, 3 graines, expérience sur la qualité des étiquettes | B05 C2, C3 |
| `07_deploiement` | API FastAPI + interface Streamlit (`app/`) | B05 C4 |
| `08_selection_modeles` | Grille de décision multicritère pour les deux moteurs | B03 C1, B05 C2 |

**Note :** le notebook 03 inclut un MLP (réseau de neurones) comme famille comparée aux modèles classiques sur les données tabulaires. Moins performant que la régression logistique (rappel 30 % contre 39 %), il confirme que le deep learning est réservé au Moteur 2 (texte).

## Résultats principaux

- **Moteur 1** : régression logistique, rappel 40,8 %, ROC-AUC 0,765 sur le test (juin–août 2018), à 12 % d'alertes.
- **Moteur 2** : BERTimbau fine-tuné sur 700 avis relus, F1 macro 0,808 sur le test [IC 95 % 0,697–0,890], +13 points sur la baseline TF-IDF.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Télécharger le dataset Olist (Kaggle : *Brazilian E-Commerce Public Dataset by Olist*) et placer les 9 fichiers CSV dans `data/` (voir `data/LISEZ-MOI.txt`).

## Reproduire

Exécuter les notebooks dans l'ordre (01 → 08). Non inclus dans le dépôt car trop volumineux, et régénérés par les notebooks :
- `outputs/moteur1_dataset.csv` (notebook 02) ;
- `outputs/modeles/bertimbau_moteur2/` (notebook 06, environ 40 minutes sur Mac à puce Apple).

## Lancer l'application

```bash
uvicorn app.api:app --reload          # API
streamlit run app/interface.py        # interface
```
