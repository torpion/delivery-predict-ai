# Déploiement et sélection des modèles

Ce dossier réunit ce qui concerne **les deux moteurs à la fois** :

| Élément | Contenu |
|---|---|
| `07_deploiement` | Versionnement des modèles (registre avec empreintes SHA-256), tests de l'API, supervision |
| `08_selection_modeles` | Comparaison des modèles des deux moteurs : performances, temps de réponse, taille, temps d'entraînement, interprétabilité, besoin en données ; grille de décision pondérée et test de sensibilité |
| `app/modeles.py` | Chargement des modèles et fonctions de prédiction |
| `app/api.py` | API FastAPI : `/moteur1/predire`, `/moteur2/classer`, `/supervision`, `/sante` |
| `app/interface.py` | Interface Streamlit : onglets Moteur 1, Moteur 2 et Supervision |

## Architecture

```
 moteur1-ml/outputs/modeles/ ─┐    app/api.py (FastAPI)          app/interface.py (Streamlit)
                              ├──► /moteur1/predire        ◄───  Onglet Moteur 1
 moteur2-dl/outputs/modeles/ ─┘    /moteur2/classer        ◄───  Onglet Moteur 2
                                   /supervision, /sante    ◄───  Onglet Supervision
                                            │
                                            ▼
                                   logs/appels.jsonl (journal de chaque appel)
```

Les modèles sont lus directement dans le dossier de chaque moteur. Les deux moteurs restent étanches : deux routes séparées, et aucune donnée du Moteur 2 n'entre dans le Moteur 1.

## Prérequis

- Moteur 1 : notebooks 02 et 03 exécutés dans `moteur1-ml/` (modèles fournis, jeu `moteur1_dataset.csv` régénéré par le notebook 02).
- Moteur 2 : notebook 06 exécuté dans `moteur2-dl/`, pour produire `outputs/modeles/bertimbau_moteur2/` (non versionné, 436 Mo).

```bash
pip install -r requirements.txt
```

## Lancer l'application

Depuis ce dossier `deploiement/`, dans deux terminaux :

```bash
uvicorn app.api:app --reload          # API : documentation interactive sur http://127.0.0.1:8000/docs
streamlit run app/interface.py        # interface : http://localhost:8501
```

Modèle du Moteur 1 : régression logistique par défaut ; `MOTEUR1_MODELE=mlp` ou `MOTEUR1_MODELE=xgboost` pour en changer.

## Sélection retenue

- **Moteur 1** : régression logistique, plus performante, plus rapide et plus interprétable que le MLP, Random Forest et XGBoost sur ces données tabulaires.
- **Moteur 2** : BERTimbau fine-tuné (F1 macro 0,808 contre 0,674 pour TF-IDF), avec un temps de réponse compatible avec l'API.
