"""Chargement des modèles entraînés et fonctions de prédiction des deux moteurs.

Ce module est utilisé par l'API (api.py). Il ne dépend pas de FastAPI : on peut
aussi l'importer directement dans un notebook pour tester les prédictions.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

# RACINE = dossier deploiement/ ; DEPOT = racine du dépôt (qui contient moteur1-ml/ et moteur2-dl/).
# Les modèles sont lus dans le dossier de chaque moteur ; on peut changer ces chemins
# avec les variables d'environnement MODELES_M1_DIR et MODELES_M2_DIR.
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPOT = os.path.dirname(RACINE)
MODELES_M1_DIR = os.environ.get("MODELES_M1_DIR", os.path.join(DEPOT, "moteur1-ml", "outputs", "modeles"))
MODELES_M2_DIR = os.environ.get("MODELES_M2_DIR", os.path.join(DEPOT, "moteur2-dl", "outputs", "modeles"))

# Modèle utilisé par le Moteur 1 : "logreg" (retenu au notebook 03), "mlp" (deep learning) ou "xgboost"
MOTEUR1_MODELE = os.environ.get("MOTEUR1_MODELE", "logreg")

NOMS_MOTEUR1 = {"mlp": "MLP (PyTorch)", "xgboost": "XGBoost", "logreg": "Régression logistique"}
ETIQUETTES_M2 = ["retard", "etat_colis", "suivi_communication", "autre"]


# ---------------------------------------------------------------------------
# Moteur 1 : prédiction des retards
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Même architecture que dans le notebook 03 (obligatoire pour recharger les poids)."""

    def __init__(self, n_entrees, couches=(128, 64), dropout=0.3):
        super().__init__()
        blocs, taille = [], n_entrees
        for n in couches:
            blocs += [nn.Linear(taille, n), nn.ReLU(), nn.Dropout(dropout)]
            taille = n
        blocs.append(nn.Linear(taille, 1))
        self.reseau = nn.Sequential(*blocs)

    def forward(self, x):
        return self.reseau(x).squeeze(1)


class Moteur1:
    def __init__(self, type_modele=MOTEUR1_MODELE):
        with open(os.path.join(MODELES_M1_DIR, "config_moteur1.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        self.preprocess = joblib.load(os.path.join(MODELES_M1_DIR, "preprocess_moteur1.joblib"))
        self.variables = self.config["variables_numeriques"] + self.config["variables_categorielles"]
        self.type_modele = type_modele
        self.nom_modele = NOMS_MOTEUR1[type_modele]
        self.seuil = self.config["seuils"][self.nom_modele]

        if type_modele == "mlp":
            sauvegarde = torch.load(os.path.join(MODELES_M1_DIR, "mlp_moteur1.pt"), map_location="cpu")
            self.modele = MLP(sauvegarde["n_entrees"], sauvegarde["couches"], sauvegarde["dropout"])
            self.modele.load_state_dict(sauvegarde["poids"])
            self.modele.eval()
        elif type_modele == "xgboost":
            from xgboost import XGBClassifier
            self.modele = XGBClassifier()
            self.modele.load_model(os.path.join(MODELES_M1_DIR, "xgboost_moteur1.json"))
        else:
            self.modele = joblib.load(os.path.join(MODELES_M1_DIR, "logreg_moteur1.joblib"))

    def _tableau(self, commande: dict) -> pd.DataFrame:
        """Met la commande au format attendu par le prétraitement du notebook 03."""
        commande = dict(commande)
        # Ratio fret / prix : recalculé à partir du prix et des frais de port s'il n'est pas fourni
        if commande.get("ratio_fret_prix") is None and commande.get("prix_total") and \
                commande.get("frais_port_total") is not None:
            commande["ratio_fret_prix"] = commande["frais_port_total"] / commande["prix_total"]

        # Type des modalités vues à l'entraînement, pour chaque variable catégorielle
        # (jour_semaine_achat est un entier : une modalité inconnue doit rester un nombre)
        encodeur = self.preprocess.named_transformers_["cat"]
        categories = dict(zip(self.config["variables_categorielles"], encodeur.categories_))

        ligne = {}
        for v in self.config["variables_numeriques"]:
            valeur = commande.get(v)
            ligne[v] = np.nan if valeur is None else float(valeur)  # NaN → imputé par la médiane
        for v in self.config["variables_categorielles"]:
            valeur = commande.get(v)
            if valeur is None:  # modalité inconnue → gérée par le OneHotEncoder
                valeur = -1 if categories[v].dtype.kind in "iuf" else "inconnu"
            ligne[v] = valeur
        return pd.DataFrame([ligne])[self.variables]

    def predire(self, commande: dict) -> dict:
        X = self.preprocess.transform(self._tableau(commande))
        if self.type_modele == "mlp":
            with torch.no_grad():
                proba = torch.sigmoid(self.modele(torch.tensor(np.asarray(X, dtype=np.float32)))).item()
        else:
            proba = float(self.modele.predict_proba(X)[0, 1])
        return {
            "probabilite_retard": round(proba, 4),
            "alerte": bool(proba >= self.seuil),
            "seuil": round(self.seuil, 4),
            "modele": self.nom_modele,
        }


# ---------------------------------------------------------------------------
# Moteur 2 : cause des avis négatifs
# ---------------------------------------------------------------------------
class Moteur2:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dossier = os.path.join(MODELES_M2_DIR, "bertimbau_moteur2")
        self.tokenizer = AutoTokenizer.from_pretrained(dossier)
        self.modele = AutoModelForSequenceClassification.from_pretrained(dossier)
        self.modele.eval()
        with open(os.path.join(dossier, "config_inference.json")) as f:
            self.max_len = json.load(f)["max_len"]
        self.id2label = {int(k): v for k, v in self.modele.config.id2label.items()}

    def classer(self, texte: str) -> dict:
        enc = self.tokenizer(texte, truncation=True, max_length=self.max_len, return_tensors="pt")
        with torch.no_grad():
            probas = torch.softmax(self.modele(**enc).logits, dim=1)[0].numpy()
        classement = sorted(enumerate(probas), key=lambda x: -x[1])
        return {
            "cause": self.id2label[classement[0][0]],
            "confiance": round(float(classement[0][1]), 4),
            "probabilites": {self.id2label[i]: round(float(p), 4) for i, p in classement},
            "modele": "BERTimbau fine-tuné",
        }

