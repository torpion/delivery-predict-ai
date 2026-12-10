"""API DeliveryPredict AI 2.0 (FastAPI).

Lancement, depuis la racine du projet :
    uvicorn app.api:app --reload

Documentation interactive : http://127.0.0.1:8000/docs
"""
import json
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.modeles import RACINE, Moteur1, Moteur2

# ---------------------------------------------------------------------------
# Journalisation : chaque appel est ajouté comme une ligne JSON dans logs/appels.jsonl
# ---------------------------------------------------------------------------
LOGS_DIR = os.environ.get("LOGS_DIR", os.path.join(RACINE, "logs"))
os.makedirs(LOGS_DIR, exist_ok=True)
FICHIER_LOGS = os.path.join(LOGS_DIR, "appels.jsonl")


def journaliser(route, entree, sortie, statut, debut):
    ligne = {
        "horodatage": datetime.now(timezone.utc).isoformat(),
        "route": route,
        "statut": statut,
        "latence_ms": round(1000 * (time.perf_counter() - debut), 1),
        "entree": entree,
        "sortie": sortie,
    }
    with open(FICHIER_LOGS, "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


def lire_logs():
    if not os.path.exists(FICHIER_LOGS):
        return []
    with open(FICHIER_LOGS, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------------------
# Chargement des modèles au démarrage (une seule fois, pas à chaque appel)
# ---------------------------------------------------------------------------
moteurs = {}


@asynccontextmanager
async def cycle_de_vie(app):
    """Exécuté au démarrage de l'API : charge les modèles une fois pour toutes."""
    for nom, classe in [("moteur1", Moteur1), ("moteur2", Moteur2)]:
        try:
            moteurs[nom] = classe()
            print(f"{nom} chargé")
        except Exception as erreur:  # un moteur absent ne doit pas empêcher l'autre de fonctionner
            print(f"⚠️ {nom} non chargé : {erreur}")
    yield
    moteurs.clear()


app = FastAPI(
    title="DeliveryPredict AI 2.0",
    description="Moteur 1 : risque de retard d'une commande. Moteur 2 : cause d'un avis client négatif.",
    version="1.0",
    lifespan=cycle_de_vie,
)


# ---------------------------------------------------------------------------
# Schémas des données échangées (validés automatiquement par FastAPI)
# ---------------------------------------------------------------------------
class Commande(BaseModel):
    """Informations connues au moment de la commande. Les champs absents sont imputés."""
    delai_promis_jours: Optional[float] = Field(None, examples=[23.0])
    delai_limite_expedition_jours: Optional[float] = Field(None, examples=[6.0])
    distance_km: Optional[float] = Field(None, examples=[850.0])
    prix_total: Optional[float] = Field(None, examples=[120.0])
    frais_port_total: Optional[float] = Field(None, examples=[22.5])
    ratio_fret_prix: Optional[float] = None
    poids_total_g: Optional[float] = Field(None, examples=[1500])
    volume_total_cm3: Optional[float] = Field(None, examples=[8000])
    nb_articles: Optional[int] = Field(None, examples=[1])
    nb_produits: Optional[int] = Field(None, examples=[1])
    nb_vendeurs: Optional[int] = Field(None, examples=[1])
    nb_mensualites: Optional[int] = Field(None, examples=[3])
    nb_moyens_paiement: Optional[int] = Field(None, examples=[1])
    meme_etat: Optional[int] = Field(None, examples=[0])
    heure_achat: Optional[int] = Field(None, examples=[14])
    customer_state: Optional[str] = Field(None, examples=["RJ"])
    seller_state: Optional[str] = Field(None, examples=["SP"])
    categorie: Optional[str] = Field(None, examples=["bed_bath_table"])
    payment_type: Optional[str] = Field(None, examples=["credit_card"])
    jour_semaine_achat: Optional[int] = Field(None, examples=[2])


class Avis(BaseModel):
    texte: str = Field(..., min_length=2, examples=["O produto chegou quebrado."])


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/sante")
def sante():
    """Vérifie que l'API tourne et indique quels moteurs sont chargés."""
    return {"statut": "ok", "moteurs_charges": sorted(moteurs)}


@app.post("/moteur1/predire")
def predire_retard(commande: Commande):
    debut = time.perf_counter()
    entree = commande.model_dump()
    if "moteur1" not in moteurs:
        journaliser("/moteur1/predire", entree, None, "erreur", debut)
        raise HTTPException(503, "Moteur 1 non chargé : exécutez le notebook 03.")
    if entree["ratio_fret_prix"] is None and entree["prix_total"] and entree["frais_port_total"] is not None:
        entree["ratio_fret_prix"] = entree["frais_port_total"] / entree["prix_total"]
    sortie = moteurs["moteur1"].predire(entree)
    journaliser("/moteur1/predire", entree, sortie, "ok", debut)
    return sortie


@app.post("/moteur2/classer")
def classer_avis(avis: Avis):
    debut = time.perf_counter()
    if "moteur2" not in moteurs:
        journaliser("/moteur2/classer", {"texte": avis.texte}, None, "erreur", debut)
        raise HTTPException(503, "Moteur 2 non chargé : exécutez le notebook 06.")
    sortie = moteurs["moteur2"].classer(avis.texte)
    journaliser("/moteur2/classer", {"texte": avis.texte[:300]}, sortie, "ok", debut)
    return sortie


@app.get("/supervision")
def supervision(derniers: int = 20):
    """Statistiques de fonctionnement calculées à partir du journal des appels."""
    logs = lire_logs()
    stats = {"nb_appels": len(logs), "par_route": {}}
    for route in sorted({l["route"] for l in logs}):
        appels = [l for l in logs if l["route"] == route]
        ok = [l for l in appels if l["statut"] == "ok"]
        bloc = {
            "nb_appels": len(appels),
            "taux_erreur": round(1 - len(ok) / len(appels), 3),
            "latence_moyenne_ms": round(sum(l["latence_ms"] for l in appels) / len(appels), 1),
        }
        if route == "/moteur1/predire" and ok:
            # Surveiller le taux d'alerte permet de détecter une dérive des données
            bloc["taux_alerte"] = round(sum(l["sortie"]["alerte"] for l in ok) / len(ok), 3)
        if route == "/moteur2/classer" and ok:
            bloc["repartition_causes"] = dict(Counter(l["sortie"]["cause"] for l in ok))
        stats["par_route"][route] = bloc
    stats["derniers_appels"] = logs[-derniers:]
    return stats
