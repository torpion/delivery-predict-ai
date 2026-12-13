"""Interface DeliveryPredict AI 2.0 (Streamlit).

L'interface n'utilise jamais les modèles directement : elle appelle l'API.
Lancement, depuis la racine du projet (l'API doit tourner en parallèle) :
    streamlit run app/interface.py
"""
import json
import os

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://127.0.0.1:8000")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="DeliveryPredict AI 2.0", layout="wide")
st.title("DeliveryPredict AI 2.0")


def appeler(methode, route, **kwargs):
    """Appelle l'API et affiche une erreur lisible si elle ne répond pas."""
    try:
        reponse = requests.request(methode, f"{API}{route}", timeout=60, **kwargs)
        reponse.raise_for_status()
        return reponse.json()
    except requests.RequestException as erreur:
        st.error(f"L'API ne répond pas ({erreur}). Lancez-la avec : uvicorn app.api:app")
        return None


sante = appeler("GET", "/sante")
if sante:
    st.caption(f"API connectée — moteurs chargés : {', '.join(sante['moteurs_charges']) or 'aucun'}")

onglet1, onglet2, onglet3 = st.tabs(["Moteur 1 : risque de retard", "Moteur 2 : cause d'un avis",
                                     "Supervision"])

# ---------------------------------------------------------------------------
# Moteur 1
# ---------------------------------------------------------------------------
with onglet1:
    st.subheader("Cette commande risque-t-elle d'arriver en retard ?")
    st.write("Saisissez les informations connues **au moment de la commande**, "
             "ou chargez une commande réelle de la période de test.")

    @st.cache_data
    def commandes_test():
        chemin = os.path.join(os.path.dirname(RACINE), "moteur1-ml", "outputs", "moteur1_dataset.csv")
        if not os.path.exists(chemin):
            return None
        df = pd.read_csv(chemin)
        return df[df["jeu"] == "test"].reset_index(drop=True)

    exemples = commandes_test()
    if exemples is not None and st.button("Charger une commande réelle au hasard"):
        # to_json puis json.loads : convertit les types numpy en types Python (sinon l'envoi JSON échoue)
        st.session_state["commande"] = json.loads(exemples.sample(1).iloc[0].to_json())
    c = st.session_state.get("commande", {})

    col1, col2, col3 = st.columns(3)
    with col1:
        etats = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "ES", "PE", "CE", "PA",
                 "MT", "MA", "MS", "PB", "PI", "RN", "AL", "SE", "TO", "RO", "AM", "AC", "AP", "RR"]
        etat_client = st.selectbox("État du client", etats,
                                   index=etats.index(c["customer_state"]) if c.get("customer_state") in etats else 1)
        etat_vendeur = st.selectbox("État du vendeur", etats,
                                    index=etats.index(c["seller_state"]) if c.get("seller_state") in etats else 0)
        distance = st.number_input("Distance vendeur → client (km)", 0.0, 4000.0,
                                   float(c.get("distance_km") or 500.0))
    with col2:
        delai_promis = st.number_input("Délai de livraison promis (jours)", 1.0, 160.0,
                                       float(c.get("delai_promis_jours") or 23.0))
        prix = st.number_input("Prix total (R$)", 0.0, 10000.0, float(c.get("prix_total") or 120.0))
        fret = st.number_input("Frais de port (R$)", 0.0, 1000.0, float(c.get("frais_port_total") or 20.0))
    with col3:
        poids = st.number_input("Poids total (g)", 0.0, 50000.0, float(c.get("poids_total_g") or 1500.0))
        nb_articles = st.number_input("Nombre d'articles", 1, 20, int(c.get("nb_articles") or 1))
        categorie = st.text_input("Catégorie (anglais)", c.get("categorie") or "bed_bath_table")

    if st.button("Prédire le risque de retard", type="primary"):
        commande = {k: v for k, v in c.items()
                    if k in {"delai_limite_expedition_jours", "volume_total_cm3", "nb_produits",
                             "nb_vendeurs", "nb_mensualites", "nb_moyens_paiement", "heure_achat",
                             "payment_type", "jour_semaine_achat"}}
        commande.update({
            "customer_state": etat_client, "seller_state": etat_vendeur,
            "meme_etat": int(etat_client == etat_vendeur), "distance_km": distance,
            "delai_promis_jours": delai_promis, "prix_total": prix, "frais_port_total": fret,
            "poids_total_g": poids, "nb_articles": nb_articles, "categorie": categorie,
        })
        resultat = appeler("POST", "/moteur1/predire", json=commande)
        if resultat:
            m1, m2 = st.columns(2)
            m1.metric("Probabilité de retard (score)", f"{resultat['probabilite_retard']:.0%}")
            m2.metric("Décision", "⚠️ ALERTE" if resultat["alerte"] else "Pas d'alerte")
            st.caption(f"Modèle : {resultat['modele']} — seuil d'alerte : {resultat['seuil']:.2f} "
                       "(calibré pour alerter sur 12 % des commandes)")
            if "en_retard" in c:
                st.info(f"Réalité pour cette commande : {'en retard' if c['en_retard'] else 'à l’heure'}")

# ---------------------------------------------------------------------------
# Moteur 2
# ---------------------------------------------------------------------------
with onglet2:
    st.subheader("Pourquoi ce client est-il mécontent ?")
    exemples_avis = {
        "(saisie libre)": "",
        "Colis cassé": "O produto chegou quebrado, a caixa estava toda amassada.",
        "Non reçu": "Comprei há um mês e até agora nada.",
        "Pas de réponse": "Ninguém responde meus e-mails, não sei onde está meu pedido.",
        "Qualité": "Achei a qualidade do tecido muito fraca.",
    }
    choix = st.selectbox("Exemple", list(exemples_avis))
    texte = st.text_area("Avis client (portugais)", exemples_avis[choix], height=100)

    if st.button("Identifier la cause", type="primary") and texte.strip():
        resultat = appeler("POST", "/moteur2/classer", json={"texte": texte})
        if resultat:
            libelles = {"retard": "Retard / non reçu", "etat_colis": "État du colis",
                        "suivi_communication": "Suivi / communication", "autre": "Autre"}
            st.metric("Cause identifiée", libelles[resultat["cause"]], f"confiance {resultat['confiance']:.0%}")
            probas = pd.Series(resultat["probabilites"]).rename(index=libelles)
            st.bar_chart(probas)

# ---------------------------------------------------------------------------
# Supervision
# ---------------------------------------------------------------------------
with onglet3:
    st.subheader("Supervision de l'API")
    st.write("Statistiques calculées à partir du journal des appels (`logs/appels.jsonl`).")
    if st.button("Actualiser"):
        st.rerun()
    stats = appeler("GET", "/supervision", params={"derniers": 50})
    if stats:
        st.metric("Nombre total d'appels", stats["nb_appels"])
        for route, bloc in stats["par_route"].items():
            st.markdown(f"**{route}**")
            cols = st.columns(3)
            cols[0].metric("Appels", bloc["nb_appels"])
            cols[1].metric("Latence moyenne", f"{bloc['latence_moyenne_ms']:.0f} ms")
            cols[2].metric("Taux d'erreur", f"{bloc['taux_erreur']:.0%}")
            if "taux_alerte" in bloc:
                st.write(f"Taux d'alerte : {bloc['taux_alerte']:.0%} (attendu ≈ 12 % ; "
                         "un écart durable signale une dérive des données)")
            if "repartition_causes" in bloc:
                st.bar_chart(pd.Series(bloc["repartition_causes"]))
        if stats["derniers_appels"]:
            st.markdown("**Derniers appels**")
            st.dataframe(pd.DataFrame(stats["derniers_appels"])[["horodatage", "route", "statut", "latence_ms"]]
                         .iloc[::-1], use_container_width=True)
