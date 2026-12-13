# DeliveryPredict AI 2.0

Projet de certification **RNCP38616** (Alyra) sur les données e-commerce brésiliennes **Olist**, organisé en deux moteurs :

| Dossier | Moteur | Approche | Objectif |
|---|---|---|---|
| [`moteur1-ml/`](moteur1-ml/) | Moteur 1 : prévention | Machine learning, données tabulaires (bloc 03) | Prédire, au moment de la commande, si une livraison arrivera après la date promise |
| [`moteur2-dl/`](moteur2-dl/) | Moteur 2 : compréhension | Deep learning, texte (bloc 05) | Classer les avis clients négatifs selon leur cause (`retard`, `etat_colis`, `suivi_communication`, `autre`) |

Chaque dossier est autonome : il a ses notebooks, son fichier `requirements.txt` et son README.
