import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Estimation du taux d'intérêt", page_icon="💰")

FICHIER_HISTORIQUE = "historique_predictions.csv"

# ---------- Chargement ----------
@st.cache_resource
def charger_modele():
    modele = joblib.load("modele_taux.joblib")
    with open("infos_modele.json") as f:
        infos = json.load(f)
    stats = pd.read_csv("stats_reference.csv", index_col=0)
    return modele, infos, stats

modele, infos, stats = charger_modele()

OBJETS = {
    "Consolidation de dettes": "debt_consolidation",
    "Carte de crédit": "credit_card",
    "Travaux dans le logement": "home_improvement",
    "Achat important": "major_purchase",
    "Petite entreprise": "small_business",
    "Voiture": "car",
    "Frais médicaux": "medical",
    "Déménagement": "moving",
    "Vacances": "vacation",
    "Achat d'un logement": "house",
    "Mariage": "wedding",
    "Autre": "other",
}
LOGEMENTS = {
    "Propriétaire avec crédit immobilier": "MORTGAGE",
    "Locataire": "RENT",
    "Propriétaire sans crédit": "OWN",
    "Autre": "OTHER",
}
VERIFICATIONS = {
    "Non vérifié": "Not Verified",
    "Source vérifiée": "Source Verified",
    "Vérifié": "Verified",
}
VARIABLES_SUIVIES = ["loan_amnt", "term", "dti", "revol_util", "anciennete_credit",
                     "open_acc", "total_acc", "mort_acc", "pub_rec", "pub_rec_bankruptcies",
                     "ratio_pret_revenu", "log_annual_inc", "log_revol_bal"]

onglet_estimation, onglet_suivi = st.tabs(["🔮 Estimation", "📊 Monitoring"])

# ---------- Onglet 1 : Estimation ----------
with onglet_estimation:
    st.title("💰 Estimation du taux d'intérêt d'un prêt")
    st.write("Renseignez le profil de l'emprunteur pour obtenir une estimation du taux. "
             "Le modèle a été entraîné sur 316 000 prêts Lending Club (2007–2016).")

    with st.form("formulaire"):
        st.subheader("Le prêt")
        c1, c2 = st.columns(2)
        montant = c1.number_input("Montant demandé ($)", 500, 40000, 12000, step=500)
        duree = c2.selectbox("Durée", [36, 60], format_func=lambda m: f"{m} mois")
        objet = st.selectbox("Objet du prêt", list(OBJETS))

        st.subheader("L'emprunteur")
        c1, c2 = st.columns(2)
        revenu = c1.number_input("Revenu annuel ($)", 4000, 2000000, 64000, step=1000)
        dti = c2.number_input("Taux d'endettement (%)", 0.0, 100.0, 17.0, step=0.5)
        logement = c1.selectbox("Logement", list(LOGEMENTS))
        verification = c2.selectbox("Vérification du revenu", list(VERIFICATIONS))

        st.subheader("Historique de crédit")
        c1, c2 = st.columns(2)
        revol_util = c1.number_input("Utilisation du crédit renouvelable (%)", 0.0, 150.0, 55.0, step=1.0)
        revol_bal = c2.number_input("Solde du crédit renouvelable ($)", 0, 2000000, 11000, step=500)
        anciennete = c1.number_input("Ancienneté du premier crédit (années)", 0.0, 70.0, 14.0, step=0.5)
        open_acc = c2.number_input("Crédits ouverts", 0, 90, 10)
        total_acc = c1.number_input("Crédits au total", 0, 150, 24)
        mort_acc = c2.number_input("Crédits immobiliers", 0, 35, 1)
        pub_rec = c1.number_input("Incidents de paiement publics", 0, 90, 0)
        faillites = c2.number_input("Faillites", 0, 10, 0)

        with st.expander("Paramètres avancés"):
            annee = st.selectbox("Année de référence du marché", [2016, 2015, 2014, 2013, 2012],
                                 help="Le modèle ne connaît que les années 2007 à 2016.")
            liste = st.selectbox("Statut de mise en liste (Lending Club)", ["f", "w"])

        valider = st.form_submit_button("Estimer le taux")

    if valider:
        saisie = pd.DataFrame([{
            "loan_amnt": montant,
            "term": duree,
            "dti": dti,
            "open_acc": open_acc,
            "pub_rec": pub_rec,
            "revol_util": revol_util,
            "total_acc": total_acc,
            "mort_acc": mort_acc,
            "pub_rec_bankruptcies": faillites,
            "annee_emission": annee,
            "anciennete_credit": anciennete,
            "ratio_pret_revenu": round(montant / revenu, 3),
            "log_annual_inc": np.log1p(revenu),
            "log_revol_bal": np.log1p(revol_bal),
            "home_ownership": LOGEMENTS[logement],
            "verification_status": VERIFICATIONS[verification],
            "purpose": OBJETS[objet],
            "initial_list_status": liste,
        }])

        X = pd.get_dummies(saisie).reindex(columns=infos["colonnes"], fill_value=0).astype(float)
        taux = float(modele.predict(X)[0])
        mae = infos["mae_test"]

        st.metric("Taux d'intérêt estimé", f"{taux:.2f} %")
        st.info(f"Fourchette indicative : {max(taux - mae, 0):.1f} % à {taux + mae:.1f} % "
                f"(erreur moyenne du modèle : ± {mae:.1f} point).")

        # Monitoring niveau 1 : saisie hors des données d'entraînement
        hors_domaine = [col for col in VARIABLES_SUIVIES
                        if not stats.loc[col, "min"] <= X[col].iloc[0] <= stats.loc[col, "max"]]
        if hors_domaine:
            st.warning("Certaines valeurs sortent des données d'entraînement : "
                       + ", ".join(hors_domaine) + ". L'estimation est moins fiable.")

        # Monitoring niveau 2 : enregistrement de la prédiction
        enreg = saisie.copy()
        enreg["taux_predit"] = round(taux, 2)
        enreg["hors_domaine"] = len(hors_domaine)
        enreg["date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        enreg.to_csv(FICHIER_HISTORIQUE, mode="a", index=False,
                     header=not os.path.exists(FICHIER_HISTORIQUE))

    st.caption("Projet final – Bootcamp Data Scientist GoMyCode – Mustapha Ismail. "
               "Estimation indicative : le modèle n'utilise pas le score de crédit de l'emprunteur.")

# ---------- Onglet 2 : Monitoring ----------
with onglet_suivi:
    st.header("📊 Suivi du modèle")
    st.write(f"Performance mesurée sur le jeu de test : MAE {infos['mae_test']} point, "
             f"R² {infos['r2_test']}.")

    if not os.path.exists(FICHIER_HISTORIQUE):
        st.info("Aucune prédiction enregistrée pour le moment. Faites une estimation dans le premier onglet.")
    else:
        hist = pd.read_csv(FICHIER_HISTORIQUE)

        c1, c2, c3 = st.columns(3)
        c1.metric("Prédictions", len(hist))
        c2.metric("Taux moyen prédit", f"{hist['taux_predit'].mean():.2f} %")
        c3.metric("Saisies hors domaine", int((hist["hors_domaine"] > 0).sum()))

        st.subheader("Taux prédits au fil du temps")
        st.line_chart(hist.set_index("date")["taux_predit"])

        # Monitoring niveau 3 : dérive des données
        st.subheader("Dérive des données")
        st.caption("Écart entre la moyenne des saisies et la moyenne d'entraînement, "
                   "en nombre d'écarts-types. Au-delà de 0,5 : dérive à surveiller.")
        derive = pd.DataFrame({
            "Moyenne entraînement": stats.loc[VARIABLES_SUIVIES, "mean"],
            "Moyenne saisies": hist[VARIABLES_SUIVIES].mean(),
        })
        derive["Écart (écarts-types)"] = ((derive["Moyenne saisies"] - derive["Moyenne entraînement"])
                                          / stats.loc[VARIABLES_SUIVIES, "std"])
        derive["Statut"] = np.where(derive["Écart (écarts-types)"].abs() > 0.5, "⚠️ À surveiller", "✅ OK")
        st.dataframe(derive.round(2))

        st.download_button("Télécharger l'historique (CSV)", hist.to_csv(index=False),
                           "historique_predictions.csv", "text/csv")

    st.caption("Limite : sur Streamlit Community Cloud, l'historique est remis à zéro quand "
               "l'application redémarre. En production, il serait stocké dans une base de données.")
