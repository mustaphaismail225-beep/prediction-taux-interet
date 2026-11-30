import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Estimation du taux d'intérêt", page_icon="💰")

# ---------- 1) Chargement du modèle ----------
@st.cache_resource
def charger_modele():
    modele = joblib.load("modele_taux.joblib")
    with open("infos_modele.json") as f:
        infos = json.load(f)
    return modele, infos

modele, infos = charger_modele()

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

# ---------- 2) Formulaire ----------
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

# ---------- 3) Préparation et 4) Prédiction ----------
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
            f"(erreur moyenne du modèle : ± {mae} point).")

st.caption("Projet final – Bootcamp Data Scientist GoMyCode – Mustapha Ismail. "
           "Estimation indicative : le modèle n'utilise pas le score de crédit de l'emprunteur.")
