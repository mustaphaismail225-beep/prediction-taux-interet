# 💰 Prédiction du taux d'intérêt d'un prêt bancaire

Projet final du Bootcamp Data Scientist GoMyCode – **Mustapha Ismail**

🔗 **Application en ligne :** https://prediction-taux-interet.streamlit.app/

🎬 **Vidéo de démonstration :** [Voir la démo](https://drive.google.com/file/d/1gRpLtpfq-2vepz0gM_Xm9d-_85SQGrLz/view?usp=sharing)

## Objectif
Estimer le taux d'intérêt d'un prêt à partir du profil de l'emprunteur, avec un modèle de régression.

## Données
Prêts Lending Club (Kaggle) : 396 030 prêts et 27 variables, de 2007 à 2016.
Les données ne sont pas incluses dans ce dépôt (100 Mo). Source : Source : [Lending Club Loan Data sur Kaggle](https://www.kaggle.com/datasets/sahilnbajaj/lending-club-loan-data)

## Démarche

| Phase | Contenu | Notebook |
|---|---|---|
| 1 | Nettoyage, valeurs aberrantes, feature engineering, détection de fuites de données | `phase1_exploration.ipynb` |
| 2 | Visualisation, corrélations, comparaison de modèles | `phase2_visualisation.ipynb` |
| 3 | Réglage des hyperparamètres et évaluation finale | `phase3_modelisation.ipynb` |
| 4 | Déploiement Streamlit et monitoring | `app.py` |

## Résultats (jeu de test : 79 042 prêts)

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (moyenne) | 3,59 | 4,49 | 0,00 |
| **Gradient boosting (final)** | **2,36** | **3,00** | **0,55** |

- L'erreur moyenne baisse de **34 %** par rapport à la baseline.
- 51 % des prêts sont prédits à moins de 2 points, 83 % à moins de 4 points.
- Scores d'entraînement et de test proches : pas de surajustement.

## Points clés
- **Deux fuites de données évitées** : les variables calculées à partir du taux (`grade`, `sub_grade`, `installment`), et le code postal, qui révélait le statut final du prêt.
- **Variables les plus importantes** : utilisation du crédit renouvelable, durée du prêt et année du prêt.

## Déploiement et monitoring
- Le modèle est exporté avec `joblib` et déployé sur **Streamlit Community Cloud** depuis ce dépôt GitHub. Chaque modification du dépôt met l'application à jour.
- L'onglet **Monitoring** de l'application signale les saisies hors des données d'entraînement, enregistre les prédictions et mesure la dérive des données.

## Limites et pistes d'amélioration
- Le score de crédit de l'emprunteur n'est pas dans les données, ce qui limite la précision.
- Le modèle surestime les taux très bas et sous-estime les taux très élevés.
- Pistes : validation temporelle, analyse des erreurs extrêmes, courbes d'apprentissage, stockage du monitoring dans une base de données.

## Structure du dépôt
- `phase1_exploration.ipynb`, `phase2_visualisation.ipynb`, `phase3_modelisation.ipynb` : notebooks
- `app.py` : application Streamlit
- `modele_taux.joblib` : modèle entraîné
- `infos_modele.json` : colonnes, version de scikit-learn et scores
- `stats_reference.csv` : statistiques d'entraînement pour le monitoring
- `requirements.txt` : bibliothèques

## Outils
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Google Colab, GitHub
