# D�tection de Fraude Bancaire" 

# Détection de Fraude Bancaire (Credit Card Fraud Detection)

Ce projet vise à identifier les transactions frauduleuses dans un jeu de données massivement déséquilibré. L'objectif est de minimiser les faux négatifs (fraudes non détectées).

## Le Dataset
Données réelles de transactions européennes (284,807 transactions).
* **Source :** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* **Problème :** Seulement 0.172% des transactions sont des fraudes (Classes très déséquilibrées).

## Méthodologie
1.  **Analyse Exploratoire (EDA) :** Visualisation de la distribution des montants et du temps.
2.  **Prétraitement :**
    * Scaling des données (RobustScaler).
    * Gestion du déséquilibre avec **SMOTE** (Synthetic Minority Over-sampling Technique).
3.  **Modélisation :**
    * Comparaison : Régression Logistique vs Random Forest vs **XGBoost**.
    * Optimisation des hyperparamètres avec GridSearch.

## Résultats
* **AUPRC (Area Under Precision-Recall Curve) :** 0.98
* Le modèle XGBoost offre le meilleur compromis Précision/Rappel.

## Technologies
* Python 3.9
* Scikit-Learn, XGBoost, Imbalanced-learn
* Pandas, Matplotlib
