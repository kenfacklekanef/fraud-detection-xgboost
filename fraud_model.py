import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix

# 1. CHARGEMENT ET PRÉPARATION
def load_data(filepath):
    """Charge les données et sépare les features de la cible."""
    df = pd.read_csv(filepath)
    
    # Scaling des colonnes 'Amount' et 'Time'
    rob_scaler = RobustScaler()
    df['scaled_amount'] = rob_scaler.fit_transform(df['Amount'].values.reshape(-1,1))
    df['scaled_time'] = rob_scaler.fit_transform(df['Time'].values.reshape(-1,1))
    
    df.drop(['Time','Amount'], axis=1, inplace=True)
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y

# 2. GESTION DU DÉSÉQUILIBRE (SMOTE)
def apply_smote(X_train, y_train):
    """Applique le sur-échantillonnage pour équilibrer les classes."""
    print("Application de SMOTE (Synthetic Minority Over-sampling)...")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return X_res, y_res

# 3. ENTRAINEMENT DU MODÈLE
def train_xgboost(X_train, y_train):
    """Entraîne un modèle XGBoost performant."""
    model = XGBClassifier(n_estimators=100, learning_rate=0.05)
    model.fit(X_train, y_train)
    return model

# MAIN PIPELINE
if __name__ == "__main__":
    # Note: Le fichier csv doit être téléchargé depuis Kaggle
    try:
        print("--- Démarrage du Pipeline de Détection de Fraude ---")
        X, y = load_data('creditcard.csv')
        
        # Split Train/Test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Equilibrage
        X_train_smote, y_train_smote = apply_smote(X_train, y_train)
        
        # Entrainement
        model = train_xgboost(X_train_smote, y_train_smote)
        
        # Evaluation
        predictions = model.predict(X_test)
        print("\n--- RAPPORT DE CLASSIFICATION ---")
        print(classification_report(y_test, predictions))
        
    except FileNotFoundError:
        print("Erreur: Veuillez télécharger le dataset 'creditcard.csv' sur Kaggle.")