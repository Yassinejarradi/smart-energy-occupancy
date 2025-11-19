import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


# === Paths ===
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # remonte depuis /src
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

CSV_PATH = os.path.join(DATA_DIR, "energy_dataset.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "occupancy_model.pkl")


def load_dataset():
    """
    Charge le dataset simulé depuis le CSV.
    """
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset introuvable : {CSV_PATH}")

    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    print(f"Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def prepare_data(df: pd.DataFrame):
    """
    Prépare X (features) et y (target) pour l'entraînement.
    On utilise :
      - day_of_week
      - hour
      - outside_temp
      - inside_temp
      - power_usage
    comme caractéristiques, et occupancy comme cible.
    """
    feature_cols = ["day_of_week", "hour", "outside_temp", "inside_temp", "power_usage"]
    target_col = "occupancy"

    X = df[feature_cols].values
    y = df[target_col].values

    print(f"Shape de X : {X.shape}")
    print(f"Shape de y : {y.shape}")

    return X, y


def train_and_evaluate(X, y):
    """
    Divise les données en train/test,
    entraîne un RandomForestClassifier,
    évalue le modèle, et retourne le modèle entraîné.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"Train set : {X_train.shape[0]} échantillons")
    print(f"Test set  : {X_test.shape[0]} échantillons")

    # Modèle Random Forest
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    print("Modèle RandomForest entraîné.")

    # Évaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy sur le test set : {acc:.3f}\n")

    print("Classification report :")
    print(classification_report(y_test, y_pred))

    return model


def save_model(model):
    """
    Sauvegarde le modèle entraîné dans models/occupancy_model.pkl
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Modèle sauvegardé dans : {MODEL_PATH}")


def main():
    df = load_dataset()
    X, y = prepare_data(df)
    model = train_and_evaluate(X, y)
    save_model(model)


if __name__ == "__main__":
    main()
