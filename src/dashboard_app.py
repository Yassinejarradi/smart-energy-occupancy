import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# === Paths ===
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # remonte depuis /src
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

CSV_PATH = os.path.join(DATA_DIR, "energy_dataset.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "occupancy_model.pkl")


# === Helpers ===
@st.cache_resource
def load_model():
    """
    Charge le modèle RandomForest entraîné.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    return model


@st.cache_data
def load_dataset_sample(n_rows=300):
    """
    Charge un échantillon du dataset pour affichage.
    """
    if not os.path.exists(CSV_PATH):
        return None

    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    if len(df) > n_rows:
        df = df.sample(n_rows, random_state=42).sort_values("timestamp")
    return df


def predict_occupancy(model, day_of_week, hour, outside_temp, inside_temp, power_usage):
    """
    Utilise le modèle pour prédire l'occupation à partir des features.
    """
    X = np.array([[day_of_week, hour, outside_temp, inside_temp, power_usage]])
    proba = model.predict_proba(X)[0]  # [p(0), p(1)]
    pred = int(model.predict(X)[0])
    return pred, float(proba[1])


# === Main app ===
def main():
    st.set_page_config(
        page_title="Smart Energy & Occupancy – AI + IoT",
        page_icon="🏠",
        layout="centered",
    )

    st.title("🏠 Smart Energy & Occupancy (AI + IoT Simulation)")
    st.write(
        """
        Ce dashboard simule une **maison intelligente** avec des capteurs IoT
        (énergie, température, temps), et utilise un modèle de **Machine Learning**
        pour prédire si le logement est **occupé** ou non.
        """
    )

    # Charger le modèle
    try:
        model = load_model()
    except FileNotFoundError as e:
        st.error(
            "Modèle introuvable. Assure-toi d'avoir exécuté `train_occupancy_model.py` "
            "pour générer `models/occupancy_model.pkl`."
        )
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        ["🔮 Prédiction manuelle", "📊 Aperçu des données", "📌 Explication des features"]
    )

    # --- Onglet 1 : Prédiction manuelle ---
    with tab1:
        st.subheader("🔮 Tester un scénario d'occupation")

        col1, col2 = st.columns(2)

        with col1:
            day_name_to_idx = {
                "Lundi": 0,
                "Mardi": 1,
                "Mercredi": 2,
                "Jeudi": 3,
                "Vendredi": 4,
                "Samedi": 5,
                "Dimanche": 6,
            }
            day_label = st.selectbox(
                "Jour de la semaine",
                list(day_name_to_idx.keys()),
                index=2,  # Mercredi
            )
            day_of_week = day_name_to_idx[day_label]

            hour = st.slider("Heure (0–23)", min_value=0, max_value=23, value=19, step=1)

        with col2:
            outside_temp = st.slider(
                "Température extérieure (°C)", min_value=-5.0, max_value=40.0, value=12.0, step=0.5
            )
            inside_temp = st.slider(
                "Température intérieure (°C)", min_value=10.0, max_value=30.0, value=21.5, step=0.5
            )

        power_usage = st.slider(
            "Consommation électrique (W)", min_value=100.0, max_value=3000.0, value=600.0, step=50.0
        )

        st.write("---")
        st.write("### 🔧 Récapitulatif des paramètres")
        st.write(f"- Jour : **{day_label}** (index = {day_of_week})")
        st.write(f"- Heure : **{hour}h**")
        st.write(f"- Température extérieure : **{outside_temp}°C**")
        st.write(f"- Température intérieure : **{inside_temp}°C**")
        st.write(f"- Puissance électrique : **{power_usage} W**")

        if st.button("Lancer la prédiction d'occupation"):
            pred, proba_occ = predict_occupancy(
                model,
                day_of_week=day_of_week,
                hour=hour,
                outside_temp=outside_temp,
                inside_temp=inside_temp,
                power_usage=power_usage,
            )

            st.write("---")
            if pred == 1:
                st.success(
                    f"✅ Le modèle prédit que **le logement est OCCUPÉ** "
                    f"(proba ≈ {proba_occ*100:.1f} %)"
                )
            else:
                st.warning(
                    f"🚪 Le modèle prédit que **le logement est INOCCUPÉ** "
                    f"(proba d'occupation ≈ {proba_occ*100:.1f} %)"
                )

            st.write("Niveau d'occupation estimé :")
            st.progress(min(max(proba_occ, 0.0), 1.0))

    # --- Onglet 2 : Aperçu des données ---
    with tab2:
        st.subheader("📊 Échantillon du dataset simulé")

        df = load_dataset_sample()
        if df is None:
            st.warning(
                "Dataset introuvable. Assure-toi d'avoir exécuté `energy_simulator.py` "
                "pour générer `data/processed/energy_dataset.csv`."
            )
        else:
            st.write("Aperçu des données :")
            st.dataframe(df.head(20))

            st.write("Distribution de `occupancy` (0 = vide, 1 = occupé) :")
            st.bar_chart(df["occupancy"].value_counts())

            st.write("Évolution de la consommation sur l'échantillon :")
            st.line_chart(df.set_index("timestamp")["power_usage"])

    # --- Onglet 3 : Explication des features ---
    with tab3:
        st.subheader("📌 Comment le modèle réfléchit ? (explication pédagogique)")

        st.markdown(
            """
            Le modèle utilise **5 variables d'entrée** :

            1. `day_of_week` : jour de la semaine (0 = Lundi, ..., 6 = Dimanche)  
            2. `hour` : heure de la journée (0–23)  
            3. `outside_temp` : température extérieure en °C  
            4. `inside_temp` : température intérieure en °C  
            5. `power_usage` : puissance électrique consommée (en Watts)  

            L'objectif est de prédire la variable cible :

            - `occupancy` :  
              - `1` → logement occupé  
              - `0` → logement inoccupé  

            Le modèle utilisé est un **RandomForestClassifier** :
            - C'est un ensemble de nombreux arbres de décision
            - Il est robuste aux non-linéarités et aux interactions (heure + jour + énergie)
            - Il est bien adapté aux données tabulaires de type IoT.

            Dans un rapport, tu peux expliquer que :
            - Les données proviennent d'une **simulation IoT** de maison connectée
            - Le modèle apprend des **patterns temporels** (ex : soirée = plus de chances d'occupation)
            - La consommation électrique est un **indice fort** d'occupation.
            """
        )


if __name__ == "__main__":
    main()
