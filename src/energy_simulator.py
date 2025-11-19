import os
import random
from datetime import datetime, timedelta

import pandas as pd


# === Paths ===
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # remontée depuis /src
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(DATA_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "energy_dataset.csv")


def simulate_smart_home_data(
    start_datetime: datetime,
    periods: int = 7 * 24 * 6,
    freq_minutes: int = 10,
):
    """
    Simule des données IoT pour une maison intelligente.

    - start_datetime : date/heure de début de la simulation
    - periods        : nombre de pas de temps
    - freq_minutes   : intervalle entre deux mesures (minutes)

    Retourne un DataFrame pandas avec :
      timestamp, day_of_week, hour, outside_temp, inside_temp, power_usage, occupancy
    """

    timestamps = []
    day_of_week_list = []
    hour_list = []
    outside_temp_list = []
    inside_temp_list = []
    power_usage_list = []
    occupancy_list = []

    current_dt = start_datetime

    # Hypothèse : climat type tempéré (on pourrait l'adapter)
    for _ in range(periods):
        # Infos temporelles
        timestamps.append(current_dt)
        day_of_week = current_dt.weekday()  # 0 = lundi, 6 = dimanche
        hour = current_dt.hour
        day_of_week_list.append(day_of_week)
        hour_list.append(hour)

        # === Simuler la température extérieure ===
        # On suppose :
        # - plus froid la nuit
        # - plus chaud l'après-midi
        base_outside = 10  # base
        daily_amplitude = 10
        # on utilise une sorte de "sinus" approximatif avec l'heure
        temp_outside = base_outside + daily_amplitude * _hour_temp_factor(hour)
        temp_outside += random.uniform(-1, 1)  # bruit
        outside_temp_list.append(round(temp_outside, 2))

        # === Simuler la température intérieure ===
        # plus stable, proche de 22°C mais influencée par l'extérieur
        temp_inside = 22 + 0.1 * (temp_outside - 22) + random.uniform(-0.5, 0.5)
        inside_temp_list.append(round(temp_inside, 2))

        # === Simuler l'occupation (0/1) ===
        occupancy = _simulate_occupancy(day_of_week, hour)
        occupancy_list.append(occupancy)

        # === Simuler la consommation électrique (en Watts) ===
        # plus élevée quand il y a occupation (lumières, appareils, etc.)
        base_power = 200  # standby (frigo, routeur, etc.)
        if occupancy == 1:
            # Plus de consommation le soir
            if 18 <= hour <= 23:
                power = random.uniform(800, 2000)
            else:
                power = random.uniform(400, 1000)
        else:
            # Très faible, juste les appareils en veille
            power = random.uniform(150, 300)

        # influence du chauffage/clim si très froid/chaud dehors
        if temp_outside < 5:
            power += random.uniform(200, 600)  # chauffage
        elif temp_outside > 28:
            power += random.uniform(200, 600)  # clim

        power_usage_list.append(round(power, 2))

        # Incrément du temps
        current_dt += timedelta(minutes=freq_minutes)

    # Construire le DataFrame
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "day_of_week": day_of_week_list,
            "hour": hour_list,
            "outside_temp": outside_temp_list,
            "inside_temp": inside_temp_list,
            "power_usage": power_usage_list,
            "occupancy": occupancy_list,
        }
    )

    return df


def _hour_temp_factor(hour: int) -> float:
    """
    Renvoie un facteur approximatif pour la température extérieure en fonction de l'heure.
    - plus froid entre 0h et 6h
    - plus chaud vers 15h
    """
    if 0 <= hour < 6:
        return 0.2  # froid
    elif 6 <= hour < 12:
        return 0.5  # matin
    elif 12 <= hour < 18:
        return 1.0  # après-midi, le plus chaud
    else:
        return 0.6  # soirée


def _simulate_occupancy(day_of_week: int, hour: int) -> int:
    """
    Simule l'occupation du logement (0/1) en fonction du jour de la semaine et de l'heure.
    Règles simples mais réalistes :
    - Semaine (0-4 = lundi-vendredi) : moins de monde en journée
    - Week-end (5-6) : plus de présence toute la journée
    On ajoute un peu de hasard.
    """
    # Semaine
    if day_of_week < 5:
        if 0 <= hour < 6:
            base_prob = 0.9   # nuit, probablement à la maison
        elif 6 <= hour < 9:
            base_prob = 0.6   # matin, départ au travail
        elif 9 <= hour < 17:
            base_prob = 0.2   # journée de travail
        elif 17 <= hour < 23:
            base_prob = 0.8   # soirée, de retour
        else:
            base_prob = 0.9   # nuit
    else:
        # Week-end
        if 0 <= hour < 8:
            base_prob = 0.9
        elif 8 <= hour < 23:
            base_prob = 0.7
        else:
            base_prob = 0.9

    # Un peu de bruit aléatoire
    base_prob += random.uniform(-0.1, 0.1)
    base_prob = max(0.0, min(1.0, base_prob))

    return 1 if random.random() < base_prob else 0


def main():
    # Par défaut : simuler 7 jours de données à partir d'une date fixe
    start_dt = datetime(2025, 1, 1, 0, 0, 0)
    df = simulate_smart_home_data(start_dt)

    # Sauvegarde dans un CSV
    df.to_csv(CSV_PATH, index=False)
    print(f"Dataset simulé sauvegardé dans : {CSV_PATH}")
    print(df.head())
    print(f"Nombre de lignes : {len(df)}")


if __name__ == "__main__":
    main()
