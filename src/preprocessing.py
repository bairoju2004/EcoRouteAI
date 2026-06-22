"""
Step 3: Preprocessing Pipeline for EcoRoute AI
-------------------------------------------------
Input : data/raw/synthetic_trips.csv
Output: data/processed/final_dataset.csv  + data/processed/data_dictionary.csv

What this does:
1. Loads the raw synthetic trip data
2. Cleans it (missing values, unrealistic rows)
3. Engineers features needed for Step 4 (ML model) and Step 6 (optimizer)
4. Confirms / keeps emission_kg as the ML target variable
5. Saves a clean processed CSV + a data dictionary (for your report)
"""

import pandas as pd
import numpy as np
import os

RAW_PATH = "data/raw/synthetic_trips.csv"
OUT_DIR = "data/processed"
OUT_PATH = os.path.join(OUT_DIR, "final_dataset.csv")
DICT_PATH = os.path.join(OUT_DIR, "data_dictionary.csv")


def load_data(path=RAW_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Run src/data_acquisition.py first (Step 2)."
        )
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} raw trips from {path}")
    return df


def clean_data(df):
    before = len(df)

    # Drop rows with missing critical values
    critical_cols = [
        "distance_km", "temp_c", "precip_mm", "wind_kmh",
        "elevation_orig_m", "elevation_dest_m", "slope_factor",
        "congestion_index", "vehicle_type", "fuel_litres", "emission_kg",
    ]
    df = df.dropna(subset=critical_cols)

    # Remove unrealistic trips: zero/negative distance, absurd outliers
    df = df[df["distance_km"] > 0.1]          # drop near-zero-distance trips
    df = df[df["distance_km"] < 100]          # drop absurdly long trips
    df = df[df["fuel_litres"] > 0]
    df = df[df["emission_kg"] > 0]

    # Congestion index should be within [0, 1]
    df = df[(df["congestion_index"] >= 0) & (df["congestion_index"] <= 1)]

    after = len(df)
    print(f"Cleaning: kept {after}/{before} rows ({before - after} dropped)")
    return df.reset_index(drop=True)


def engineer_features(df):
    df = df.copy()

    # --- Date-based features ---
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek          # 0=Mon ... 6=Sun
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    # Season bucket (useful for India: summer/monsoon/winter)
    def season_from_month(m):
        if m in [3, 4, 5]:
            return "summer"
        elif m in [6, 7, 8, 9]:
            return "monsoon"
        else:
            return "winter"
    df["season"] = df["month"].apply(season_from_month)

    # --- Weather severity score (0-1, higher = worse driving conditions) ---
    # Normalize each component, then combine.
    temp_dev = (df["temp_c"] - 25).abs() / 25          # deviation from a mild 25C
    precip_norm = (df["precip_mm"] / df["precip_mm"].max()) if df["precip_mm"].max() > 0 else 0
    wind_norm = (df["wind_kmh"] / df["wind_kmh"].max()) if df["wind_kmh"].max() > 0 else 0
    df["weather_severity"] = (
        0.3 * temp_dev.clip(0, 1) + 0.4 * precip_norm + 0.3 * wind_norm
    ).clip(0, 1)

    # --- Slope / elevation features ---
    df["elevation_change_m"] = df["elevation_dest_m"] - df["elevation_orig_m"]
    df["abs_slope_factor"] = df["slope_factor"].abs()

    # --- Vehicle load proxy (since no real load sensor data exists) ---
    # Simulate a load factor per vehicle type — documented assumption for report.
    vehicle_load_map = {
        "motorcycle": 0.3,
        "car": 0.5,
        "van": 0.7,
        "truck": 0.9,
    }
    df["vehicle_load_factor"] = df["vehicle_type"].map(vehicle_load_map).fillna(0.5)

    # --- Encode vehicle_type as one-hot (for ML model) ---
    df = pd.get_dummies(df, columns=["vehicle_type", "season"], prefix=["veh", "season"])

    # --- Derived efficiency metric (useful for EDA / report charts) ---
    df["emission_per_km"] = df["emission_kg"] / df["distance_km"]

    return df


def select_final_columns(df):
    """Keep a clean, ML-ready set of columns + identifiers."""
    id_cols = ["trip_id", "orig_node", "dest_node", "orig_lat", "orig_lon",
               "dest_lat", "dest_lon", "date"]

    feature_cols = [c for c in df.columns if c not in id_cols + [
        "fuel_litres", "emission_kg", "emission_per_km",
        "month", "day_of_week"  # raw versions kept only as engineered features below if needed
    ]]

    # Make sure target stays at the end, identifiers at the front
    final_cols = id_cols + [c for c in feature_cols if c not in id_cols] + ["fuel_litres", "emission_kg", "emission_per_km"]
    final_cols = [c for c in final_cols if c in df.columns]
    return df[final_cols]


def build_data_dictionary(df):
    descriptions = {
        "trip_id": "Unique identifier for the trip",
        "orig_node": "OSMnx graph node ID for origin",
        "dest_node": "OSMnx graph node ID for destination",
        "orig_lat": "Origin latitude",
        "orig_lon": "Origin longitude",
        "dest_lat": "Destination latitude",
        "dest_lon": "Destination longitude",
        "date": "Date of trip (used for season/weekday features)",
        "distance_km": "Route distance in kilometers",
        "temp_c": "Temperature in Celsius (Open-Meteo)",
        "precip_mm": "Precipitation in mm (Open-Meteo)",
        "wind_kmh": "Wind speed in km/h (Open-Meteo)",
        "elevation_orig_m": "Elevation at origin in meters (Open Topo Data)",
        "elevation_dest_m": "Elevation at destination in meters (Open Topo Data)",
        "slope_factor": "Signed slope factor between origin and destination",
        "abs_slope_factor": "Absolute value of slope_factor",
        "elevation_change_m": "Elevation difference (dest - orig) in meters",
        "congestion_index": "Simulated congestion index (0-1), based on time-of-day pattern",
        "weather_severity": "Composite weather severity score (0-1), combines temp deviation, precipitation, wind",
        "vehicle_load_factor": "Simulated vehicle load factor by vehicle type (documented assumption)",
        "is_weekend": "1 if trip date falls on Sat/Sun, else 0",
        "fuel_litres": "Simulated fuel consumption in litres",
        "emission_kg": "ML target variable — CO2 emissions in kg (IPCC formula based)",
        "emission_per_km": "Derived metric: emission_kg / distance_km (for EDA/report only, not a model feature)",
    }
    rows = []
    for col in df.columns:
        if col in descriptions:
            desc = descriptions[col]
        elif col.startswith("veh_"):
            desc = "One-hot encoded vehicle type column"
        elif col.startswith("season_"):
            desc = "One-hot encoded season column"
        else:
            desc = "Engineered feature"
        rows.append({"column": col, "description": desc})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    df = select_final_columns(df)

    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved processed dataset -> {OUT_PATH}  ({df.shape[0]} rows, {df.shape[1]} columns)")

    data_dict = build_data_dictionary(df)
    data_dict.to_csv(DICT_PATH, index=False)
    print(f"Saved data dictionary    -> {DICT_PATH}")

    print("\nFinal columns:")
    print(list(df.columns))

    print("\nPreview:")
    print(df.head(3).T)


if __name__ == "__main__":
    main()
