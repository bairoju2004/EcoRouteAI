"""
preprocessing.py
----------------
Step 3 of EcoRoute AI pipeline.

Purpose:
    - Load raw datasets (trips, weather, elevation, traffic, text logs) from data/raw/
    - Merge them by location + timestamp
    - Clean missing values / outliers
    - Compute ground-truth emissions using the IPCC Tier 1 formula:
          E = sum(Activity_i * Emission_Factor_i)
      Reference emission factors (same as base IEEE paper):
          Petrol/Gasoline: 2.296 kg CO2/litre
          Diesel:          2.653 kg CO2/litre
    - Engineer features: distance, slope, weather severity, congestion index, time-of-day
    - Save final feature matrix to data/processed/final_dataset.csv

Run:
    python src/preprocessing.py
"""

import pandas as pd
import numpy as np

# Emission factors (kg CO2 per litre of fuel) - IPCC default values
EMISSION_FACTOR_PETROL = 2.296
EMISSION_FACTOR_DIESEL = 2.653


def load_raw_data(raw_dir="data/raw"):
    """Load all raw CSVs from data/raw/. Fill in once datasets are downloaded."""
    # TODO: replace with actual filenames once you've downloaded datasets
    # trips = pd.read_csv(f"{raw_dir}/trips.csv")
    # weather = pd.read_csv(f"{raw_dir}/weather.csv")
    # elevation = pd.read_csv(f"{raw_dir}/elevation.csv")
    # text_logs = pd.read_csv(f"{raw_dir}/driver_logs.csv")
    raise NotImplementedError("Add your raw dataset loading logic here.")


def compute_emissions(fuel_litres, fuel_type="petrol"):
    """Compute CO2 emissions (kg) given fuel consumed and fuel type."""
    factor = EMISSION_FACTOR_PETROL if fuel_type == "petrol" else EMISSION_FACTOR_DIESEL
    return fuel_litres * factor


def engineer_features(df):
    """Add derived features: slope, weather severity score, congestion index, time-of-day."""
    # TODO: implement once merged dataset is available
    raise NotImplementedError


def main():
    # df = load_raw_data()
    # df = engineer_features(df)
    # df.to_csv("data/processed/final_dataset.csv", index=False)
    print("preprocessing.py stub - implement load_raw_data() and engineer_features() first.")


if __name__ == "__main__":
    main()
