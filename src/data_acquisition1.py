"""
data_acquisition.py
--------------------
Step 2 of EcoRoute AI pipeline (Hyderabad version).

Since real fleet telematics data isn't publicly available for Hyderabad,
this script builds a dataset using a HYBRID approach:

    REAL data:
        - Road network (OpenStreetMap via osmnx)
        - Historical weather (Open-Meteo API, no key required)
        - Elevation per location (Open-Elevation API, no key required)

    SIMULATED data:
        - Trip demand: random origin-destination pairs routed over the
          REAL road network
        - Fuel consumption: physics-inspired model (base vehicle consumption
          rate adjusted by slope, weather severity, traffic congestion) with
          added random noise for realism
        - Ground-truth emissions: computed via the same IPCC Tier 1 formula
          used in the base paper -> E = fuel_litres * emission_factor

This hybrid approach (real infrastructure/environment + simulated trip
demand) mirrors the scenario-based simulation methodology validated in the
base IEEE paper (Somantri et al., 2025, IEEE Access) and is a standard,
defensible approach when proprietary fleet data is unavailable. Document
this clearly in your report's Dataset Description chapter.

Run:
    python src/data_acquisition.py

NOTE: This script makes real network calls to free public APIs. Start with
a SMALL value of N_TRIPS (e.g. 20) to test everything works, before scaling
up to 300-500 trips - the free elevation/weather APIs are rate-limited and
the full run can take 30-60+ minutes.
"""

import time
import random

import requests
import numpy as np
import pandas as pd
import networkx as nx
import osmnx as ox

PLACE_NAME = "Hyderabad, India"
N_TRIPS = 20          # <-- start small to test, then increase to 300-500
OUTPUT_PATH = "data/raw/synthetic_trips.csv"

# Average fuel consumption (km per litre) by vehicle type - rough real-world averages for India
VEHICLE_PROFILES = {
    "motorcycle": {"kmpl": 35, "fuel_type": "petrol", "share": 0.45},
    "car":        {"kmpl": 14, "fuel_type": "petrol", "share": 0.35},
    "van":        {"kmpl": 9,  "fuel_type": "diesel", "share": 0.15},
    "truck":      {"kmpl": 5,  "fuel_type": "diesel", "share": 0.05},
}

# IPCC default emission factors (kg CO2 per litre) - same values used in the base paper
EMISSION_FACTOR = {"petrol": 2.296, "diesel": 2.653}


def get_road_network(place=PLACE_NAME):
    print(f"Downloading road network for {place} ... (can take 1-3 minutes)")
    G = ox.graph_from_place(place, network_type="drive")
    print(f"Graph loaded: {len(G.nodes)} nodes, {len(G.edges)} edges")
    return G


def fetch_weather(lat, lon, date):
    """Fetch historical daily weather from Open-Meteo (no API key needed)."""
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={date}&end_date={date}"
        "&daily=temperature_2m_mean,precipitation_sum,windspeed_10m_max"
        "&timezone=Asia/Kolkata"
    )
    try:
        resp = requests.get(url, timeout=10)
        daily = resp.json().get("daily", {})
        return {
            "temp_c": daily.get("temperature_2m_mean", [None])[0],
            "precip_mm": daily.get("precipitation_sum", [None])[0],
            "wind_kmh": daily.get("windspeed_10m_max", [None])[0],
        }
    except Exception as e:
        print(f"  [warn] weather fetch failed for {date}: {e}")
        return {"temp_c": None, "precip_mm": None, "wind_kmh": None}


def fetch_elevation(lat, lon):
    """
    Fetch elevation (metres) from Open Topo Data API (SRTM 90m dataset).
    Switched from Open-Elevation because its public server currently has an
    expired SSL certificate (a known issue with that free service, not
    something fixable on our end).

    Open Topo Data free tier limits: ~1 request/second, 1000 requests/day
    per IP. The sleep() in generate_dataset() already paces requests below
    this limit for up to ~400 trips/day. If you scale beyond that and start
    seeing failures again, either reduce N_TRIPS or spread the run across
    two days - the script will keep working either way, just with
    slope_factor defaulting to 0 for any failed lookups.
    """
    url = f"https://api.opentopodata.org/v1/srtm90m?locations={lat},{lon}"
    try:
        resp = requests.get(url, timeout=10)
        return resp.json()["results"][0]["elevation"]
    except Exception as e:
        print(f"  [warn] elevation fetch failed: {e}")
        return None


def sample_random_trip(G):
    """Pick two random nodes and compute the shortest path route + distance (0.5km-30km)."""
    nodes = list(G.nodes)
    for _ in range(50):  # retry budget
        orig, dest = random.sample(nodes, 2)
        try:
            length_m = nx.shortest_path_length(G, orig, dest, weight="length")
            if 500 < length_m < 30000:
                return orig, dest, length_m
        except nx.NetworkXNoPath:
            continue
    raise RuntimeError("Could not sample a valid trip after 50 tries - graph may be disconnected.")


def simulate_fuel_and_emission(distance_km, vehicle, weather, congestion_index, slope_factor):
    profile = VEHICLE_PROFILES[vehicle]
    base_fuel = distance_km / profile["kmpl"]

    weather_factor = 1 + (0.02 if (weather["precip_mm"] or 0) > 5 else 0)
    congestion_factor = 1 + 0.25 * congestion_index
    slope_adj = 1 + 0.05 * slope_factor
    noise = np.random.normal(1.0, 0.05)  # +/- 5% random real-world variability

    fuel_litres = base_fuel * weather_factor * congestion_factor * slope_adj * noise
    emission_kg = fuel_litres * EMISSION_FACTOR[profile["fuel_type"]]
    return fuel_litres, emission_kg


def load_existing_trips(path=OUTPUT_PATH):
    """If a trips CSV already exists, load it so new trips can be appended
    instead of overwriting - lets you scale up gradually (e.g. 20 -> 300)
    without losing trips already generated."""
    try:
        existing = pd.read_csv(path)
        print(f"Found existing dataset with {len(existing)} trips - will append new ones.")
        return existing
    except FileNotFoundError:
        return pd.DataFrame()


def generate_dataset(G, n_trips=N_TRIPS, start_id=1):
    records = []
    vehicle_choices = list(VEHICLE_PROFILES.keys())
    vehicle_weights = [VEHICLE_PROFILES[v]["share"] for v in vehicle_choices]
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")

    for i in range(n_trips):
        trip_num = start_id + i
        orig, dest, length_m = sample_random_trip(G)
        distance_km = length_m / 1000

        orig_lat, orig_lon = G.nodes[orig]["y"], G.nodes[orig]["x"]
        dest_lat, dest_lon = G.nodes[dest]["y"], G.nodes[dest]["x"]

        trip_date = random.choice(dates).strftime("%Y-%m-%d")
        weather = fetch_weather(orig_lat, orig_lon, trip_date)

        elev_orig = fetch_elevation(orig_lat, orig_lon)
        elev_dest = fetch_elevation(dest_lat, dest_lon)
        if elev_orig is not None and elev_dest is not None and distance_km > 0:
            slope_factor = abs(elev_dest - elev_orig) / (distance_km * 1000)
        else:
            slope_factor = 0

        congestion_index = round(random.uniform(0.1, 0.9), 2)  # simulated 0-1 congestion
        vehicle = random.choices(vehicle_choices, weights=vehicle_weights)[0]

        fuel_litres, emission_kg = simulate_fuel_and_emission(
            distance_km, vehicle, weather, congestion_index, slope_factor
        )

        records.append({
            "trip_id": trip_num,
            "orig_node": orig, "dest_node": dest,
            "orig_lat": orig_lat, "orig_lon": orig_lon,
            "dest_lat": dest_lat, "dest_lon": dest_lon,
            "distance_km": round(distance_km, 3),
            "date": trip_date,
            "temp_c": weather["temp_c"],
            "precip_mm": weather["precip_mm"],
            "wind_kmh": weather["wind_kmh"],
            "elevation_orig_m": elev_orig,
            "elevation_dest_m": elev_dest,
            "slope_factor": round(slope_factor, 5),
            "congestion_index": congestion_index,
            "vehicle_type": vehicle,
            "fuel_litres": round(fuel_litres, 3),
            "emission_kg": round(emission_kg, 3),
        })

        print(f"  Trip {trip_num} done "
              f"({distance_km:.2f} km, {vehicle}, {emission_kg:.2f} kg CO2)  [{i + 1}/{n_trips} this run]")
        time.sleep(1.0)  # 2 elevation calls/trip - stay under Open Topo Data's 1 req/sec limit

    return pd.DataFrame(records)


def main():
    existing_df = load_existing_trips()
    already_have = len(existing_df)
    target_total = N_TRIPS

    if already_have >= target_total:
        print(f"Already have {already_have} trips, which meets or exceeds "
              f"N_TRIPS={target_total}. Nothing new to generate. "
              f"Increase N_TRIPS if you want more.")
        return

    new_needed = target_total - already_have
    next_id = (existing_df["trip_id"].max() + 1) if already_have > 0 else 1

    print(f"Generating {new_needed} new trip(s) to reach a total of {target_total}...")
    G = get_road_network()
    new_df = generate_dataset(G, n_trips=new_needed, start_id=next_id)

    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    combined_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(combined_df)} total trips to {OUTPUT_PATH} "
          f"({already_have} previous + {len(new_df)} new)")
    print(combined_df.tail())


if __name__ == "__main__":
    main()
