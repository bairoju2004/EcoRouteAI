"""
generate_driver_logs.py
------------------------
Generates a synthetic, labeled dataset of driver/dispatch text logs for
training/testing the NLP hazard-tagging module (Step 5).

Real driver feedback logs aren't publicly available, so this script creates
realistic synthetic text samples using template-based generation across 5
hazard categories: Pothole, Traffic, Weather, Blocked, None.

This is a standard, transparent approach for student projects when real
labeled text data is unavailable - document this clearly in your report's
Dataset Description chapter.

Run:
    python src/generate_driver_logs.py
"""

import random
import pandas as pd

OUTPUT_PATH = "data/raw/driver_logs.csv"
N_SAMPLES = 400

LOCATIONS = [
    "near Ameerpet metro", "on Tank Bund road", "near Gachibowli junction",
    "close to Hitech City flyover", "near Kukatpally bus stop", "on the way to Secunderabad",
    "near LB Nagar circle", "on ORR service road", "near Banjara Hills road no. 12",
    "close to Dilsukhnagar bridge", "near Mehdipatnam bus stand", "on Necklace Road",
]

TEMPLATES = {
    "Pothole": [
        "Big pothole {loc}, drive carefully.",
        "Road has deep potholes {loc}, slowed down delivery.",
        "Damaged road surface {loc}, multiple potholes spotted.",
    ],
    "Traffic": [
        "Heavy traffic jam {loc}, delayed by 20 minutes.",
        "Bumper to bumper traffic {loc} during peak hours.",
        "Congestion {loc}, signal not working properly.",
    ],
    "Weather": [
        "Heavy rain {loc}, road slippery and visibility low.",
        "Waterlogging {loc} after rain, had to take detour.",
        "Strong winds {loc}, difficult to ride two-wheeler.",
    ],
    "Blocked": [
        "Road completely blocked {loc} due to construction work.",
        "Lane closed {loc} for repair, had to reroute.",
        "Accident reported {loc}, road blocked for an hour.",
    ],
    "None": [
        "Smooth ride {loc}, no issues.",
        "Delivery completed without any problem {loc}.",
        "Normal traffic flow {loc}, reached on time.",
    ],
}


def generate_logs(n_samples=N_SAMPLES):
    records = []
    categories = list(TEMPLATES.keys())
    for i in range(n_samples):
        label = random.choice(categories)
        template = random.choice(TEMPLATES[label])
        loc = random.choice(LOCATIONS)
        text = template.format(loc=loc)
        records.append({"log_id": i + 1, "text": text, "label": label})
    return pd.DataFrame(records)


def main():
    df = generate_logs()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} synthetic driver log samples to {OUTPUT_PATH}")
    print(df["label"].value_counts())
    print(df.head())


if __name__ == "__main__":
    main()
