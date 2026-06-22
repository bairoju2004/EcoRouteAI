"""
test_setup.py
--------------
Run this after installing requirements to confirm everything works.

Run:
    python test_setup.py
"""

def check_imports():
    checks = {
        "pandas": "import pandas",
        "numpy": "import numpy",
        "scikit-learn": "import sklearn",
        "xgboost": "import xgboost",
        "osmnx": "import osmnx",
        "geopandas": "import geopandas",
        "networkx": "import networkx",
        "streamlit": "import streamlit",
        "folium": "import folium",
        "transformers": "import transformers",
        "torch": "import torch",
        "requests": "import requests",
        "joblib": "import joblib",
    }

    passed, failed = [], []
    for name, statement in checks.items():
        try:
            exec(statement)
            passed.append(name)
        except ImportError as e:
            failed.append((name, str(e)))

    print(f"\n{'='*50}")
    print(f"PASSED ({len(passed)}/{len(checks)}):")
    for p in passed:
        print(f"  [OK] {p}")

    if failed:
        print(f"\nFAILED ({len(failed)}/{len(checks)}):")
        for name, err in failed:
            print(f"  [FAIL] {name}: {err}")
        print(f"\nFix the failed installs before proceeding to Step 2.")
    else:
        print(f"\nAll libraries installed correctly. Ready for Step 2 (Data Acquisition).")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    check_imports()
