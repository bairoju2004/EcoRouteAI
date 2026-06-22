# EcoRoute AI

**An Intelligent Data-Driven Framework for Carbon-Aware Logistics and Dynamic Route Optimization**

Extension of: A. Somantri, Y. Bandung, and K. Surendro, "Carbon Footprint Management
Architecture in Urban Mobility Systems," *IEEE Access*, vol. 13, pp. 164107-164129, 2025.

## Team
- 23RH1A6714 - A. Sumana
- 23RH1A6724 - B. Rajasri
- 23RH1A6730 - B. Pujasri

Guide: Mr. Shravanchandra G.

## Project Structure

```
EcoRouteAI/
├── data/
│   ├── raw/            # Original downloaded datasets (trips, weather, elevation, traffic, text logs)
│   └── processed/       # Cleaned, merged, feature-engineered dataset
├── notebooks/            # Jupyter notebooks for exploration/experiments
├── src/
│   ├── preprocessing.py  # Step 3: data cleaning, merging, feature engineering
│   ├── train_model.py    # Step 4: XGBoost/GBM emission prediction model
│   ├── nlp_module.py     # Step 5: hazard tagging from driver/dispatch text
│   ├── optimizer.py      # Step 6: multi-objective route scoring & selection
│   └── dashboard.py      # Step 7: Streamlit + Folium dashboard
├── models/                # Saved trained model files (.pkl)
├── outputs/                # Charts, result tables, exported screenshots
├── requirements.txt
└── README.md
```

## Setup (Windows + Anaconda)

```bash
conda create -n ecoroute python=3.10 -y
conda activate ecoroute
conda install -c conda-forge osmnx geopandas networkx -y
pip install -r requirements.txt
```

## Verify installation

```bash
python test_setup.py
```

## Pipeline (run in order)

1. Place raw datasets in `data/raw/`
2. `python src/preprocessing.py` → produces `data/processed/final_dataset.csv`
3. `python src/train_model.py` → trains and saves model to `models/`
4. `python src/nlp_module.py` → tests hazard tagging on sample text
5. `python src/optimizer.py` → tests route scoring logic
6. `streamlit run src/dashboard.py` → launches the interactive dashboard

## Status Log

Use this section to track progress for report-writing (update as you complete each step):

- [ ] Step 1: Environment setup
- [ ] Step 2: Data acquisition
- [ ] Step 3: Preprocessing pipeline
- [ ] Step 4: ML emission model trained
- [ ] Step 5: NLP hazard tagger built
- [ ] Step 6: Optimizer implemented
- [ ] Step 7: Dashboard built
- [ ] Step 8: Validation experiment run
