"""
Step 4: ML Emission/Fuel Prediction Model for EcoRoute AI
-----------------------------------------------------------
Input : data/processed/final_dataset.csv
Output: models/emission_model.pkl  (best model)
        outputs/model_metrics.csv
        outputs/feature_importance.png
        outputs/actual_vs_predicted.png

Trains XGBoost and GradientBoosting (GBM) regressors to predict emission_kg
from trip features, evaluates both, and saves the better-performing one.
"""

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

DATA_PATH = "data/processed/final_dataset.csv"
MODEL_DIR = "models"
OUT_DIR = "outputs"
MODEL_PATH = os.path.join(MODEL_DIR, "emission_model.pkl")
METRICS_PATH = os.path.join(OUT_DIR, "model_metrics.csv")
FEAT_IMPORTANCE_PLOT = os.path.join(OUT_DIR, "feature_importance.png")
PRED_PLOT = os.path.join(OUT_DIR, "actual_vs_predicted.png")

# Columns that must NOT be fed to the model (identifiers, leakage, or raw target-adjacent)
DROP_COLS = [
    "trip_id", "orig_node", "dest_node", "orig_lat", "orig_lon",
    "dest_lat", "dest_lon", "date",
    "fuel_litres",        # would leak the target (emission = fuel * factor)
    "emission_per_km",    # derived directly from target
    "emission_kg",        # target itself
]

TARGET_COL = "emission_kg"


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Run src/preprocessing.py first (Step 3)."
        )
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    return df


def split_features_target(df):
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    X = df[feature_cols]
    y = df[TARGET_COL]
    print(f"Using {len(feature_cols)} features: {feature_cols}")
    return X, y, feature_cols


def evaluate(model, X_test, y_test, name):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"\n{name} performance:")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R^2  : {r2:.4f}")
    return {"model": name, "RMSE": rmse, "MAE": mae, "R2": r2}, preds


def train_xgboost(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
    }
    base_model = xgb.XGBRegressor(random_state=42, objective="reg:squarederror")
    search = GridSearchCV(base_model, param_grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"Best XGBoost params: {search.best_params_}")
    return search.best_estimator_


def train_gbm(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
    }
    base_model = GradientBoostingRegressor(random_state=42)
    search = GridSearchCV(base_model, param_grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"Best GBM params: {search.best_params_}")
    return search.best_estimator_


def plot_feature_importance(model, feature_cols, model_name):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    sorted_feats = [feature_cols[i] for i in order]
    sorted_vals = importances[order]

    plt.figure(figsize=(9, 6))
    plt.barh(sorted_feats[::-1], sorted_vals[::-1], color="seagreen")
    plt.xlabel("Importance")
    plt.title(f"Feature Importance - {model_name}")
    plt.tight_layout()
    plt.savefig(FEAT_IMPORTANCE_PLOT, dpi=150)
    plt.close()
    print(f"Saved feature importance plot -> {FEAT_IMPORTANCE_PLOT}")


def plot_actual_vs_predicted(y_test, preds, model_name):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.6, color="steelblue")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    plt.plot(lims, lims, "r--", label="Ideal (y=x)")
    plt.xlabel("Actual emission_kg")
    plt.ylabel("Predicted emission_kg")
    plt.title(f"Actual vs Predicted - {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PRED_PLOT, dpi=150)
    plt.close()
    print(f"Saved actual-vs-predicted plot -> {PRED_PLOT}")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_data()
    X, y, feature_cols = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain size: {len(X_train)}  |  Test size: {len(X_test)}")

    print("\nTraining XGBoost (grid search)...")
    xgb_model = train_xgboost(X_train, y_train)
    xgb_metrics, xgb_preds = evaluate(xgb_model, X_test, y_test, "XGBoost")

    print("\nTraining GBM (grid search)...")
    gbm_model = train_gbm(X_train, y_train)
    gbm_metrics, gbm_preds = evaluate(gbm_model, X_test, y_test, "GBM")

    metrics_df = pd.DataFrame([xgb_metrics, gbm_metrics])
    metrics_df.to_csv(METRICS_PATH, index=False)
    print(f"\nSaved metrics comparison -> {METRICS_PATH}")
    print(metrics_df)

    # Pick the better model by lowest RMSE
    if xgb_metrics["RMSE"] <= gbm_metrics["RMSE"]:
        best_model, best_name, best_preds = xgb_model, "XGBoost", xgb_preds
    else:
        best_model, best_name, best_preds = gbm_model, "GBM", gbm_preds

    print(f"\nBest model: {best_name} (lower RMSE) -> saving as {MODEL_PATH}")
    joblib.dump({"model": best_model, "feature_cols": feature_cols, "model_name": best_name}, MODEL_PATH)

    plot_feature_importance(best_model, feature_cols, best_name)
    plot_actual_vs_predicted(y_test, best_preds, best_name)

    print("\nStep 4 complete. Use these RMSE/MAE/R2 numbers directly in your report's Results chapter.")


if __name__ == "__main__":
    main()
