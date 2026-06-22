"""
train_model.py
---------------
Step 4 of EcoRoute AI pipeline.

Purpose:
    - Load data/processed/final_dataset.csv
    - Split into train/test (80/20)
    - Train XGBoost and GBM regressors to predict emission/fuel consumption
    - Evaluate using RMSE, MAE, R2
    - Save best model to models/emission_model.pkl
    - Plot and save feature importance chart to outputs/

Run:
    python src/train_model.py
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor


def load_dataset(path="data/processed/final_dataset.csv"):
    return pd.read_csv(path)


def train_and_evaluate(X_train, X_test, y_train, y_test):
    results = {}

    xgb_model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)
    results["xgboost"] = {
        "model": xgb_model,
        "rmse": mean_squared_error(y_test, xgb_preds, squared=False),
        "mae": mean_absolute_error(y_test, xgb_preds),
        "r2": r2_score(y_test, xgb_preds),
    }

    gbm_model = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
    gbm_model.fit(X_train, y_train)
    gbm_preds = gbm_model.predict(X_test)
    results["gbm"] = {
        "model": gbm_model,
        "rmse": mean_squared_error(y_test, gbm_preds, squared=False),
        "mae": mean_absolute_error(y_test, gbm_preds),
        "r2": r2_score(y_test, gbm_preds),
    }

    return results


def main():
    # df = load_dataset()
    # target_col = "emission_kg"  # update to your actual target column name
    # feature_cols = [c for c in df.columns if c != target_col]
    # X_train, X_test, y_train, y_test = train_test_split(
    #     df[feature_cols], df[target_col], test_size=0.2, random_state=42
    # )
    # results = train_and_evaluate(X_train, X_test, y_train, y_test)
    # for name, r in results.items():
    #     print(f"{name}: RMSE={r['rmse']:.3f}, MAE={r['mae']:.3f}, R2={r['r2']:.3f}")
    # best_name = min(results, key=lambda k: results[k]["rmse"])
    # joblib.dump(results[best_name]["model"], "models/emission_model.pkl")
    # print(f"Saved best model: {best_name}")
    print("train_model.py stub - run preprocessing.py first to generate final_dataset.csv")


if __name__ == "__main__":
    main()
