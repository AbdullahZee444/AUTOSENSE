"""Compare Random Forest settings on validation data without changing the deployed model."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--save-candidate", action="store_true")
    args = parser.parse_args()
    if args.trees < 1:
        parser.error("--trees must be positive")
    data = ROOT / "data" / "processed"
    x_train = pd.read_csv(data / "X_train.csv")
    x_val = pd.read_csv(data / "X_val.csv")
    y_train = pd.read_csv(data / "y_train.csv").iloc[:, 0]
    y_val = pd.read_csv(data / "y_val.csv").iloc[:, 0]
    if list(x_train.columns) != list(x_val.columns) or len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("Prepared feature and target splits do not match")
    results, best_model, best_mae = [], None, float("inf")
    for max_features, min_leaf in ((1.0, 1), (0.7, 2), (0.7, 5)):
        params = {"n_estimators": args.trees, "max_features": max_features, "min_samples_leaf": min_leaf}
        candidate = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        candidate.fit(x_train, y_train)
        mae = float(mean_absolute_error(y_val, candidate.predict(x_val)))
        results.append({"parameters": params, "validation_mae": mae})
        if mae < best_mae:
            best_model, best_mae = candidate, mae
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "random_forest_tuning.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.save_candidate:
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump({"model": best_model, "feature_columns": list(x_train.columns), "model_name": "Random Forest"},
                    ROOT / "models" / "random_forest_candidate.pkl", compress=3)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
