"""Calibrate the saved forest on validation data and evaluate on untouched test data."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.ml_services import conformal_quantile, file_digest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverage", type=float, default=0.9)
    args = parser.parse_args()
    data = ROOT / "data" / "processed"
    model_path = ROOT / "models" / "random_forest_model.pkl"
    artifact = joblib.load(model_path)
    model, columns = artifact["model"], artifact["feature_columns"]

    def predict_split(split):
        x = pd.read_csv(data / f"X_{split}.csv")
        y = pd.read_csv(data / f"y_{split}.csv").iloc[:, 0].to_numpy()
        if list(x.columns) != list(columns) or len(x) != len(y):
            raise ValueError(f"{split} features do not match the saved model")
        predictions = np.concatenate([model.predict(x.iloc[i:i + 256]) for i in range(0, len(x), 256)])
        return y, predictions

    y_val, p_val = predict_split("val")
    radius = conformal_quantile(y_val, p_val, args.coverage)
    y_test, p_test = predict_split("test")
    coverage = float(np.mean((y_test >= p_test * np.exp(-radius)) & (y_test <= p_test * np.exp(radius))))
    result = {"method": "split conformal absolute log residual", "coverage_target": args.coverage,
              "log_radius": radius, "test_coverage": coverage, "calibration_count": len(y_val),
              "test_count": len(y_test), "model_sha256": file_digest(model_path)}
    output = ROOT / "models" / "random_forest_calibration.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
