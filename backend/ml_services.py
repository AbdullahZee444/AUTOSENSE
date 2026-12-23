"""Shared valuation helpers. Contributions describe the model, not causal effects."""

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

FEATURES = ("city", "assembly", "body", "make", "model", "year", "engine",
            "transmission", "fuel", "color", "registered", "mileage")
_explain_lock = Lock()


def encode_vehicle(car, columns):
    """Match the dummy encoding and column order used by prepare_data.py."""
    return pd.get_dummies(pd.DataFrame([car], columns=FEATURES), dtype=int).reindex(
        columns=columns, fill_value=0
    )


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def conformal_quantile(actual, predicted, coverage=0.9):
    """Finite-sample split-conformal quantile of absolute log residuals."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if len(actual) == 0 or actual.shape != predicted.shape or not 0 < coverage < 1:
        raise ValueError("Invalid calibration data or coverage")
    valid = np.isfinite(actual) & np.isfinite(predicted) & (actual > 0) & (predicted > 0)
    scores = np.sort(np.abs(np.log(actual[valid]) - np.log(predicted[valid])))
    rank = math.ceil((len(scores) + 1) * coverage)
    if rank > len(scores):
        raise ValueError("Too few positive calibration observations")
    return float(scores[rank - 1])


def price_interval(price, log_radius):
    if price <= 0:
        raise ValueError("Price must be positive")
    return {"lower": max(0, math.floor(price * math.exp(-log_radius))),
            "upper": math.ceil(price * math.exp(log_radius))}


def evaluate_asking_price(asking, prediction, interval):
    if asking <= 0 or prediction <= 0:
        raise ValueError("Prices must be positive")
    difference = asking - prediction
    if interval is None:
        verdict = "Interval unavailable"
        explanation = "Calibrate the model before classifying an asking price."
    elif asking > interval["upper"]:
        verdict = "Potentially overpriced"
        explanation = "The asking price is above the estimated range."
    elif asking < interval["lower"]:
        verdict = "Potentially underpriced"
        explanation = "The asking price is below the estimated range."
    else:
        verdict = "Within estimated range"
        explanation = "The asking price falls inside the estimated range."
    return {"asking_price": asking, "predicted_price": prediction, "interval": interval,
            "difference": difference, "difference_percent": round(difference / prediction * 100, 2),
            "verdict": verdict, "explanation": explanation}


def group_contributions(columns, values):
    groups = dict.fromkeys(FEATURES, 0.0)
    for column, value in zip(columns, values):
        name = next((field for field in FEATURES if column == field or column.startswith(field + "_")), None)
        if name is None:
            raise ValueError(f"Unrecognized model feature {column}")
        groups[name] += float(value)
    return [{"feature": name, "contribution": value}
            for name, value in sorted(groups.items(), key=lambda item: abs(item[1]), reverse=True)]


class TreeExplanation:
    def __init__(self, model, columns):
        self.model, self.columns, self.explainer = model, columns, None

    def explain(self, encoded):
        # TreeExplainer is loaded only when an explanation is requested.
        with _explain_lock:
            if self.explainer is None:
                import shap
                self.explainer = shap.TreeExplainer(self.model, feature_perturbation="tree_path_dependent")
            values = np.asarray(self.explainer.shap_values(encoded)).reshape(-1)
            baseline = float(np.asarray(self.explainer.expected_value).reshape(-1)[0])
        return {"baseline": baseline, "contributions": group_contributions(self.columns, values),
                "method": "TreeSHAP", "note": "Contributions explain model output relative to its baseline and do not establish causation."}


@lru_cache(maxsize=1)
def read_calibration(path, model_path):
    import json
    file = Path(path)
    if not file.exists():
        return None
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("model_sha256") != file_digest(model_path):
        return None
    return data


@lru_cache(maxsize=1)
def read_segment_report(path, model_path):
    import json
    file = Path(path)
    if not file.exists():
        return None
    report = json.loads(file.read_text(encoding="utf-8"))
    return report if report.get("model_sha256") == file_digest(model_path) else None
