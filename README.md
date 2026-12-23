# AUTOSENSE — Valuation module

Member 1's branch contains Random Forest and KNN training scripts, Random Forest price prediction, TreeSHAP explanations, calibrated price intervals, historical data support, seller evaluation and the valuation interface.

## Run the valuation interface

Use PowerShell from this repository root. Install Python 3.14 or another version supported by the pinned packages, and Node.js supported by Vite.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The trained model and processed data are generated artifacts. Supply a project folder containing `models/random_forest_model.pkl` and `data/processed/pakwheels_training.csv`. For the optional price range, also supply `models/random_forest_calibration.json`.

```powershell
$env:AUTOSENSE_ASSETS = "C:\Users\Abdullah\Desktop\AUTOSENSE\AUTOSENSE"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

In a second terminal, from this repository's `frontend` folder, run

```powershell
npm.cmd ci
npm.cmd run dev
```

Open the URL shown by Vite. The development server forwards `/api` requests to the local API on port 8000.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The API unit tests use a small in-memory model and do not require the training artifacts.

## Training and calibration

The training scripts expect the prepared `X_train.csv`, `X_val.csv`, `X_test.csv` and corresponding `y_*.csv` files under `data/processed/`. Run the scripts from the repository root after the shared data preparation stage. `src/Rendom_Forest.py` and `src/knn.py` write generated models and reports. `python -m src.calibrate` uses the saved forest and validation data to calibrate a range and reports held-out coverage.

The data support label counts comparable historical records. It does not estimate the probability that a prediction is correct. SHAP describes the model's contributions relative to its baseline. Condition and current market demand can affect real prices and are absent from the model inputs.

`python -m src.tune_forest` compares three settings using validation MAE. Add `--save-candidate` to save the best candidate separately. Tuning can take substantial time and memory. It leaves the deployed model unchanged.

## Integration

The valuation API exposes `/api/options`, `/api/predict`, `/api/explain` and `/api/evaluate`. Member 2's data preparation, CatBoost, market analytics, search and recommendation modules can be integrated separately. Generated datasets, models and the local virtual environment are excluded from this branch.
