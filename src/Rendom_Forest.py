
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load prepared data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Validate data
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match.")

for X, y, name in [
    (X_train, y_train, "Training"),
    (X_test, y_test, "Testing")
]:
    if len(X) != len(y):
        raise ValueError(f"{name} feature and target sizes do not match.")

    if X.isna().any().any():
        raise ValueError(f"Missing values found in {name} data.")

    if not np.isfinite(y).all():
        raise ValueError(f"Invalid target values found in {name} data.")

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_features=1.0,
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Training completed!")

# Generate predictions
print("\nGenerating predictions...")

predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)
mape = mean_absolute_percentage_error(y_test, predictions) * 100

# Display results
print("\n========== RANDOM FOREST RESULTS ==========")

print(f"MAE:  Rs. {mae:,.2f}")
print(f"RMSE: Rs. {rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"MAPE: {mape:.2f}%")

# Save predictions
results = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": predictions,
    "Absolute Error": np.abs(y_test - predictions)
})

results.to_csv(
    DATA_DIR / "random_forest_predictions.csv",
    index=False
)

# Save feature importance
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.head(20).to_csv(
    REPORT_DIR / "random_forest_feature_importance.csv",
    index=False
)

# Save trained model
model_file = MODEL_DIR / "random_forest_model.pkl"

joblib.dump(
    {
        "model": model,
        "feature_columns": list(X_train.columns),
        "model_name": "Random Forest",
        "metrics": {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "MAPE": float(mape)
        }
    },
    model_file,
    compress=3
)

# Save evaluation report
evaluation = pd.DataFrame([{
    "Model": "Random Forest",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "MAPE": mape
}])

evaluation.to_csv(
    REPORT_DIR / "random_forest_evaluation.csv",
    index=False
)

print("\nRandom Forest training completed successfully!")
