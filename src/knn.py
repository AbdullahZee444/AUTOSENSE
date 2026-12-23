
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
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

# Scale features
scaler = StandardScaler(with_mean=False)

print("\nScaling features...")

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create KNN model
knn = KNeighborsRegressor(
    n_neighbors=5,
    weights="distance",
    n_jobs=-1
)

# Train model
print("\nTraining KNN model...")

knn.fit(X_train_scaled, y_train)

print("Training completed!")

# Generate predictions
print("\nGenerating predictions...")

predictions = knn.predict(X_test_scaled)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)
mape = mean_absolute_percentage_error(y_test, predictions) * 100

# Display results
print("\n========== KNN RESULTS ==========")

print(f"MAE: Rs. {mae:,.2f}")
print(f"RMSE: Rs. {rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"MAPE: {mape:.2f}%")

# Save predictions
results = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": predictions,
    "Absolute Error": np.abs(y_test - predictions)
})

prediction_path = DATA_DIR / "knn_predictions.csv"
results.to_csv(prediction_path, index=False)

# Save evaluation report
evaluation = pd.DataFrame([{
    "Model": "KNN",
    "MAE": mae,
    "RMSE": rmse,
    "R2 Score": r2,
    "MAPE": mape
}])

evaluation_path = REPORT_DIR / "knn_evaluation.csv"
evaluation.to_csv(evaluation_path, index=False)

# Save model and scaler
model_path = MODEL_DIR / "knn_model.pkl"

joblib.dump({
    "model": knn,
    "scaler": scaler,
    "feature_columns": list(X_train.columns),
    "model_name": "KNN",
    "metrics": {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2 Score": float(r2),
        "MAPE": float(mape)
    }
}, model_path, compress=3)

print("\nKNN model completed successfully!")
