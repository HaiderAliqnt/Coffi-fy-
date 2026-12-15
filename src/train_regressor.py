import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

processed_dir = os.environ.get("COFFIFY_PROCESSED", "data/processed")
models_dir = os.environ.get("COFFIFY_MODELS", "models")
os.makedirs(models_dir, exist_ok=True)

data = pd.read_csv(os.path.join(processed_dir, "regression.csv"))

feature_cols = ["transaction_count", "card_ratio", "day_of_week", "is_rush_hour"]
X = data[feature_cols]
y = data["total_revenue"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

baseline = LinearRegression()
improved = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42)

baseline.fit(X_train, y_train)
improved.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)
improved_pred = improved.predict(X_test)

metrics = {
    "task": "tabular_regression",
    "target": "total_revenue",
    "features": feature_cols,
    "baseline_linear_regression": {
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, baseline_pred))), 4),
        "mae": round(float(mean_absolute_error(y_test, baseline_pred)), 4),
        "r2": round(float(r2_score(y_test, baseline_pred)), 4),
    },
    "improved_gradient_boosting": {
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, improved_pred))), 4),
        "mae": round(float(mean_absolute_error(y_test, improved_pred)), 4),
        "r2": round(float(r2_score(y_test, improved_pred)), 4),
    },
}

joblib.dump(improved, os.path.join(models_dir, "regressor.joblib"))
with open(os.path.join(models_dir, "regressor_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
print("regressor saved")
