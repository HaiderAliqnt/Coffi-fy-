import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

processed_dir = os.environ.get("COFFIFY_PROCESSED", "data/processed")
models_dir = os.environ.get("COFFIFY_MODELS", "models")
os.makedirs(models_dir, exist_ok=True)

data = pd.read_csv(os.path.join(processed_dir, "classification.csv"))

numeric_cols = ["hour", "day_of_week", "is_weekend"]
categorical_cols = ["shift_period", "cash_type"]
feature_cols = numeric_cols + categorical_cols

X = data[feature_cols]
y = data["coffee_name"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

encoder = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)],
    remainder="passthrough",
)

baseline = Pipeline([
    ("encode", encoder),
    ("model", LogisticRegression(max_iter=1000)),
])

improved = Pipeline([
    ("encode", encoder),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
])

baseline.fit(X_train, y_train)
improved.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)
improved_pred = improved.predict(X_test)

metrics = {
    "task": "multiclass_classification",
    "target": "coffee_name",
    "features": feature_cols,
    "n_classes": int(y.nunique()),
    "baseline_logistic_regression": {
        "accuracy": round(float(accuracy_score(y_test, baseline_pred)), 4),
        "precision_weighted": round(float(precision_score(y_test, baseline_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, baseline_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, baseline_pred, average="weighted", zero_division=0)), 4),
    },
    "improved_random_forest": {
        "accuracy": round(float(accuracy_score(y_test, improved_pred)), 4),
        "precision_weighted": round(float(precision_score(y_test, improved_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, improved_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, improved_pred, average="weighted", zero_division=0)), 4),
    },
}

joblib.dump(improved, os.path.join(models_dir, "classifier.joblib"))
with open(os.path.join(models_dir, "classifier_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
print("classifier saved")
