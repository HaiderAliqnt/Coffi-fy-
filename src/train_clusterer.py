import os
import json
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

processed_dir = os.environ.get("COFFIFY_PROCESSED", "data/processed")
models_dir = os.environ.get("COFFIFY_MODELS", "models")
os.makedirs(models_dir, exist_ok=True)

data = pd.read_csv(os.path.join(processed_dir, "clusters_input.csv"))

feature_cols = ["total_visits", "avg_spend", "preferred_hour", "unique_drinks"]
X = data[feature_cols]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

scores = {}
candidates = {}
for k in [3, 4, 5]:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    scores[k] = round(float(silhouette_score(X_scaled, labels)), 4)
    candidates[k] = km

best_k = max(scores, key=scores.get)
best_model = candidates[best_k]

data["cluster"] = best_model.predict(X_scaled)
centroids_scaled = best_model.cluster_centers_
centroids_real = scaler.inverse_transform(centroids_scaled)

centroid_table = {}
for i, row in enumerate(centroids_real):
    members = int((data["cluster"] == i).sum())
    centroid_table[str(i)] = {
        "members": members,
        "total_visits": round(float(row[0]), 2),
        "avg_spend": round(float(row[1]), 2),
        "preferred_hour": round(float(row[2]), 2),
        "unique_drinks": round(float(row[3]), 2),
    }

metrics = {
    "task": "clustering",
    "algorithm": "kmeans",
    "features": feature_cols,
    "silhouette_by_k": scores,
    "best_k": int(best_k),
    "best_silhouette": scores[best_k],
    "centroids": centroid_table,
}

bundle = {"scaler": scaler, "kmeans": best_model, "features": feature_cols, "best_k": int(best_k)}
joblib.dump(bundle, os.path.join(models_dir, "clusterer.joblib"))
with open(os.path.join(models_dir, "clusterer_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

data.to_csv(os.path.join(processed_dir, "clusters_labeled.csv"), index=False)

print(json.dumps(metrics, indent=2))
print("clusterer saved, best_k =", best_k)
