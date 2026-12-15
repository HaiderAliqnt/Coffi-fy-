import os
import json

models_dir = os.environ.get("COFFIFY_MODELS", "models")

report_files = {
    "classification": "classifier_metrics.json",
    "regression": "regressor_metrics.json",
    "clustering": "clusterer_metrics.json",
}

summary = {}
for task, fname in report_files.items():
    path = os.path.join(models_dir, fname)
    if os.path.exists(path):
        with open(path) as f:
            summary[task] = json.load(f)
    else:
        summary[task] = {"status": "missing - run training first"}

print("=" * 60)
print("COFFIFY MODEL EVALUATION REPORT")
print("=" * 60)

if "baseline_logistic_regression" in summary.get("classification", {}):
    c = summary["classification"]
    print("\n[1] Classification (predict coffee_name)")
    print("  baseline  LR  acc:", c["baseline_logistic_regression"]["accuracy"],
          "f1:", c["baseline_logistic_regression"]["f1_weighted"])
    print("  improved  RF  acc:", c["improved_random_forest"]["accuracy"],
          "f1:", c["improved_random_forest"]["f1_weighted"])

if "baseline_linear_regression" in summary.get("regression", {}):
    r = summary["regression"]
    print("\n[2] Regression (predict shift revenue)")
    print("  baseline  LinReg  rmse:", r["baseline_linear_regression"]["rmse"],
          "r2:", r["baseline_linear_regression"]["r2"])
    print("  improved  GBR     rmse:", r["improved_gradient_boosting"]["rmse"],
          "r2:", r["improved_gradient_boosting"]["r2"])

if "best_k" in summary.get("clustering", {}):
    cl = summary["clustering"]
    print("\n[3] Clustering (customer segments)")
    print("  silhouette by k:", cl["silhouette_by_k"])
    print("  best k:", cl["best_k"], "silhouette:", cl["best_silhouette"])

print("\n" + "=" * 60)

with open(os.path.join(models_dir, "evaluation_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("evaluation_summary.json written")
