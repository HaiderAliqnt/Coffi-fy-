import os
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from api.schemas import (
    CoffeeRequest, CoffeeResponse,
    RevenueRequest, RevenueResponse,
    SegmentRequest, SegmentResponse,
)

models_dir = os.environ.get("COFFIFY_MODELS", "models")
static_dir = os.path.join(os.path.dirname(__file__), "static")

app = FastAPI(
    title="Coffify API",
    description="Smart Micro-Retail Demand, Pricing & Customer Retention Engine",
    version="1.0.0",
)

models = {}

for key, fname in [
    ("classifier", "classifier.joblib"),
    ("regressor", "regressor.joblib"),
    ("clusterer", "clusterer.joblib"),
]:
    model_path = os.path.join(models_dir, fname)
    if os.path.exists(model_path):
        models[key] = joblib.load(model_path)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    index_path = os.path.join(static_dir, "index.html")
    with open(index_path, encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": {k: (k in models) for k in ["classifier", "regressor", "clusterer"]},
    }


@app.get("/metrics")
def metrics():
    out = {}
    for key, fname in [
        ("classification", "classifier_metrics.json"),
        ("regression", "regressor_metrics.json"),
        ("clustering", "clusterer_metrics.json"),
    ]:
        path = os.path.join(models_dir, fname)
        if os.path.exists(path):
            with open(path) as f:
                out[key] = json.load(f)
    return out


@app.post("/predict/coffee", response_model=CoffeeResponse)
def predict_coffee(req: CoffeeRequest):
    if "classifier" not in models:
        raise HTTPException(status_code=503, detail="classifier not trained")
    row = pd.DataFrame([{
        "hour": req.hour,
        "day_of_week": req.day_of_week,
        "is_weekend": req.is_weekend,
        "shift_period": req.shift_period,
        "cash_type": req.cash_type,
    }])
    pred = models["classifier"].predict(row)[0]
    return CoffeeResponse(predicted_coffee=str(pred))


@app.post("/predict/revenue", response_model=RevenueResponse)
def predict_revenue(req: RevenueRequest):
    if "regressor" not in models:
        raise HTTPException(status_code=503, detail="regressor not trained")
    row = pd.DataFrame([{
        "transaction_count": req.transaction_count,
        "card_ratio": req.card_ratio,
        "day_of_week": req.day_of_week,
        "is_rush_hour": req.is_rush_hour,
    }])
    pred = float(models["regressor"].predict(row)[0])
    return RevenueResponse(predicted_revenue=round(pred, 2))


@app.post("/predict/segment", response_model=SegmentResponse)
def predict_segment(req: SegmentRequest):
    if "clusterer" not in models:
        raise HTTPException(status_code=503, detail="clusterer not trained")
    bundle = models["clusterer"]
    row = pd.DataFrame([{
        "total_visits": req.total_visits,
        "avg_spend": req.avg_spend,
        "preferred_hour": req.preferred_hour,
        "unique_drinks": req.unique_drinks,
    }])[bundle["features"]]
    scaled = bundle["scaler"].transform(row)
    cluster = int(bundle["kmeans"].predict(scaled)[0])
    return SegmentResponse(cluster=cluster)
