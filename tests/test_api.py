import os
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)
models_dir = os.environ.get("COFFIFY_MODELS", "models")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_coffee():
    if not os.path.exists(os.path.join(models_dir, "classifier.joblib")):
        return
    payload = {"hour": 9, "day_of_week": 1, "is_weekend": 0, "shift_period": "Morning", "cash_type": "card"}
    r = client.post("/predict/coffee", json=payload)
    assert r.status_code == 200
    assert isinstance(r.json()["predicted_coffee"], str)


def test_predict_revenue():
    if not os.path.exists(os.path.join(models_dir, "regressor.joblib")):
        return
    payload = {"transaction_count": 18, "card_ratio": 0.4, "day_of_week": 2, "is_rush_hour": 1}
    r = client.post("/predict/revenue", json=payload)
    assert r.status_code == 200
    assert r.json()["predicted_revenue"] >= 0


def test_predict_segment():
    if not os.path.exists(os.path.join(models_dir, "clusterer.joblib")):
        return
    payload = {"total_visits": 12, "avg_spend": 34.5, "preferred_hour": 9, "unique_drinks": 3}
    r = client.post("/predict/segment", json=payload)
    assert r.status_code == 200
    assert r.json()["cluster"] >= 0
