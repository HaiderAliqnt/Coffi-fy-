# Coffify : Smart Micro-Retail Demand, Revenue & Customer Segmentation Engine

**Course:** CS351 Artificial Intelligence — Semester Project

**Institution:** Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI), Topi

**Domain:** Economics & Finance (Micro-Retail Revenue Analytics & Consumer Behavior)

## Overview

**BrewCast** turns raw vending machine transaction logs (`index_1.csv`) into an automated, deployed intelligence system that estimates shift revenue, predicts customer beverage preferences, and segments buyer profiles instead of relying on static sales reports or manual restocking guesses. Combining linear and tree-based regression, multi-class classification, and K-Means clustering inside a **FastAPI**, **Prefect**, **DeepChecks**, **Docker**, and **GitHub Actions** pipeline, it keeps retail insights accurate through automated validation, retraining, and deployment.

## Machine Learning Architecture

BrewCast solves three distinct micro-retail problems from the Coffee Sales dataset within a unified workflow:

1. **Multi-Class Classification (Beverage Demand & Stockout Prevention)**

   * **Objective:** Predict which specific beverage (`coffee_name`) a customer is most likely to purchase given the hour of the day, day of the week, weekend indicator, and payment type (`cash_type`).

   * **Models Evaluated:** Logistic Regression (Baseline) vs. Random Forest & XGBoost Classifier.

   * **Metrics:** Accuracy, Precision, Recall, and Weighted F1-Score.

2. **Tabular Regression (Shift & Daily Revenue Estimation)**

   * **Objective:** Estimate expected revenue (`money` in UAH) for a given operating shift or day based on transaction volume, rush-hour indicators, calendar features, and card-to-cash transaction ratios.

   * **Models Evaluated:** Linear Regression (Baseline) vs. Ridge Regression & Gradient Boosting Regressor.

   * **Metrics:** Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and $R^2$ Score.

3. **Unsupervised Clustering (Customer Behavioral Segmentation)**

   * **Objective:** Group anonymized repeat cardholders (`card`) into actionable buyer personas using aggregated behavioral features (`total_visits`, `avg_spend`, `preferred_hour`, and `unique_drinks`).

   * **Models Evaluated:** K-Means Clustering ($k \in \{3, 4, 5\}$) with StandardScaler normalization.

   * **Metrics:** Silhouette Score and Cluster Centroid Interpretability (e.g., *High-Frequency Morning Commuters* vs. *Occasional Afternoon Buyers*).

## System Architecture & Tech Stack

* **Model Serving:** FastAPI + Uvicorn (REST API supporting JSON payloads, numeric feature inputs, and batch CSV file uploads)

* **Workflow Orchestration:** Prefect (automated data ingestion, feature engineering, multi-model training, evaluation, versioning, retries, and webhook notifications)

* **Automated ML Testing:** DeepChecks & Pytest (data integrity checks, feature drift detection, model performance gates, and API endpoint unit tests)

* **Containerization:** Docker & Docker Compose

* **CI/CD Automation:** GitHub Actions (automated linting, test execution, DeepChecks validation, and Docker image builds)

## Repository Structure

```
brewcast-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI/CD pipeline
├── api/
│   ├── __init__.py
│   ├── main.py                    # FastAPI application and endpoints
│   └── schemas.py                 # Pydantic request/response models
├── data/
│   └── raw/
│       └── index_1.csv            # Coffee sales transaction dataset
├── models/                        # Serialized model & scaler artifacts (.joblib)
├── pipelines/
│   └── training_flow.py           # Prefect orchestration flow & tasks
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Feature engineering & task-specific dataset builders
│   ├── train.py                   # Multi-task model training & metric logging
│   └── evaluate.py                # Model comparison & artifact versioning
├── tests/
│   ├── test_api.py                # FastAPI endpoint unit tests (Pytest)
│   └── test_ml_validation.py      # DeepChecks data & model validation suite
├── Dockerfile                     # Production container definition for FastAPI
├── docker-compose.yml             # Multi-container setup (FastAPI + Prefect)
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation

```

## API Endpoints

Once the FastAPI server is running, interactive Swagger documentation is available at `http://localhost:8000/docs`.

| Method | Endpoint | Input Type | Description | 
| ----- | ----- | ----- | ----- | 
| `GET` | `/health` | None | Health check verifying API status and loaded model versions. | 
| `POST` | `/predict/drink` | JSON Payload | Predicts the most likely `coffee_name` and class probabilities given `hour`, `day_of_week`, and `cash_type`. | 
| `POST` | `/predict/revenue` | Numeric Features | Estimates expected shift/daily revenue (`money`) from volume, rush-hour flag, and payment mix. | 
| `POST` | `/segment/batch` | CSV File Upload | Accepts a batch CSV of vending transactions, aggregates cardholder metrics, and assigns K-Means buyer clusters. | 

### Example Request (`POST /predict/drink`)

```
curl -X POST "http://localhost:8000/predict/drink" \
     -H "Content-Type: application/json" \
     -d '{
           "hour": 9,
           "day_of_week": 1,
           "is_weekend": 0,
           "cash_type": "card"
         }'

```

## Getting Started

### 1. Local Setup

```
# Clone the repository
git clone https://github.com/your-username/brewcast-mlops.git
cd brewcast-mlops

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

```

### 2. Run the Prefect Training Pipeline

Execute the orchestrated ML pipeline to preprocess `index_1.csv`, train all models, run evaluations, and save versioned artifacts to `models/`:

```
python pipelines/training_flow.py

```

### 3. Run Automated Tests & DeepChecks Validation

```
# Run API unit tests
pytest tests/test_api.py

# Run DeepChecks data integrity, drift, and model performance validation
python tests/test_ml_validation.py

```

### 4. Start the FastAPI Service

```
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

```

## Docker Deployment

Build and run the containerized FastAPI application:

```
# Build the Docker image
docker build -t brewcast-api:latest .

# Run the container
docker run -d -p 8000:8000 --name brewcast-service brewcast-api:latest

```

Alternatively, launch both the FastAPI inference service and Prefect server using Docker Compose:

```
docker-compose up --build -d

```

## CI/CD Workflow (GitHub Actions)

Every push or pull request to `main` automatically triggers `.github/workflows/ci.yml`, which executes:

1. **Code Quality Checks:** Linting and formatting verification via `ruff` / `flake8`.

2. **Data & ML Validation:** Runs DeepChecks suites to verify schema integrity, check for data drift, and enforce minimum F1-score / maximum RMSE thresholds.

3. **Unit Testing:** Executes `pytest` against all FastAPI endpoints.

4. **Container Build:** Builds and verifies the Docker image to ensure deployment readiness.
