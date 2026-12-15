FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the dataset and train all three models at image build time so the
# container ships ready to serve. Uses the synthetic fallback if no raw CSV.
RUN python src/preprocess.py && \
    python src/train_classifier.py && \
    python src/train_regressor.py && \
    python src/train_clusterer.py && \
    python src/evaluate.py

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
