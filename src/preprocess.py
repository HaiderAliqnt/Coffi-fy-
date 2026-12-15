import os
import numpy as np
import pandas as pd

raw_path = os.environ.get("COFFIFY_RAW", "data/raw/index_1.csv")
processed_dir = os.environ.get("COFFIFY_PROCESSED", "data/processed")
os.makedirs(processed_dir, exist_ok=True)

coffee_prices = {
    "Latte": 37.0,
    "Americano with Milk": 32.0,
    "Hot Chocolate": 38.0,
    "Cappuccino": 37.0,
    "Espresso": 25.0,
    "Cortado": 28.0,
    "Americano": 27.0,
    "Cocoa": 38.0,
}
coffee_weights = [0.20, 0.17, 0.10, 0.17, 0.08, 0.08, 0.12, 0.08]



df = pd.read_csv(raw_path)
print("loaded dataset:", raw_path, df.shape)


#  feature engineering

df["datetime"] = pd.to_datetime(df["datetime"])
df["date"] = pd.to_datetime(df["date"]).dt.date
df["hour"] = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

shift = pd.Series("Night", index=df.index)
shift[df["hour"].between(6, 11)] = "Morning"
shift[df["hour"].between(12, 16)] = "Afternoon"
shift[df["hour"].between(17, 21)] = "Evening"
df["shift_period"] = shift

df["is_rush_hour"] = df["hour"].isin([8, 9, 10, 17, 18]).astype(int)
df["money"] = pd.to_numeric(df["money"], errors="coerce")
df = df.dropna(subset=["money", "coffee_name"]).reset_index(drop=True)

transactions_path = os.path.join(processed_dir, "transactions.csv")
df.to_csv(transactions_path, index=False)
print("saved transactions:", df.shape)

#  dataset for classification
classification = df[["hour", "day_of_week", "is_weekend", "shift_period", "cash_type", "coffee_name"]].copy()
classification.to_csv(os.path.join(processed_dir, "classification.csv"), index=False)
print("saved classification:", classification.shape)

# dataset for regression (aggregate by date + shift)
grouped = df.groupby(["date", "shift_period"])
regression = grouped.agg(
    transaction_count=("money", "size"),
    total_revenue=("money", "sum"),
    card_ratio=("cash_type", lambda x: (x == "card").mean()),
    day_of_week=("day_of_week", "first"),
    is_rush_hour=("is_rush_hour", "max"),
).reset_index()
regression.to_csv(os.path.join(processed_dir, "regression.csv"), index=False)
print("saved regression:", regression.shape)

#  dataset for clustering (repeat cardholders only)
cardholders = df[df["card"].notna()].copy()
by_card = cardholders.groupby("card")
clusters = by_card.agg(
    total_visits=("money", "size"),
    avg_spend=("money", "mean"),
    preferred_hour=("hour", lambda x: int(x.mode().iloc[0])),
    unique_drinks=("coffee_name", "nunique"),
).reset_index()
clusters = clusters[clusters["total_visits"] >= 2].reset_index(drop=True)
clusters.to_csv(os.path.join(processed_dir, "clusters_input.csv"), index=False)
print("saved clusters_input:", clusters.shape)

print("preprocess complete")
