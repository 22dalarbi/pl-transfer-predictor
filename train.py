import os
import unicodedata
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


def normalize_name(name):
  """Lowercases names and strips accents so players match across CSVs."""
  if pd.isna(name):
    return ""
  name = (
      unicodedata.normalize("NFKD", str(name))
      .encode("ascii", "ignore")
      .decode("utf-8")
  )
  return name.lower().strip()


# 1. Load both datasets
stats = pd.read_csv(
    "data/premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv",
    encoding="latin1",
)
vals = pd.read_csv("data/valuations.csv")

# 2. Clean & prepare valuations (calculate age as of May 2026 season end)
vals = vals.dropna(
    subset=["name", "date_of_birth", "market_value_in_eur"]
).copy()
vals = vals[vals["market_value_in_eur"] > 0]
vals["dob"] = pd.to_datetime(vals["date_of_birth"], errors="coerce")
vals["age"] = ((pd.Timestamp("2026-05-25") - vals["dob"]).dt.days / 365.25).round(
    1
)
vals = vals.dropna(subset=["age"])

vals["join_key"] = vals["name"].apply(normalize_name)
# Keep highest valuation entry if duplicate names exist
vals = vals.sort_values("market_value_in_eur", ascending=False).drop_duplicates(
    "join_key"
)

# 3. Clean stats & merge on normalized player name
stats = stats[stats["minutesPlayed"] >= 270].copy()
stats["join_key"] = stats["player_name"].apply(normalize_name)

df = pd.merge(
    stats,
    vals[["join_key", "age", "market_value_in_eur", "current_club_name"]],
    on="join_key",
    how="inner",
)
print(f"Matched {len(df)} Premier League players with 270+ minutes.")

# 4. Feature engineering
df["goals_per_90"] = (df["goals"] / df["minutesPlayed"]) * 90
df["assists_per_90"] = (df["assists"] / df["minutesPlayed"]) * 90
df["goal_contributions_per_90"] = df["goals_per_90"] + df["assists_per_90"]
df["age_squared"] = df["age"] ** 2

# Map single-letter positions to full names for cleaner charts
pos_map = {
    "F": "Attack",
    "M": "Midfield",
    "D": "Defender",
    "G": "Goalkeeper",
}
df["position_full"] = df["position"].map(pos_map).fillna("Midfield")

df["pos_Attack"] = (df["position_full"] == "Attack").astype(int)
df["pos_Midfield"] = (df["position_full"] == "Midfield").astype(int)
df["pos_Defender"] = (df["position_full"] == "Defender").astype(int)

features = [
    "age",
    "age_squared",
    "minutesPlayed",
    "goals_per_90",
    "assists_per_90",
    "goal_contributions_per_90",
    "pos_Attack",
    "pos_Midfield",
    "pos_Defender",
]

X = df[features]
y_log = np.log1p(df["market_value_in_eur"])

# 5. Train & benchmark models
X_train, X_test, y_train, y_test = train_test_split(
    X, y_log, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost": XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
    ),
}

best_model = None
best_name = ""
best_mae = float("inf")

print("\n--- Model Benchmark (Test Set) ---")
for name, model in models.items():
  model.fit(X_train, y_train)
  preds_eur = np.expm1(model.predict(X_test))
  actual_eur = np.expm1(y_test)

  mae = mean_absolute_error(actual_eur, preds_eur)
  r2 = r2_score(actual_eur, preds_eur)
  print(f"{name:18s} -> MAE: €{mae/1e6:.2f}M | R²: {r2:.3f}")

  if mae < best_mae:
    best_mae = mae
    best_name = name
    best_model = model

print(f"\nWinner: {best_name} (MAE: €{best_mae/1e6:.2f}M)")

# 6. Export predictions and winning model for app.py
os.makedirs("models", exist_ok=True)
df["predicted_value_eur"] = np.expm1(best_model.predict(X))
df["value_diff_eur"] = df["predicted_value_eur"] - df["market_value_in_eur"]

df.to_csv("data/predictions.csv", index=False)
joblib.dump(best_model, "models/transfer_model.pkl")
print("Saved data/predictions.csv and models/transfer_model.pkl!")