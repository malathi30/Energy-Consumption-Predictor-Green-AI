
# Energy Consumption Predictor
# Dataset: AEP_hourly.csv

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

PROJECT_CONFIG = {
    "author": "Malathi M",
    "random_state": 42
}

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

log("Starting Energy Consumption Predictor")

# ===============================
# PHASE 1
# ===============================
df = pd.read_csv("AEP_hourly.csv")
df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values("Datetime")
df = df.set_index("Datetime")

print("\nDate Range:", df.index.min(), "to", df.index.max())
print("Hours:", len(df))
print("Mean MW:", round(df["AEP_MW"].mean(),2))
print("Max MW:", round(df["AEP_MW"].max(),2))
print("Min MW:", round(df["AEP_MW"].min(),2))

# ===============================
# PHASE 2
# ===============================
df["hour"] = df.index.hour
df["day_of_week"] = df.index.dayofweek
df["month"] = df.index.month
df["quarter"] = df.index.quarter
df["year"] = df.index.year
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

df["month_sin"] = np.sin(2*np.pi*df["month"]/12)
df["month_cos"] = np.cos(2*np.pi*df["month"]/12)

df["dow_sin"] = np.sin(2*np.pi*df["day_of_week"]/7)
df["dow_cos"] = np.cos(2*np.pi*df["day_of_week"]/7)

# ===============================
# PHASE 3
# ===============================
n = len(df)

seasonal = 10*np.sin(2*np.pi*df.index.dayofyear/365)

df["temperature"] = (
    25 +
    10*np.sin(2*np.pi*df["hour"]/24) +
    seasonal
)

df["humidity"] = 60 + 20*np.random.normal(0,1,n)

df["temperature"] = df["temperature"].clip(-10,45)
df["humidity"] = df["humidity"].clip(0,100)

# lag features
df["lag_1"] = df["AEP_MW"].shift(1)
df["lag_24"] = df["AEP_MW"].shift(24)
df["lag_168"] = df["AEP_MW"].shift(168)

df = df.dropna()

# ===============================
# PHASE 4
# ===============================
features = [
    "hour","day_of_week","month","quarter","year",
    "is_weekend","hour_sin","hour_cos",
    "month_sin","month_cos","dow_sin","dow_cos",
    "temperature","humidity",
    "lag_1","lag_24","lag_168"
]

X = df[features]
y = df["AEP_MW"]

tscv = TimeSeriesSplit(n_splits=5)

models = {
    "Ridge": Ridge(),
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
    "ExtraTrees": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)
}

results = []

for name, model in models.items():
    mape_scores = -cross_val_score(
        model,
        X,
        y,
        cv=tscv,
        scoring="neg_mean_absolute_percentage_error"
    )

    rmse_scores = np.sqrt(
        -cross_val_score(
            model,
            X,
            y,
            cv=tscv,
            scoring="neg_mean_squared_error"
        )
    )

    results.append([
        name,
        round(rmse_scores.mean(),2),
        round(mape_scores.mean()*100,2)
    ])

results_df = pd.DataFrame(
    results,
    columns=["Model","RMSE","MAPE (%)"]
)

print("\nMODEL COMPARISON")
print(results_df.sort_values("MAPE (%)"))

best_model_name = results_df.sort_values("MAPE (%)").iloc[0]["Model"]
best_model = models[best_model_name]

best_model.fit(X,y)

# ===============================
# PHASE 5
# ===============================
last_row = df.iloc[-1:].copy()

forecasts = []

current = last_row.copy()

for h in range(1,25):

    pred = best_model.predict(current[features])[0]
    forecasts.append(pred)

    current["lag_168"] = current["lag_24"]
    current["lag_24"] = current["lag_1"]
    current["lag_1"] = pred

print("\n24 HOUR FORECAST")
for i,v in enumerate(forecasts[:24],1):
    print(f"Hour {i:02d}: {v:.2f} MW")

# ===============================
# PHASE 6
# ===============================
current_demand = df["AEP_MW"].iloc[-1]
forecast_demand = forecasts[0]

error_pct = abs(current_demand-forecast_demand)/current_demand*100

peak_hour = np.argmax(forecasts)+1
peak_demand = max(forecasts)

print("\nGRID DASHBOARD")
print("="*50)
print(f"Current Demand : {current_demand:.2f} MW")
print(f"Forecast Demand: {forecast_demand:.2f} MW")
print(f"Error %        : {error_pct:.2f}")
print(f"Peak Demand    : Hour {peak_hour} -> {peak_demand:.2f} MW")

# ===============================
# PHASE 7
# ===============================
generation = np.array(forecasts)*1.02
actual = np.array(forecasts)

over_gen = np.maximum(0,generation-actual)

co2_saved_kg = over_gen.sum()*0.82

annual_savings = co2_saved_kg*365
trees = annual_savings/21

print("\nENVIRONMENTAL IMPACT")
print(f"Annual CO2 Savings: {annual_savings/1000:.2f} tonnes")
print(f"Equivalent Trees : {trees:.0f}")

# ===============================
# PHASE 8
# ===============================
print("\nPRODUCTION DEPLOYMENT PLAN")
print("="*50)
print("Best Model:", best_model_name)
print("Architecture: Smart Meter -> Feature Pipeline -> Model -> Dashboard")
print("Retraining Schedule: Weekly")
print("Monitoring: Daily MAPE Tracking")
print("Business Goal: Reduce over-generation and blackout risk")

print("\nPipeline Complete")
