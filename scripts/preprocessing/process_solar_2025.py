from pathlib import Path
import os
import pandas as pd
import numpy as np

folder = Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])) / "04_NSRDB_Solar"
source = folder / "88722_38.58_-121.45_2025.csv"
output = folder / "Sacramento_PV_Generation_2025.csv"

# Initial research assumptions
PV_CAPACITY_KW = 1000.0
INVERTER_EFF = 0.96
TEMP_COEFF = -0.004
NOCT_C = 45.0
REFERENCE_TEMP_C = 25.0
INTERVAL_HOURS = 0.25

if not source.exists():
    raise FileNotFoundError(
        f"CSV not found: {source}\n"
        "Copy your downloaded NSRDB CSV into this folder."
    )

print("Reading NSRDB solar dataset...")
df = pd.read_csv(source, skiprows=2)

required = [
    "Year", "Month", "Day", "Hour", "Minute",
    "GHI", "DNI", "DHI", "Temperature", "Wind Speed"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[required].isna().any().any():
    raise ValueError("Missing or invalid numeric data found.")

df["Timestamp"] = pd.to_datetime(
    df[["Year", "Month", "Day", "Hour", "Minute"]]
)

df = df.sort_values("Timestamp").reset_index(drop=True)

if df["Timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps found.")

if not df["Timestamp"].diff().dropna().eq(
    pd.Timedelta(minutes=15)
).all():
    raise ValueError("Irregular 15-minute intervals detected.")

# Simplified PV cell temperature estimate
ghi = df["GHI"].clip(lower=0)
ambient = df["Temperature"]

df["PV_Cell_Temperature_C"] = (
    ambient + (NOCT_C - 20.0) * ghi / 800.0
)

# Temperature-adjusted PV generation
temperature_factor = (
    1.0 + TEMP_COEFF *
    (df["PV_Cell_Temperature_C"] - REFERENCE_TEMP_C)
)

temperature_factor = temperature_factor.clip(lower=0)

df["PV_Power_kW"] = (
    PV_CAPACITY_KW *
    (ghi / 1000.0) *
    temperature_factor *
    INVERTER_EFF
).clip(lower=0, upper=PV_CAPACITY_KW)

df["PV_Energy_kWh"] = (
    df["PV_Power_kW"] * INTERVAL_HOURS
)

df["Date"] = df["Timestamp"].dt.date

df.to_csv(output, index=False)

print("\n========== PV DATASET SUMMARY ==========")
print("Total records:", len(df))
print("Start:", df["Timestamp"].min())
print("End:", df["Timestamp"].max())
print("Missing values:", df.isna().sum().sum())
print("Maximum PV power (kW):",
      round(df["PV_Power_kW"].max(), 2))
print("Annual PV energy (MWh):",
      round(df["PV_Energy_kWh"].sum() / 1000, 2))
print("Capacity factor (%):",
      round(df["PV_Energy_kWh"].sum() /
            (PV_CAPACITY_KW * 8760) * 100, 2))
print("\nSaved to:", output)
print("\nFirst five rows:")
print(df[[
    "Timestamp", "GHI", "Temperature",
    "PV_Power_kW", "PV_Energy_kWh"
]].head().to_string(index=False))
