import os
from pathlib import Path
from io import BytesIO
import zipfile
import pandas as pd
import numpy as np

ROOT = Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
FOLDER = ROOT / "04_NSRDB_Solar"
OUTPUT_DIR = ROOT / "05_Wind_Generation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CAPACITY_KW = 1000.0
HUB_HEIGHT_M = 80.0
REFERENCE_HEIGHT_M = 2.0
SHEAR_EXPONENT = 0.14
CUT_IN = 3.0
RATED = 12.0
CUT_OUT = 25.0

# Find the downloaded NSRDB ZIP
search_dirs = [
    FOLDER,
    Path.home() / "Downloads"
]

candidates = []
for directory in search_dirs:
    if directory.exists():
        candidates.extend(directory.glob("*.zip"))

df = None
selected = None

for path in sorted(
    candidates,
    key=lambda p: p.stat().st_mtime,
    reverse=True
):
    try:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.lower().endswith(".csv"):
                    continue

                data = pd.read_csv(
                    BytesIO(archive.read(name)),
                    skiprows=2
                )

                required = [
                    "Year", "Month", "Day",
                    "Hour", "Minute",
                    "Wind Speed", "Wind Direction"
                ]

                if all(c in data.columns for c in required):
                    df = data
                    selected = path
                    break
    except (zipfile.BadZipFile, OSError):
        continue

    if df is not None:
        break

if df is None:
    raise FileNotFoundError(
        "Wind ZIP not found. Copy your NSRDB "
        "wind ZIP into 04_NSRDB_Solar."
    )

print("Reading:", selected)

required = [
    "Year", "Month", "Day",
    "Hour", "Minute",
    "Wind Speed", "Wind Direction"
]

for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[required].isna().any().any():
    raise ValueError("Missing or invalid values detected.")

df["Timestamp"] = pd.to_datetime(
    df[["Year", "Month", "Day", "Hour", "Minute"]]
)

df = df.sort_values("Timestamp").reset_index(drop=True)

if len(df) != 35040:
    raise ValueError(
        f"Expected 35040 records, found {len(df)}"
    )

if df["Timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

if not df["Timestamp"].diff().dropna().eq(
    pd.Timedelta(minutes=15)
).all():
    raise ValueError("Irregular time intervals detected.")

if not df["Year"].eq(2025).all():
    raise ValueError("Dataset contains other years.")

# Wind speed extrapolation to turbine hub height
df["Hub_Wind_Speed_mps"] = (
    df["Wind Speed"] *
    (HUB_HEIGHT_M / REFERENCE_HEIGHT_M)
    ** SHEAR_EXPONENT
)

v = df["Hub_Wind_Speed_mps"].to_numpy()

# Simplified cubic turbine power curve
power = np.zeros(len(df))

active = (v >= CUT_IN) & (v < RATED)
power[active] = CAPACITY_KW * (
    (v[active]**3 - CUT_IN**3) /
    (RATED**3 - CUT_IN**3)
)

rated_mask = (v >= RATED) & (v < CUT_OUT)
power[rated_mask] = CAPACITY_KW

df["Wind_Power_kW"] = power
df["Wind_Energy_kWh"] = power * 0.25

output = (
    OUTPUT_DIR / "Sacramento_Wind_Generation_2025.csv"
)

df.to_csv(output, index=False)

annual_mwh = df["Wind_Energy_kWh"].sum() / 1000
capacity_factor = annual_mwh / 8760 * 100

print("\n========== WIND DATASET SUMMARY ==========")
print("Total records:", len(df))
print("Start:", df["Timestamp"].min())
print("End:", df["Timestamp"].max())
print("Missing values:", df.isna().sum().sum())

print("Average reference wind speed (m/s):",
      round(df["Wind Speed"].mean(), 2))

print("Average hub wind speed (m/s):",
      round(df["Hub_Wind_Speed_mps"].mean(), 2))

print("Maximum wind power (kW):",
      round(df["Wind_Power_kW"].max(), 2))

print("Annual wind energy (MWh):",
      round(annual_mwh, 2))

print("Capacity factor (%):",
      round(capacity_factor, 2))

print("\nSaved to:", output)

print("\nFirst five rows:")
print(df[[
    "Timestamp",
    "Wind Speed",
    "Hub_Wind_Speed_mps",
    "Wind_Power_kW",
    "Wind_Energy_kWh"
]].head().to_string(index=False))
