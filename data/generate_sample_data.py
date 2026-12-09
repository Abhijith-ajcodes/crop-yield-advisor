"""Generate the SYNTHETIC sample dataset (data/crop_yield.csv). No real farm data is used.
Run:  python data/generate_sample_data.py
Includes deliberate edge cases: two districts with ONE farm each, and farms with missing rainfall.
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
DISTRICTS = ["Thanjavur", "Tiruvarur", "Nagapattinam", "Madurai",
             "Coimbatore", "Salem", "Erode", "Cuddalore"]
CROPS = {
    "Paddy":     dict(base=22,  seasons=["Kharif", "Rabi"], fert=(60, 120)),
    "Wheat":     dict(base=12,  seasons=["Rabi"],           fert=(50, 110)),
    "Sugarcane": dict(base=350, seasons=["Kharif"],         fert=(110, 230)),
    "Maize":     dict(base=20,  seasons=["Kharif", "Rabi"], fert=(60, 130)),
}
RAIN = {"Kharif": (450, 900), "Rabi": (180, 450)}


def make_row(district, crop, season, force_low=False):
    c = CROPS[crop]
    rain = rng.uniform(*RAIN[season])
    fert = rng.uniform(*c["fert"])
    rain_mid, fert_mid = np.mean(RAIN[season]), np.mean(c["fert"])
    y = c["base"] * (rain / rain_mid) ** 0.25 * (1 + 0.15 * (fert - fert_mid) / fert_mid)
    y *= rng.normal(1, 0.06)
    low = force_low or rng.random() < 0.14
    if low:
        y *= rng.uniform(0.55, 0.75)
    return dict(district=district, crop=crop, season=season,
                rainfall_mm=round(rain), fertilizer_kg=round(fert),
                yield_qtl=round(y, 1)), low


rows, low_idx = [], []
for _ in range(128):
    crop = rng.choice(list(CROPS), p=[0.4, 0.2, 0.2, 0.2])
    season = rng.choice(CROPS[crop]["seasons"])
    row, low = make_row(rng.choice(DISTRICTS), crop, season)
    rows.append(row)
    if low:
        low_idx.append(len(rows) - 1)

# Edge case 1: districts with exactly one farm
rows.append(make_row("Nilgiris", "Wheat", "Rabi")[0])
rows.append(make_row("Perambalur", "Maize", "Kharif")[0])

df = pd.DataFrame(rows)
# Edge case 2: farms with missing rainfall (one of them is a low-yield farm)
missing = [low_idx[0], low_idx[1], 5]
df["rainfall_mm"] = df["rainfall_mm"].astype("Int64")
df.loc[missing, "rainfall_mm"] = pd.NA

df.insert(0, "farm_id", [f"F{i:03d}" for i in range(1, len(df) + 1)])
out = Path(__file__).parent / "crop_yield.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} rows to {out}; missing rainfall on {df.loc[missing,'farm_id'].tolist()}")
