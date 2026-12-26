# ---------------------------------------------------------------
# compare_training_datasets.py
# Compares two versions of training_dataset.csv, row by row, aligned
# on the business key (week x offer x sales point), to find which
# columns really differ and by how much.
# Usage: python model_analysis/compare_training_datasets.py OLD.csv NEW.csv
# ---------------------------------------------------------------
import sys

import pandas as pd

old = pd.read_csv(sys.argv[1])
new = pd.read_csv(sys.argv[2])

# Business key: the weather columns start with "destination_" too
WEATHER = ["destination_temperature", "destination_precipitation"]
KEY = ["departure_week"] + [
    c for c in old.columns
    if c.startswith(("tier_", "travel_type_", "region_", "agency_type_", "destination_"))
    and c not in WEATHER
]

merged = old.merge(new, on=KEY, suffixes=("_old", "_new"))
print("rows aligned:", len(merged), "of", len(old))

for col in old.columns:
    if col in KEY:
        continue
    gap = (merged[f"{col}_old"] - merged[f"{col}_new"]).abs()
    print(f"{col:28s} rows different: {(gap > 1e-6).sum():7d}   max gap: {gap.max():.4f}")