# ---------------------------------------------------------------
# model_test_baseline_sales_point.py
# Experiment D: a more realistic baseline.
# Each line is predicted with the train average of its sales point
# (its region, or the website), instead of the global average.
# Usage : python3 model_test_baseline_sales_point.py training_dataset.csv
# ---------------------------------------------------------------
import sys
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error


# ---------------------------------------------------------------
# 1. Read the file and apply the same chronological split
# ---------------------------------------------------------------
csv_path = sys.argv[1]
dataset = pd.read_csv(csv_path)

weeks = pd.to_datetime(dataset["departure_week"])
unique_weeks = pd.Series(weeks.unique()).sort_values()
cutoff = unique_weeks.iloc[int(len(unique_weeks) * 0.8)]

train = dataset[weeks < cutoff]
valid = dataset[weeks >= cutoff]


# ---------------------------------------------------------------
# 2. Average per sales point on the train set
#    Sales point = the region columns + the web channel (13 points).
# ---------------------------------------------------------------
key = [c for c in dataset.columns if c.startswith("region_")] + ["agency_type_web"]

point_mean = (
    train.groupby(key, as_index=False)["reservations"].mean()
    .rename(columns={"reservations": "prediction"})
)


# ---------------------------------------------------------------
# 3. Predict and evaluate on the validation set
#    A sales point absent from the train falls back to the global average.
# ---------------------------------------------------------------
valid = valid.merge(point_mean, on=key, how="left")
valid["prediction"] = valid["prediction"].fillna(train["reservations"].mean())

mae = mean_absolute_error(valid["reservations"], valid["prediction"])

print("Date de split :", cutoff.date())
print("MAE baseline par point de vente :", round(mae, 4))


# ---------------------------------------------------------------
# 4. Save the result
# ---------------------------------------------------------------
Path("outputs").mkdir(exist_ok=True)
Path("outputs/metrics_avg_per_sales_point.json").write_text(json.dumps({
    "split_date": str(cutoff.date()),
    "mae_baseline_sales_point": round(mae, 4),
}, indent=2))