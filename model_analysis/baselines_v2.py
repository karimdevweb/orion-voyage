# ---------------------------------------------------------------
# baselines_v2.py
# Compares the V2 model (gradient boosting) and the reference model
# (V1 linear regression on V2 data) to simple forecasting methods
# that need no learning, on the same validation weeks.
# Usage: python model_analysis/baselines_v2.py dataset/training_dataset.csv
# ---------------------------------------------------------------
import sys
import json
import hashlib
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------
# 1. Read the data and apply the same chronological split
#    KEY identifies one combination: the same offer (destination,
#    tier, travel type) in the same sales point (region or web).
#    The weather columns start with "destination_" too, so they are
#    excluded from the key.
# ---------------------------------------------------------------
csv_path = sys.argv[1]
dataset = pd.read_csv(csv_path)
dataset["week"] = pd.to_datetime(dataset["departure_week"])

unique_weeks = pd.Series(dataset["week"].unique()).sort_values()
cutoff = unique_weeks.iloc[int(len(unique_weeks) * 0.8)]
train = dataset[dataset["week"] < cutoff]
valid = dataset[dataset["week"] >= cutoff].copy()

WEATHER = ["destination_temperature", "destination_precipitation"]
KEY = [
    c for c in dataset.columns
    if c.startswith(("tier_", "travel_type_", "region_", "agency_type_", "destination_"))
    and c not in WEATHER
]

print("validation:", len(valid), "rows, from", cutoff.date())
print("key columns:", len(KEY))


# ---------------------------------------------------------------
# 2. The models to compare
# 2a. V2 model: the saved gradient boosting, reloaded as is.
#     Both fingerprints are checked against metrics.json: the model
#     file is the one that was trained (and will be deployed), and
#     the CSV is the one it was trained on.
# ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model_IA" / "gradient_boosting" / "outputs"

model_file = MODEL_DIR / "model.joblib"
saved_metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
saved_model = json.loads((MODEL_DIR / "model.json").read_text())

if hashlib.sha256(model_file.read_bytes()).hexdigest() != saved_metrics["sha256_model"]:
    sys.exit("Model file does not match metrics.json")
if hashlib.sha256(Path(csv_path).read_bytes()).hexdigest() != saved_metrics["sha256_input"]:
    sys.exit("CSV does not match the one the model was trained on")

boosting = joblib.load(model_file)
valid["pred_boosting"] = boosting.predict(valid[saved_model["features"]])

# ---------------------------------------------------------------
# 2b. Reference model: V1 linear regression trained on V2 data,
#     with the same 42 features as the reference notebook.
# ---------------------------------------------------------------
LINEAR_FEATURES = [c for c in dataset.columns if c not in (
    "departure_week", "week", "reservations", "capacity",
    "population", "median_income", "distance_km",
)]

linear = LinearRegression().fit(train[LINEAR_FEATURES], train["reservations"])
valid["pred_linear"] = linear.predict(valid[LINEAR_FEATURES])

for name, col in [("V2 boosting", "pred_boosting"), ("V1 linear on V2 data", "pred_linear")]:
    print(f"{name} MAE:", round((valid[col] - valid["reservations"]).abs().mean(), 4))



# ---------------------------------------------------------------
# 3. The four baselines, all built from weeks before the cutoff only
#    (except the moving average, see 3d)
# ---------------------------------------------------------------

# 3a. Global average of the training weeks
valid["pred_global"] = train["reservations"].mean()

# 3b. Average of the same sales point for the same month
SALES_POINT = [c for c in dataset.columns if c.startswith("region_")] + ["agency_type_web"]
train = train.assign(month=train["week"].dt.month)
valid["month"] = valid["week"].dt.month

point_month = (
    train.groupby(SALES_POINT + ["month"], as_index=False)["reservations"].mean()
    .rename(columns={"reservations": "pred_point_month"})
)
valid = valid.merge(point_month, on=SALES_POINT + ["month"], how="left")

# 3c. Seasonal naive: same combination, same week 52 weeks earlier
last_year = dataset[KEY + ["week", "reservations"]].copy()
last_year["week"] = last_year["week"] + pd.Timedelta(weeks=52)
last_year = last_year.rename(columns={"reservations": "pred_seasonal"})
valid = valid.merge(last_year, on=KEY + ["week"], how="left")

print("missing forecasts:",
      valid[["pred_point_month", "pred_seasonal"]].isna().sum().to_dict())

# 3d. Moving average: mean of the 4 previous weeks for the same combination.
#     It forecasts one week ahead, using the real reservations of the
#     weeks just before, validation weeks included: this gives it an
#     advantage over the models, which forecast the 30 weeks at once.
history = dataset[KEY + ["week", "reservations"]].sort_values(KEY + ["week"])
history["pred_moving_avg"] = (
    history.groupby(KEY)["reservations"]
    .transform(lambda s: s.shift(1).rolling(4).mean())
)
valid = valid.merge(history[KEY + ["week", "pred_moving_avg"]], on=KEY + ["week"], how="left")

print("missing moving average:", valid["pred_moving_avg"].isna().sum())





# ---------------------------------------------------------------
# 4. Compare all methods on the same rows, and save the table
#    MAE: size of the error. Bias: > 0 over-forecast, < 0 under-forecast.
#    MAE in high season (June-August), where V1 struggled the most.
# ---------------------------------------------------------------
METHODS = {
    "Gradient boosting (V2)": "pred_boosting",
    "Linear regression (reference)": "pred_linear",
    "Global average": "pred_global",
    "Sales point x month": "pred_point_month",
    "Seasonal naive": "pred_seasonal",
    "Moving average 4 weeks": "pred_moving_avg",
}

high_season = valid["month"].isin([6, 7, 8])
rows = []
for name, col in METHODS.items():
    error = valid[col] - valid["reservations"]
    rows.append({
        "method": name,
        "mae": round(error.abs().mean(), 3),
        "bias": round(error.mean(), 3),
        "mae_high_season": round(error[high_season].abs().mean(), 3),
    })

comparison = pd.DataFrame(rows).sort_values("mae")
print("\n", comparison.to_string(index=False))

OUT = Path(__file__).resolve().parent / "outputs" / "baselines_v2"
OUT.mkdir(parents=True, exist_ok=True)
comparison.to_csv(OUT / "baselines_comparison_rows.csv", index=False)
print("\ntable saved in", OUT)



# ---------------------------------------------------------------
# 5. Same comparison at the business decision level: one offer
#    (destination x tier x travel type) for one week, all 13 sales
#    points added together. This is where the tour operator decides
#    how many seats to buy.
#    Relative error = MAE / average reservations, readable by the business.
# ---------------------------------------------------------------
OFFER = [c for c in KEY if c.startswith(("tier_", "travel_type_", "destination_"))]
PRED_COLUMNS = list(METHODS.values())

offer_week = (
    valid.groupby(OFFER + ["week", "month"], as_index=False)[["reservations"] + PRED_COLUMNS]
    .sum()
)

high_season_offer = offer_week["month"].isin([6, 7, 8])
mean_reservations = offer_week["reservations"].mean()

rows = []
for name, col in METHODS.items():
    error = offer_week[col] - offer_week["reservations"]
    rows.append({
        "method": name,
        "mae": round(error.abs().mean(), 2),
        "relative_error_pct": round(error.abs().mean() / mean_reservations * 100, 1),
        "bias": round(error.mean(), 2),
        "mae_high_season": round(error[high_season_offer].abs().mean(), 2),
    })

comparison_offer = pd.DataFrame(rows).sort_values("mae")

print("\nOffer x week:", len(offer_week), "rows, average",
      round(mean_reservations, 1), "reservations")
print(comparison_offer.to_string(index=False))

comparison_offer.to_csv(OUT / "baselines_comparison_offer_week.csv", index=False)