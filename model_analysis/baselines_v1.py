# ---------------------------------------------------------------
# baselines_v1.py
# Compares the V1 model to simple forecasting methods that need no
# learning, on the same validation weeks.
# Usage : python model_analysis/baselines_v1.py dataset/training_dataset.csv
# ---------------------------------------------------------------
import sys

import pandas as pd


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

print("validation :", len(valid), "lignes, a partir du", cutoff.date())
print("colonnes de la cle :", len(KEY))


# ---------------------------------------------------------------
# 2. The V1 model, as the reference to beat
#    Same features and same training as V1.
# ---------------------------------------------------------------
from sklearn.linear_model import LinearRegression

FEATURES = [c for c in dataset.columns
            if c not in ("departure_week", "week", "reservations", "capacity")]

model = LinearRegression().fit(train[FEATURES], train["reservations"])
valid["pred_model"] = model.predict(valid[FEATURES])

print("MAE du modele V1 :",
      round((valid["pred_model"] - valid["reservations"]).abs().mean(), 4))


# ---------------------------------------------------------------
# 3. The three baselines, all built from weeks before the cutoff only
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

print("previsions manquantes :",
      valid[["pred_point_month", "pred_seasonal"]].isna().sum().to_dict())

# 3d. Moving average: mean of the 4 previous weeks for the same combination.
#     It forecasts one week ahead, using the real reservations of the
#     weeks just before, validation weeks included: this gives it an
#     advantage over the model, which forecasts the 30 weeks at once.
history = dataset[KEY + ["week", "reservations"]].sort_values(KEY + ["week"])
history["pred_moving_avg"] = (
    history.groupby(KEY)["reservations"]
    .transform(lambda s: s.shift(1).rolling(4).mean())
)
valid = valid.merge(history[KEY + ["week", "pred_moving_avg"]], on=KEY + ["week"], how="left")

print("moyenne mobile manquante :", valid["pred_moving_avg"].isna().sum())


# ---------------------------------------------------------------
# 4. Compare all methods on the same lines, and save the table
#    MAE: size of the error. Bias: > 0 over-forecast, < 0 under-forecast.
#    MAE in high season (June-August), where V1 struggles the most.
# ---------------------------------------------------------------
from pathlib import Path

METHODS = {
    "Modele V1": "pred_model",
    "Moyenne globale": "pred_global",
    "Point de vente x mois": "pred_point_month",
    "Naive saisonniere": "pred_seasonal",
    "Moyenne mobile 4 semaines": "pred_moving_avg",
}

high_season = valid["month"].isin([6, 7, 8])
rows = []
for name, col in METHODS.items():
    error = valid[col] - valid["reservations"]
    rows.append({
        "methode": name,
        "mae": round(error.abs().mean(), 3),
        "biais": round(error.mean(), 3),
        "mae_haute_saison": round(error[high_season].abs().mean(), 3),
    })

comparison = pd.DataFrame(rows).sort_values("mae")
print("\n", comparison.to_string(index=False))

OUT = Path(__file__).resolve().parent / "outputs" / "baselines"
OUT.mkdir(parents=True, exist_ok=True)
comparison.to_csv(OUT / "baselines_comparison.csv", index=False)
print("\ntableau enregistre dans", OUT)