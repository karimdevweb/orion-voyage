# ---------------------------------------------------------------
# error_analysis_v1.py
# Breaks down the V1 model error by business category, on the same
# validation weeks as the training.
# Usage : python error_analysis_v1.py ../dataset/training_dataset.csv
# ---------------------------------------------------------------
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------
# 1. Rebuild the V1 model and its validation predictions
#    Same data, same chronological split, same features as V1.
#    error > 0 : over-forecast (empty seats)
#    error < 0 : under-forecast (customers turned away)
# ---------------------------------------------------------------
csv_path = sys.argv[1]
dataset = pd.read_csv(csv_path)

weeks = pd.to_datetime(dataset["departure_week"])
y = dataset["reservations"]
X = dataset.drop(columns=["departure_week", "reservations", "capacity"])

unique_weeks = pd.Series(weeks.unique()).sort_values()
cutoff = unique_weeks.iloc[int(len(unique_weeks) * 0.8)]
train = weeks < cutoff

model = LinearRegression().fit(X[train], y[train])

valid = dataset[~train].copy()
valid["departure_week"] = weeks[~train]
valid["predicted"] = model.predict(X[~train])
valid["error"] = valid["predicted"] - valid["reservations"]
valid["abs_error"] = valid["error"].abs()

print("lignes de validation :", len(valid))
print("MAE globale :", round(valid["abs_error"].mean(), 4))



# ---------------------------------------------------------------
# 2. Turn the 0/1 columns back into readable categories
#    For each variable, one modality was dropped by the encoding:
#    a row with all its columns at 0 belongs to that reference.
# ---------------------------------------------------------------
def decode(df, prefix, reference, exclude=()):
    cols = [c for c in df.columns if c.startswith(prefix) and c not in exclude]
    label = df[cols].idxmax(axis=1).str.replace(prefix, "", regex=False)
    return label.where(df[cols].sum(axis=1) == 1, reference)


valid["tier"] = decode(valid, "tier_", "luxury")
valid["travel_type"] = decode(valid, "travel_type_", "couple")
valid["destination"] = decode(
    valid, "destination_", "amsterdam",
    exclude=("destination_temperature", "destination_precipitation"),
)

# Sales point: a region, or the website (web rows have all regions at 0)
valid["sales_point"] = decode(valid, "region_", "auvergne_rhone_alpes")
valid.loc[valid["agency_type_web"] == 1, "sales_point"] = "site_web"

valid["month"] = valid["departure_week"].dt.month
valid["season"] = valid["month"].map(
    lambda m: "haute saison (juin-aout)" if m in (6, 7, 8) else "hors saison"
)
valid["school_holiday"] = valid["school_holiday"].map({1: "vacances", 0: "hors vacances"})

# Activity level, based on the real number of reservations
valid["activity"] = pd.cut(
    valid["reservations"],
    bins=[-1, 2, 9, float("inf")],
    labels=["faible (0-2)", "moyenne (3-9)", "forte (10+)"],
)

print(valid[["sales_point", "destination", "tier", "travel_type",
             "season", "school_holiday", "activity"]].head())


# ---------------------------------------------------------------
# 3. Error by category
#    For each group: number of rows, average real reservations,
#    MAE (size of the error) and bias (direction of the error:
#    > 0 over-forecast, < 0 under-forecast).
#    Sorted from the worst MAE to the best.
# ---------------------------------------------------------------
def error_by(df, category):
    return (
        df.groupby(category, observed=True)
        .agg(
            rows=("abs_error", "size"),
            mean_reservations=("reservations", "mean"),
            mae=("abs_error", "mean"),
            bias=("error", "mean"),
        )
        .round(3)
        .sort_values("mae", ascending=False)
    )


CATEGORIES = [
    "season", "month", "school_holiday", "activity",
    "sales_point", "destination", "tier", "travel_type",
]

results = {category: error_by(valid, category) for category in CATEGORIES}

for category, table in results.items():
    print(f"\n=== {category} ===")
    print(table)



# ---------------------------------------------------------------
# 4. Save one CSV per category
#    Readable in Excel, ready to be pasted in the report.
# ---------------------------------------------------------------
from pathlib import Path

OUT = OUT = Path(__file__).resolve().parent / "outputs" / "error_analysis"
OUT.mkdir(parents=True, exist_ok=True)

for category, table in results.items():
    table.to_csv(OUT / f"error_by_{category}.csv")

print("\ntableaux enregistres dans", OUT)