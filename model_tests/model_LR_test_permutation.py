# %%
# ---------------------------------------------------------------
# 1. Imports and database connection
#    The model reads the encoded table, nothing is transformed here:
#    all the preparation stays in the dataset notebook.
# ---------------------------------------------------------------
import pandas as pd
import sys

import json
import hashlib
from pathlib import Path


# %%
# ---------------------------------------------------------------
# 2. Read the encoded dataset from the CSV
#    Cloud Shell cannot reach the local SQL Server, so the script
#    reads the exported file given as an argument.
# ---------------------------------------------------------------
csv_path = sys.argv[1]
dataset = pd.read_csv(csv_path)

print(dataset.shape)

# %%
# ---------------------------------------------------------------
# 3. Quality checks on the received file
#    The script cannot trust the file it is given: it may have been
#    edited, truncated or replaced. Training stops on invalid data.
#    Line numbers are given as in the CSV (header = line 1).
# ---------------------------------------------------------------

# 3a. Missing values
if dataset.isna().any().any():
    sys.exit("Erreur qualite : valeurs manquantes")

# 3b. Negative reservations, impossible in business terms
negative = dataset.index[dataset["reservations"] < 0]
if len(negative) > 0:
    sys.exit(f"Erreur qualite : ligne {negative[0] + 2}, reservations negatives")

# 3c. Duplicates on the business key:
#     week x destination x tier x travel type x region x channel
WEATHER = ["destination_temperature", "destination_precipitation"]
key = ["departure_week"] + [
    c for c in dataset.columns
    if c.startswith(("tier_", "travel_type_", "region_", "agency_type_", "destination_"))
    and c not in WEATHER
]
duplicates = dataset.index[dataset.duplicated(subset=key)]
if len(duplicates) > 0:
    sys.exit(f"Erreur qualite : ligne {duplicates[0] + 2}, doublon sur la cle metier")

# 3d. Enough weeks for a chronological split
if dataset["departure_week"].nunique() < 10:
    sys.exit("Erreur qualite : moins de 10 semaines, split impossible")

print("controles qualite OK")

# %%
# ---------------------------------------------------------------
# 4. Build the features, the target and the time reference
#    row_id is a surrogate key, departure_week is kept aside to split
#    train and test chronologically, never used as a feature.
# ---------------------------------------------------------------
weeks = pd.to_datetime(dataset["departure_week"])
y = dataset["reservations"]
X = dataset.drop(columns=["departure_week", "reservations", "capacity"])

print("X :", X.shape, " y :", y.shape)
X.head()

# %%
# ---------------------------------------------------------------
# 5. Chronological train / test split
#    The cut is a date, not a random draw: the model learns on the
#    oldest weeks and is tested on the most recent ones.
# ---------------------------------------------------------------
unique_weeks = pd.Series(weeks.unique()).sort_values()
cutoff = unique_weeks.iloc[int(len(unique_weeks) * 0.8)]

train = weeks < cutoff

X_train, X_test = X[train], X[~train]
y_train, y_test = y[train], y[~train]

print("cutoff :", cutoff.date())
print("train :", X_train.shape, " test :", X_test.shape)

# %%
# ---------------------------------------------------------------
# 6. Train the model
#    Linear regression: one coefficient per column plus an intercept.
#    Fitted on the train set only.
# ---------------------------------------------------------------
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("intercept :", round(model.intercept_, 3))
print("coefficients :", len(model.coef_))

# %%
# ---------------------------------------------------------------
# 7. Evaluate on the test set
#    MAE is the average error in reservations, directly readable by
#    the business. RMSE penalises the large errors more, so it shows
#    whether the model fails badly on some weeks.
# ---------------------------------------------------------------
from sklearn.metrics import mean_absolute_error, mean_squared_error , r2_score

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)
print("R2   :", round(r2, 3))
print("MAE  :", round(mae, 3))
print("RMSE :", round(rmse, 3))
print("moyenne reelle :", round(y_test.mean(), 3))

# %%
# ---------------------------------------------------------------
# 8. Naive baseline
#    Always predicts the train average, ignoring every variable.
#    A model that does not beat this brings no value.
# ---------------------------------------------------------------
baseline = [y_train.mean()] * len(y_test)
baseline_mae = mean_absolute_error(y_test, baseline)

print("MAE modele   :", round(mae, 3))
print("MAE baseline :", round(baseline_mae, 3))
print("gain         :", round((1 - mae / baseline_mae) * 100, 1), "%")

# %%
# ---------------------------------------------------------------
# 9. Read the coefficients
#    One line per variable: how much it adds to or removes from the
#    prediction. Sorted by absolute weight to see what drives the model.
# ---------------------------------------------------------------
coefficients = pd.DataFrame({
    "variable": X_train.columns,
    "coefficient": model.coef_,
}).sort_values("coefficient", key=abs, ascending=False)

coefficients.head(20)

# %%
# ---------------------------------------------------------------
# 10. Save the artefacts
#     model.json  : what the model learned (features, weights, split)
#     metrics.json: how well it does and on which exact file
#     The SHA-256 fingerprint proves which CSV produced these results.
# ---------------------------------------------------------------
Path("outputs").mkdir(exist_ok=True)

sha256_input = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()

model_artifact = {
    "features": X_train.columns.tolist(),
    "intercept": round(float(model.intercept_), 6),
    "coefficients": [round(float(c), 6) for c in model.coef_],
    "split_date": str(cutoff.date()),
}

metrics = {
    "train_rows": int(len(X_train)),
    "validation_rows": int(len(X_test)),
    "mae_v1": round(float(mae), 4),
    "rmse_v1": round(float(rmse), 4),
    "r2_v1": round(float(r2), 4),
    "mae_baseline": round(float(baseline_mae), 4),
    "split_date": str(cutoff.date()),
    "sha256_input": sha256_input,
}

Path("outputs/model.json").write_text(json.dumps(model_artifact, indent=2))
Path("outputs/metrics.json").write_text(json.dumps(metrics, indent=2))

print(json.dumps(metrics, indent=2))

# %%
# ---------------------------------------------------------------
# 11. Permutation importance (test)
#     Each column is shuffled in the validation set, one at a time.
#     The increase in MAE shows how much the model relies on it.
#     Repeated 5 times per column to smooth the randomness.
# ---------------------------------------------------------------
from sklearn.inspection import permutation_importance

result = permutation_importance(
    model, X_test, y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=42,
)

importance = pd.DataFrame({
    "variable": X_test.columns,
    "mae_increase": result.importances_mean,
}).sort_values("mae_increase", ascending=False)

print(importance.to_string(index=False))

importance.to_csv("outputs/permutation_importance.csv", index=False)


