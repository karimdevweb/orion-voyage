# ---------------------------------------------------------------
# train_gradient_boosting_v2.py
# Trains the V2 model (gradient boosting, Poisson loss) on the
# training_dataset table of the database, and saves the model and its
# metrics in outputs/, collected by Azure ML as the job outputs.
# Same quality checks, same split and same parameters as the notebook.
# Usage, from the project root:
#     PYTHONPATH=sqlServer python model_IA/gradient_boosting/train_gradient_boosting_v2.py
# ---------------------------------------------------------------
import sys
import json
import hashlib
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from db_sql_class import OrionDB


# ---------------------------------------------------------------
# 1. Read the dataset from the database
#    ORDER BY row_id: without it, SQL Server can return the rows in
#    any order, and the fingerprint would change from one run to
#    the next even with the same data.
#    The fingerprint (SHA-256) proves which data trained the model.
# ---------------------------------------------------------------
db = OrionDB()
dataset = db.read("SELECT * FROM training_dataset ORDER BY row_id")
db.close()

dataset = dataset.drop(columns=["row_id"])
sha256_input = hashlib.sha256(dataset.to_csv(index=False).encode()).hexdigest()

print("dataset:", dataset.shape)
print("sha256_input:", sha256_input)




# ---------------------------------------------------------------
# 2. Quality checks on the data
#    Training stops on invalid data, with an explicit message.
# ---------------------------------------------------------------
if dataset.isna().any().any():
    sys.exit("Quality error: missing values")

if (dataset["reservations"] < 0).any():
    sys.exit("Quality error: negative reservations")

WEATHER = ["destination_temperature", "destination_precipitation"]
KEY = ["departure_week"] + [
    c for c in dataset.columns
    if c.startswith(("tier_", "travel_type_", "region_", "agency_type_", "destination_"))
    and c not in WEATHER
]
if dataset.duplicated(subset=KEY).any():
    sys.exit("Quality error: duplicate on the business key")

if dataset["departure_week"].nunique() < 10:
    sys.exit("Quality error: fewer than 10 weeks, split impossible")

print("quality checks OK")


# ---------------------------------------------------------------
# 3. Features, target and chronological split
#    departure_week is only used to split, never as a feature.
#    capacity is kept out of the model (see doc).
#    The 80% oldest weeks train the model, the most recent ones test it.
# ---------------------------------------------------------------
weeks = pd.to_datetime(dataset["departure_week"])
y = dataset["reservations"]
X = dataset.drop(columns=["departure_week", "reservations", "capacity"])

unique_weeks = pd.Series(weeks.unique()).sort_values()
cutoff = unique_weeks.iloc[int(len(unique_weeks) * 0.8)]
train = weeks < cutoff

X_train, X_test = X[train], X[~train]
y_train, y_test = y[train], y[~train]

print("cutoff:", cutoff.date())
print("train:", X_train.shape, " test:", X_test.shape)



# ---------------------------------------------------------------
# 4. Train the model (same parameters as the notebook)
#    loss="poisson" fits counts of reservations.
#    early_stopping is off: otherwise a random 10% of the train is
#    held out, which mixes the weeks and breaks the chronology.
# ---------------------------------------------------------------
model = HistGradientBoostingRegressor(
    loss="poisson",
    max_iter=300,
    early_stopping=False,
    random_state=42,
)
model.fit(X_train, y_train)
print("trees:", model.n_iter_)


# ---------------------------------------------------------------
# 5. Evaluate on the test weeks, and against the train average
# ---------------------------------------------------------------
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)
train_mae = mean_absolute_error(y_train, model.predict(X_train))
baseline_mae = mean_absolute_error(y_test, [y_train.mean()] * len(y_test))

print("MAE:", round(mae, 4), "| RMSE:", round(rmse, 4), "| R2:", round(r2, 4))
print("train MAE:", round(train_mae, 4), "| baseline MAE:", round(baseline_mae, 4))


# ---------------------------------------------------------------
# 6. Save the artefacts in outputs/
#    Azure ML collects this folder at the end of the job, and the
#    model is registered in the model registry from there.
# ---------------------------------------------------------------
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

joblib.dump(model, OUT / "model.joblib")
sha256_model = hashlib.sha256((OUT / "model.joblib").read_bytes()).hexdigest()

model_artifact = {
    "version": "v2",
    "model": "hist_gradient_boosting",
    "features": X_train.columns.tolist(),
    "parameters": {
        "loss": model.loss,
        "max_iter": model.max_iter,
        "learning_rate": model.learning_rate,
        "max_leaf_nodes": model.max_leaf_nodes,
        "min_samples_leaf": model.min_samples_leaf,
        "early_stopping": model.early_stopping,
        "random_state": model.random_state,
    },
    "split_date": str(cutoff.date()),
}

metrics = {
    "version": "v2",
    "model": "hist_gradient_boosting",
    "source": "Azure SQL table training_dataset",
    "train_rows": int(len(X_train)),
    "validation_rows": int(len(X_test)),
    "mae": round(float(mae), 4),
    "rmse": round(float(rmse), 4),
    "r2": round(float(r2), 4),
    "train_mae": round(float(train_mae), 4),
    "mae_baseline_mean": round(float(baseline_mae), 4),
    "split_date": str(cutoff.date()),
    "sha256_input": sha256_input,
    "sha256_model": sha256_model,
}

(OUT / "model.json").write_text(json.dumps(model_artifact, indent=2))
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(json.dumps(metrics, indent=2))