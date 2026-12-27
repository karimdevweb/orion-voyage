"""Weekly reservations forecast with the registered model.

Reads the forecast_dataset table, loads the model given by Azure ML
(registered model orion-reservations), predicts the reservations of
each offer x sales point x week and writes the forecasts table.

Usage (inside an Azure ML job):
    python predict_forecasts.py --model <model folder> --model-version <version>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from db_sql_class import OrionDB

# ---------------------------------------------------------------
# 1. Arguments
#    The model folder and its version are given by the Azure ML job.
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="folder of the registered model")
parser.add_argument("--model-version", required=True, type=int, help="version of the registered model")
args = parser.parse_args()

# ---------------------------------------------------------------
# 2. Model files
#    Searched in the whole folder: the registered model may keep a
#    sub folder.
# ---------------------------------------------------------------
model_dir = Path(args.model)
model_file = next(model_dir.rglob("model.joblib"), None)
metrics_file = next(model_dir.rglob("metrics.json"), None)
if model_file is None or metrics_file is None:
    sys.exit(f"model.joblib or metrics.json not found in {model_dir}")

# ---------------------------------------------------------------
# 3. Integrity check
#    The model file must be the one produced by the training job.
# ---------------------------------------------------------------
metrics = json.loads(metrics_file.read_text())
sha256_model = hashlib.sha256(model_file.read_bytes()).hexdigest()
if sha256_model != metrics["sha256_model"]:
    sys.exit("model.joblib does not match the hash recorded at training time")

model = joblib.load(model_file)
features = list(model.feature_names_in_)
print(f"model version {args.model_version} loaded: {len(features)} features")

# ---------------------------------------------------------------
# 4. Read the forecast dataset
#    Only database read of the script.
# ---------------------------------------------------------------
db = OrionDB()
data = db.read("SELECT * FROM forecast_dataset ORDER BY row_id")
print("forecast_dataset:", data.shape)

# ---------------------------------------------------------------
# 5. Quality checks of the inputs
# ---------------------------------------------------------------
if data.empty:
    sys.exit("forecast_dataset is empty")

missing = sorted(set(features) - set(data.columns))
if missing:
    sys.exit(f"missing columns in forecast_dataset: {missing}")

if data[features].isna().any().any():
    sys.exit("missing values in forecast_dataset")

# ---------------------------------------------------------------
# 6. Prediction
#    The model gives an average number of travellers: it is rounded
#    to the nearest integer and never exceeds the offer capacity.
# ---------------------------------------------------------------
predicted = model.predict(data[features])
if not np.isfinite(predicted).all() or (predicted < 0).any():
    sys.exit("invalid predictions (not finite or negative)")

above_capacity = int((np.round(predicted) > data["capacity"]).sum())
data["predicted_reservations"] = np.clip(np.round(predicted), 0, data["capacity"]).astype(int)
print("rows capped at capacity:", above_capacity)

# ---------------------------------------------------------------
# 7. Save the forecasts
#    Readable columns only, for the API. The destination weather is
#    the average observed in past years for that week, not a weather
#    forecast. created_at is filled by SQL Server.
# ---------------------------------------------------------------
forecasts = data[[
    "departure_week", "region", "destination", "tier", "travel_type",
    "offer_id", "capacity", "predicted_reservations", "destination_temperature",
]].copy()
forecasts["model_version"] = args.model_version

db.save(forecasts, "forecasts", """
CREATE TABLE forecasts (
    forecast_id             INT IDENTITY(1,1) PRIMARY KEY,
    departure_week          DATE NOT NULL,
    region                  NVARCHAR(50) NOT NULL,
    destination             NVARCHAR(50) NOT NULL,
    tier                    NVARCHAR(20) NOT NULL,
    travel_type             NVARCHAR(20) NOT NULL,
    offer_id                INT NOT NULL,
    capacity                INT NOT NULL,
    predicted_reservations  INT NOT NULL,
    destination_temperature DECIMAL(5,2),
    model_version           INT NOT NULL,
    created_at              DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
)
""")

# ---------------------------------------------------------------
# 8. Summary and close
# ---------------------------------------------------------------
print("weeks:", forecasts["departure_week"].min(), "to", forecasts["departure_week"].max())
print("total predicted reservations:", int(forecasts["predicted_reservations"].sum()))

db.close()
print("forecasts done")