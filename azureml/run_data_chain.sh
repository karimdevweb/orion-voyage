#!/bin/bash
# ---------------------------------------------------------------
# run_data_chain.sh
# Runs the whole ORION data chain, in order, inside the Azure ML job.
# set -e: stop at the first script that fails, so a broken table
# never feeds the next steps.
# PYTHONPATH lets every script import db_sql_class from sqlServer.
# ---------------------------------------------------------------
set -e
export PYTHONPATH="$PWD/sqlServer"

scripts=(
  sqlServer/reset_tables.py
  zone/zone.py
  cities/cities.py
  agencies/agencies.py
  destinations/destination.py
  travelType/travelType.py
  school_holidays/school_holidays.py
  public_holidays/public_holidays.py
  offers/offers.py
  weather_agency/weather_agency.py
  weather_destination/weather_destination.py
  events/events.py
  reservations/reservations.py
  dataset/dataset_train.py
  dataset/dataset_forecast.py
  model_IA/gradient_boosting/train_gradient_boosting_v2.py
)

for script in "${scripts[@]}"; do
  echo "=== $script"
  python "$script"
done

echo "data chain finished"