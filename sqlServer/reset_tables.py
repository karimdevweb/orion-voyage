# ---------------------------------------------------------------
# reset_tables.py
# Drops every table of the ORION data chain, so the pipeline can
# rebuild the database from scratch.
# Tables are dropped in the reverse order of their foreign keys:
# a table that points to another one is dropped first.
# Usage: python sqlServer/reset_tables.py
# ---------------------------------------------------------------
from db_sql_class import OrionDB

TABLES = [
    "training_dataset",
    "reservations",
    "cross_table",
    "events",
    "weather_destination",
    "weather_agency",
    "offers",
    "agencies",
    "cities",
    "school_holidays",
    "public_holidays",
    "destinations",
    "travel_types",
    "zones",
]

db = OrionDB()

for table in TABLES:
    db.execute(f"DROP TABLE IF EXISTS {table}")
    print(f"{table}: dropped")

db.close()
print("connection closed")