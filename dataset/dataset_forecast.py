# %%
# ---------------------------------------------------------------
# 1. Imports
#    dataset_forecast builds the forecast_dataset table: the 45 model
#    variables for every offer, every sales point and the 52 weeks
#    that follow the history.
# ---------------------------------------------------------------
import sys
import pandas as pd
import requests

sys.path.append("../sqlServer")
from db_sql_class import OrionDB

print("libraries imported")

# %%
# ---------------------------------------------------------------
# 2. Settings
#    The forecast covers the 52 weeks that follow the history.
# ---------------------------------------------------------------
HORIZON_WEEKS = 52

print("horizon:", HORIZON_WEEKS, "weeks")

# %%
# ---------------------------------------------------------------
# 3. Read the history from the database
#    Same query as dataset_train: cross_table with the destination
#    name and its distance.
# ---------------------------------------------------------------
db = OrionDB()
history = db.read("""
SELECT t.*, d.name AS destination, d.distance_km
FROM cross_table t
JOIN destinations d ON d.destination_id = t.destination_id
""")
history["departure_week"] = pd.to_datetime(history["departure_week"])

print("history:", history.shape)
history.head()

# %%
# ---------------------------------------------------------------
# 4. Weeks to forecast
#    The forecast starts the week after the last week of the history.
# ---------------------------------------------------------------
last_week = history["departure_week"].max()
forecast_weeks = pd.date_range(
    last_week + pd.Timedelta(weeks=1), periods=HORIZON_WEEKS, freq="W-MON"
)

print("last week of history:", last_week.date())
print("forecast:", forecast_weeks[0].date(), "to", forecast_weeks[-1].date())

# %%
# ---------------------------------------------------------------
# 5. Normals of weather and events
#    For each week of the year (1 to 53), the average over all the
#    years of the history (2024, 2025 and 2026).
#    Destination weather and events: per destination.
#    Departure weather: per region.
# ---------------------------------------------------------------
history["week_of_year"] = (history["departure_week"].dt.day_of_year  - 1) // 7 + 1

destination_normals = history.groupby(["destination", "week_of_year"], as_index=False).agg(
    destination_temperature=("destination_temperature", "mean"),
    destination_precipitation=("destination_precipitation", "mean"),
    weekly_events=("weekly_events", "mean"),
)

source_normals = history.groupby(["region", "week_of_year"], as_index=False).agg(
    source_temperature=("source_temperature", "mean"),
    source_precipitation=("source_precipitation", "mean"),
)

print(len(destination_normals), "destination normals |", len(source_normals), "source normals")
destination_normals.head()

# %%
# ---------------------------------------------------------------
# 6. Public holidays of the forecast period
#    Official French state API (metropolitan France), one call.
#    Only the days inside the 52 forecast weeks are kept.
# ---------------------------------------------------------------
PUBLIC_HOLIDAYS_API = "https://calendrier.api.gouv.fr/jours-feries/metropole.json"

response = requests.get(PUBLIC_HOLIDAYS_API, timeout=60)
response.raise_for_status()

public_holidays = pd.DataFrame(list(response.json().items()), columns=["date", "name"])
public_holidays["date"] = pd.to_datetime(public_holidays["date"])

period_end = forecast_weeks[-1] + pd.Timedelta(days=6)
public_holidays = public_holidays[
    public_holidays["date"].between(forecast_weeks[0], period_end)
].sort_values("date").reset_index(drop=True)

print(len(public_holidays), "public holidays")
public_holidays

# %%
# ---------------------------------------------------------------
# 7. Long weekends and bridges, per week
#    Same rule as the reservations generation:
#    Monday or Friday -> 3-day weekend, Tuesday or Thursday -> bridge.
#    Each holiday is attached to the Monday of its week; a week with
#    two holidays keeps the max of each flag.
# ---------------------------------------------------------------
weekday = public_holidays["date"].dt.day_of_week

public_holidays["long_weekend"] = weekday.isin([0, 4]).astype(int)
public_holidays["bridge"] = weekday.isin([1, 3]).astype(int)
public_holidays["departure_week"] = public_holidays["date"] - pd.to_timedelta(weekday, unit="D")

holiday_flags = public_holidays.groupby("departure_week", as_index=False).agg(
    long_weekend=("long_weekend", "max"),
    bridge=("bridge", "max"),
)

print(len(holiday_flags), "weeks with a public holiday")
holiday_flags

# %%
# ---------------------------------------------------------------
# 8. School holidays of the forecast period
#    Same API and same reference académies as the school_holidays
#    notebook (the calendar is identical for every académie of a zone).
#    The school years are computed from the forecast weeks: a school
#    year starts in September.
# ---------------------------------------------------------------
SCHOOL_API = "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/fr-en-calendrier-scolaire/records"
REFERENCES = {"Bordeaux": "A", "Lille": "B", "Paris": "C"}

SCHOOL_YEARS = sorted({
    f"{d.year}-{d.year + 1}" if d.month >= 9 else f"{d.year - 1}-{d.year}"
    for d in forecast_weeks
})
print("school years:", SCHOOL_YEARS)

rows = []
for city, zone in REFERENCES.items():
    for year in SCHOOL_YEARS:
        params = {"where": f"annee_scolaire = '{year}' AND location = '{city}'", "limit": 100}
        data = requests.get(SCHOOL_API, params=params, timeout=60).json()
        for record in data["results"]:
            rows.append({
                "zone": zone,
                "description": record["description"],
                "start_date": record["start_date"][:10],
                "end_date": record["end_date"][:10],
            })

school_holidays = pd.DataFrame(rows).drop_duplicates()
school_holidays["start_date"] = pd.to_datetime(school_holidays["start_date"])
school_holidays["end_date"] = pd.to_datetime(school_holidays["end_date"])

print(len(school_holidays), "school holiday periods")
school_holidays.groupby("zone").size()

# %%
# ---------------------------------------------------------------
# 9. School holiday flag, per zone and per week
#    Same rule as the reservations generation: a week counts as
#    holiday if it overlaps a holiday period of its zone.
#    For the website: the share of the three zones on holiday.
# ---------------------------------------------------------------
zones = db.read("SELECT zone_id, label FROM zones")
school_holidays = school_holidays.merge(zones, left_on="zone", right_on="label")

check = pd.DataFrame({"departure_week": forecast_weeks}).merge(
    school_holidays[["zone_id", "start_date", "end_date"]], how="cross"
)
check["week_end"] = check["departure_week"] + pd.Timedelta(days=6)

inside = check[
    (check["departure_week"] <= check["end_date"])
    & (check["week_end"] >= check["start_date"])
]
holiday_weeks = inside[["zone_id", "departure_week"]].drop_duplicates()
holiday_weeks["school_holiday"] = 1.0

national_share = (
    holiday_weeks.groupby("departure_week")["zone_id"].nunique() / 3
).rename("national_share").reset_index()

print(len(holiday_weeks), "holiday weeks (all zones)")
print(holiday_weeks.groupby("zone_id").size())

# %%
# ---------------------------------------------------------------
# 10. Forecast grid
#     Static attributes of each offer x sales point (they never
#     change from one week to another), crossed with the 52
#     forecast weeks. Weekly columns are removed: they are rebuilt
#     in the next cells.
# ---------------------------------------------------------------
WEEKLY_COLUMNS = [
        "row_id", "departure_week", "departure_month", "week_of_year", "month", "school_holiday",
    "destination_temperature", "destination_precipitation",
    "source_temperature", "source_precipitation",
    "weekly_events", "long_weekend", "bridge", "reservations",
]

static = history.drop(columns=WEEKLY_COLUMNS, errors="ignore").drop_duplicates()
print(len(static), "offer x sales point combinations")
print("static columns:", list(static.columns))

grid = static.merge(pd.DataFrame({"departure_week": forecast_weeks}), how="cross")
print("grid:", grid.shape)
grid.head()

# %%
# ---------------------------------------------------------------
# 11. Weekly columns
#     Month and week number from the date, weather and events
#     normals, public holiday flags, school holidays of the zone.
#     The website has no zone: it gets the share of the three
#     zones on holiday.
# ---------------------------------------------------------------
grid["departure_month"] = grid["departure_week"].dt.month
grid["week_of_year"] = (grid["departure_week"].dt.day_of_year  - 1) // 7 + 1

grid = grid.merge(destination_normals, on=["destination", "week_of_year"], how="left")
grid = grid.merge(source_normals, on=["region", "week_of_year"], how="left")

grid = grid.merge(holiday_flags, on="departure_week", how="left")
grid[["long_weekend", "bridge"]] = grid[["long_weekend", "bridge"]].fillna(0).astype(int)

grid = grid.merge(holiday_weeks, on=["zone_id", "departure_week"], how="left")
grid = grid.merge(national_share, on="departure_week", how="left")
grid["school_holiday"] = grid["school_holiday"].fillna(0.0)
website = grid["zone_id"].isna()
grid.loc[website, "school_holiday"] = grid.loc[website, "national_share"].fillna(0.0)
grid = grid.drop(columns=["national_share"])

print("grid:", grid.shape)
print("missing values:", int(grid.isna().sum().sum()) - int(grid["zone_id"].isna().sum()))
grid.groupby("region")["school_holiday"].sum()

# %%
# ---------------------------------------------------------------
# 12. Encoding, identical to dataset_train
#     Same dropped columns, same one-hot encoding, same name
#     cleaning, same dropped online column. The columns are then
#     checked and ordered against the training_dataset table.
# ---------------------------------------------------------------
CATEGORICAL = ["tier", "travel_type", "region", "agency_type", "departure_month", "destination"]

training_columns = db.read("SELECT TOP 0 * FROM training_dataset").columns.drop(["row_id", "reservations"])

encoded = grid.drop(columns=["offer_id", "zone_id", "destination_id", "week_of_year"])
encoded["departure_month"] = encoded["departure_month"].astype(str)
encoded = pd.get_dummies(encoded, columns=CATEGORICAL, drop_first=True, dtype=int)

encoded.columns = (
    encoded.columns
    .str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
    .str.replace(r"[^0-9a-zA-Z_]", "_", regex=True)
    .str.lower()
)
encoded = encoded.drop(columns=["region_online"])

print("missing columns:", sorted(set(training_columns) - set(encoded.columns)))
print("extra columns:", sorted(set(encoded.columns) - set(training_columns)))

encoded = encoded[training_columns]
print("encoded:", encoded.shape)
encoded.head()

# %%
# ---------------------------------------------------------------
# 13. Save the forecast dataset
#     Readable keys first (offer, sales point, destination, tier,
#     travel type) so the predictions can be shown as they are,
#     then the same columns as training_dataset, without
#     reservations (the value to predict).
#     weekly_events is an average of the history: it is rounded to
#     the nearest integer, as in training_dataset.
# ---------------------------------------------------------------
encoded["weekly_events"] = encoded["weekly_events"].round().astype(int)

keys = grid[["offer_id", "region", "destination", "tier", "travel_type"]]
forecast_dataset = pd.concat([keys, encoded], axis=1)

db.save(forecast_dataset, "forecast_dataset", """
CREATE TABLE forecast_dataset (
    row_id                            INT IDENTITY(1,1) PRIMARY KEY,
    offer_id                          INT NOT NULL,
    region                            NVARCHAR(50) NOT NULL,
    destination                       NVARCHAR(50) NOT NULL,
    tier                              NVARCHAR(20) NOT NULL,
    travel_type                       NVARCHAR(20) NOT NULL,
    capacity                          INT NOT NULL,
    departure_week                    DATE NOT NULL,
    population                        INT NOT NULL,
    median_income                     DECIMAL(10,2) NOT NULL,
    school_holiday                    DECIMAL(5,4) NOT NULL,
    destination_temperature           DECIMAL(5,2),
    destination_precipitation         DECIMAL(6,2),
    source_temperature                DECIMAL(5,2),
    source_precipitation              DECIMAL(6,2),
    weekly_events                     INT,
    long_weekend                      TINYINT NOT NULL,
    bridge                            TINYINT NOT NULL,
    distance_km                       INT NOT NULL,
    tier_premium                      TINYINT NOT NULL,
    tier_standard                     TINYINT NOT NULL,
    travel_type_family                TINYINT NOT NULL,
    travel_type_group                 TINYINT NOT NULL,
    travel_type_solo                  TINYINT NOT NULL,
    region_bourgogne_franche_comte    TINYINT NOT NULL,
    region_bretagne                   TINYINT NOT NULL,
    region_centre_val_de_loire        TINYINT NOT NULL,
    region_grand_est                  TINYINT NOT NULL,
    region_hauts_de_france            TINYINT NOT NULL,
    region_ile_de_france              TINYINT NOT NULL,
    region_normandie                  TINYINT NOT NULL,
    region_nouvelle_aquitaine         TINYINT NOT NULL,
    region_occitanie                  TINYINT NOT NULL,
    region_pays_de_la_loire           TINYINT NOT NULL,
    region_provence_alpes_cote_d_azur TINYINT NOT NULL,
    agency_type_web                   TINYINT NOT NULL,
    departure_month_2                 TINYINT NOT NULL,
    departure_month_3                 TINYINT NOT NULL,
    departure_month_4                 TINYINT NOT NULL,
    departure_month_5                 TINYINT NOT NULL,
    departure_month_6                 TINYINT NOT NULL,
    departure_month_7                 TINYINT NOT NULL,
    departure_month_8                 TINYINT NOT NULL,
    departure_month_9                 TINYINT NOT NULL,
    departure_month_10                TINYINT NOT NULL,
    departure_month_11                TINYINT NOT NULL,
    departure_month_12                TINYINT NOT NULL,
    destination_barcelone             TINYINT NOT NULL,
    destination_londres               TINYINT NOT NULL,
    destination_madrid                TINYINT NOT NULL,
    destination_miami                 TINYINT NOT NULL,
    destination_new_york              TINYINT NOT NULL,
    destination_prague                TINYINT NOT NULL
)
""")

print("forecast_dataset:", forecast_dataset.shape)

# %%
# ---------------------------------------------------------------
# 14. Close the connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connection closed")


