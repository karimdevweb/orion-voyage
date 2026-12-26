#!/usr/bin/env python
# coding: utf-8

# In[99]:


# ---------------------------------------------------------------
# 1. Imports and parameters
# ---------------------------------------------------------------
import sys
import numpy as np
import pandas as pd

sys.path.append("../sqlServer")
from db_sql_class import OrionDB

START = "2024-01-01"
END = "2026-11-15"

# Fixed seed so the generated data is the same on every run
rng = np.random.default_rng(42)


# In[100]:


# ---------------------------------------------------------------
# 2. Read everything the generation needs, in one place
# ---------------------------------------------------------------
db = OrionDB()

offers = db.read("""
    SELECT o.offer_id, o.destination_id, o.tier, o.capacity,
           t.label AS travel_type
    FROM offers o
    JOIN travel_types t ON t.travel_type_id = o.travel_type_id
""")

# Region, zone, population and income now come from the cities table
agencies = db.read("""
    SELECT a.agency_id, a.agency_type,
           c.region, c.zone_id, c.population, c.median_income
    FROM agencies a
    JOIN cities c ON c.city_id = a.city_id
""")

school_holidays = db.read("SELECT zone_id, start_date, end_date FROM school_holidays")

public_holidays = db.read("SELECT [date] FROM public_holidays")

weather_destination = db.read("""
    SELECT destination_id, [date], temperature_2m_mean, precipitation_sum
    FROM weather_destination
""")

weather_agency = db.read("""
    SELECT agency_id, [date], temperature_2m_mean, precipitation_sum
    FROM weather_agency
""")

events = db.read("SELECT destination_id, event_date, n_events FROM events")

destinations = db.read("SELECT destination_id, name, distance_km FROM destinations")

print(len(offers), "offers |", len(agencies), "agencies |", len(school_holidays), "school holiday periods")
print(len(public_holidays), "public holidays")
print(len(weather_destination), "destination weather |", len(weather_agency), "agency weather")
print(len(events), "event rows |", len(destinations), "destinations")


# In[101]:


# ---------------------------------------------------------------
# 3. Dates come back as text, convert to date
# ---------------------------------------------------------------
school_holidays["start_date"] = pd.to_datetime(school_holidays["start_date"])
school_holidays["end_date"] = pd.to_datetime(school_holidays["end_date"])
public_holidays["date"] = pd.to_datetime(public_holidays["date"])
weather_destination["date"] = pd.to_datetime(weather_destination["date"])
weather_agency["date"] = pd.to_datetime(weather_agency["date"])
events["event_date"] = pd.to_datetime(events["event_date"])

public_holidays.head()


# In[102]:


# ---------------------------------------------------------------
# 4. The list of departure weeks, identified by their Monday
# ---------------------------------------------------------------
weeks = pd.DataFrame({"departure_week": pd.date_range(START, END, freq="W-MON")})

print(len(weeks), "weeks")
weeks.head()


# In[103]:


# ---------------------------------------------------------------
# 5a. Prepare the population-weighted income.
#     Numbers from SQL Server can come back as Decimal, convert to float.
# ---------------------------------------------------------------
agencies[["population", "median_income"]] = agencies[["population", "median_income"]].astype(float)

agencies["income_x_population"] = agencies["median_income"] * agencies["population"]

agencies.head()


# In[104]:


# ---------------------------------------------------------------
# 5b. One row per selling point: 12 physical regions and the website.
#     The grid is crossed with regions, not with agencies.
#     Population is summed over the cities of the region; median income
#     is averaged, weighted by population. The website has no population
#     and no income (NaN), it gets its own factor in step 12a.
# ---------------------------------------------------------------
sales_points = (
    agencies.groupby(["region", "zone_id", "agency_type"])[["population", "income_x_population"]]
    .sum(min_count=1)
    .reset_index()
)

sales_points["median_income"] = (
    sales_points["income_x_population"] / sales_points["population"]
).round(0)

sales_points = sales_points.drop(columns="income_x_population")

print(len(sales_points), "selling points")
sales_points


# In[105]:


# ---------------------------------------------------------------
# 5c. The website sells to all of France. It gets the average
#     population of the 12 physical regions (so it is not an extreme
#     value) and the national income, weighted by population.
# ---------------------------------------------------------------
is_web = sales_points["agency_type"] == "web"
is_physical = sales_points["agency_type"] == "physique"

sales_points.loc[is_web, "population"] = sales_points.loc[is_physical, "population"].mean().round(0)

sales_points.loc[is_web, "median_income"] = round(
    agencies["income_x_population"].sum() / agencies["population"].sum(), 0
)

print(sales_points.isna().sum().sum(), "missing values")
sales_points


# In[106]:


# ---------------------------------------------------------------
# 6. Cross join: an offer can be sold any week, from any selling point.
#    Each row will later receive its own number of reservations.
# ---------------------------------------------------------------
grid = offers.merge(weeks, how="cross").merge(sales_points, how="cross")

print(len(grid), "rows")
grid.head()


# In[107]:


# ---------------------------------------------------------------
# 7. The month carries the seasonality
# ---------------------------------------------------------------
grid["departure_month"] = grid["departure_week"].dt.month

grid.head()


# In[108]:


# ---------------------------------------------------------------
# 8a. Join on the zone only: pandas cannot test a date range inside a
#     merge, so we join wide and filter right after.
# ---------------------------------------------------------------
check = grid[["zone_id", "departure_week"]].drop_duplicates().merge(
    school_holidays, on="zone_id"
)

print(len(check), "combinations to test")
check.head()


# In[109]:


# ---------------------------------------------------------------
# 8b. A week counts as holiday if it overlaps a holiday period of its
#     zone, not only if its Monday falls inside. French school_holidays start
#     on a Saturday, so a week can be partly off.
# ---------------------------------------------------------------
check["week_end"] = check["departure_week"] + pd.Timedelta(days=6)

inside = check[
    (check["departure_week"] <= check["end_date"])
    & (check["week_end"] >= check["start_date"])
]

holiday_weeks = inside[["zone_id", "departure_week"]].drop_duplicates()
holiday_weeks["school_holiday"] = 1

print(len(holiday_weeks), "holiday weeks per zone")
holiday_weeks.head()


# In[110]:


# ---------------------------------------------------------------
# 8c. Flag the grid: 1 for a holiday week in that zone, 0 otherwise
# ---------------------------------------------------------------
grid = grid.merge(holiday_weeks, on=["zone_id", "departure_week"], how="left")
grid["school_holiday"] = grid["school_holiday"].fillna(0).astype(int)

print(grid["school_holiday"].mean().round(3), "share of holiday weeks")
grid.head()


# In[111]:


# ---------------------------------------------------------------
# 8d. The website sells to all of France: its holiday flag is the
#     share of the three zones (A, B, C) on holiday that week
#     (0, 1/3, 2/3 or 1). Zones are weighted equally.
# ---------------------------------------------------------------
national_share = holiday_weeks.groupby("departure_week")["zone_id"].nunique() / 3

grid["school_holiday"] = grid["school_holiday"].astype(float)

is_web = grid["agency_type"] == "web"
grid.loc[is_web, "school_holiday"] = (
    grid.loc[is_web, "departure_week"].map(national_share).fillna(0).values
)

grid.loc[is_web, "school_holiday"].value_counts().sort_index()


# In[112]:


# ---------------------------------------------------------------
# 9a. Attach each day to the Monday of its week
# ---------------------------------------------------------------
weather_destination["departure_week"] = weather_destination["date"] - pd.to_timedelta(
    weather_destination["date"].dt.weekday, unit="D"
)

weather_destination.head()


# In[113]:


# ---------------------------------------------------------------
# 9b. Daily rows become one row per destination and per week:
#     temperature is averaged, rain is summed over the seven days
# ---------------------------------------------------------------
weekly_destination = weather_destination.groupby(
    ["destination_id", "departure_week"]
).agg(
    destination_temperature=("temperature_2m_mean", "mean"),
    destination_precipitation=("precipitation_sum", "sum"),
).reset_index()

print(len(weekly_destination), "rows")
weekly_destination.head()


# In[114]:


# ---------------------------------------------------------------
# 9c. Attach the destination weather to the grid, on the destination
#     and the week
# ---------------------------------------------------------------
grid = grid.merge(
    weekly_destination, on=["destination_id", "departure_week"], how="left"
)

print(grid["destination_temperature"].isna().sum(), "rows without destination weather")
grid.head()


# In[115]:


# ---------------------------------------------------------------
# 10a. Attach each day to the Monday of its week
# ---------------------------------------------------------------
weather_agency["departure_week"] = weather_agency["date"] - pd.to_timedelta(
    weather_agency["date"].dt.weekday, unit="D"
)

weather_agency.head()


# In[116]:


# ---------------------------------------------------------------
# 10b. The grid works at region level, so bring the region of each agency
# ---------------------------------------------------------------
weather_agency = weather_agency.merge(
    agencies[["agency_id", "region"]], on="agency_id"
)

weather_agency.head()


# In[117]:


# ---------------------------------------------------------------
# 10c. First step: collapse the seven days of each agency into one week
# ---------------------------------------------------------------
by_agency = weather_agency.groupby(
    ["region", "agency_id", "departure_week"]
).agg(
    temperature=("temperature_2m_mean", "mean"),
    precipitation=("precipitation_sum", "sum"),
).reset_index()

print(len(by_agency), "rows")
by_agency.head()


# In[118]:


# ---------------------------------------------------------------
# 10d. Second step: average across the agencies of the same region
# ---------------------------------------------------------------
weekly_source = by_agency.groupby(["region", "departure_week"]).agg(
    source_temperature=("temperature", "mean"),
    source_precipitation=("precipitation", "mean"),
).reset_index()

print(len(weekly_source), "rows")
weekly_source.head()


# In[119]:


# ---------------------------------------------------------------
# 10e. Attach the source weather to the grid, on the region and the week
# ---------------------------------------------------------------
grid = grid.merge(weekly_source, on=["region", "departure_week"], how="left")

print(grid["source_temperature"].isna().sum(), "rows without source weather")
grid.head()


# In[120]:


# ---------------------------------------------------------------
# 11a. Attach each day to the Monday of its week
# ---------------------------------------------------------------
events["departure_week"] = events["event_date"] - pd.to_timedelta(
    events["event_date"].dt.weekday, unit="D"
)

events.head()


# In[121]:


# ---------------------------------------------------------------
# 11b. Daily counts become one total per destination and per week
# ---------------------------------------------------------------
weekly_events = events.groupby(["destination_id", "departure_week"]).agg(
    weekly_events=("n_events", "sum"),
).reset_index()

print(len(weekly_events), "rows")
weekly_events.head()


# In[122]:


# ---------------------------------------------------------------
# 11c. Attach the weekly events to the grid, on the destination and the week
# ---------------------------------------------------------------
grid = grid.merge(
    weekly_events, on=["destination_id", "departure_week"], how="left"
)

print(grid["weekly_events"].isna().sum(), "rows without events")
grid.head()


# In[123]:


# ---------------------------------------------------------------
# 12a. Type of each public holiday, from its weekday.
#      Monday or Friday: 3-day weekend. Tuesday or Thursday: likely bridge.
#      Wednesday, Saturday, Sunday: no effect (in France a holiday that
#      falls on a weekend is not carried over).
# ---------------------------------------------------------------
weekday = public_holidays["date"].dt.day_of_week
public_holidays["long_weekend"] = weekday.isin([0, 4]).astype(int)
public_holidays["bridge"] = weekday.isin([1, 3]).astype(int)
public_holidays["departure_week"] = public_holidays["date"] - pd.to_timedelta(weekday, unit="D")

print(public_holidays["long_weekend"].sum(), "long weekends |", public_holidays["bridge"].sum(), "bridges")
public_holidays


# In[124]:


# ---------------------------------------------------------------
# 12b. One row per week. A week can hold two public holidays
#      (8 May and Ascension in 2024), so we keep the max of each flag.
# ---------------------------------------------------------------
holiday_flags = public_holidays.groupby("departure_week").agg(
    long_weekend=("long_weekend", "max"),
    bridge=("bridge", "max"),
).reset_index()

print(len(holiday_flags), "weeks with a public holiday")
holiday_flags


# In[125]:


# ---------------------------------------------------------------
# 12c. Flag the grid: long weekend and bridge, 0 for weeks without
#      a public holiday
# ---------------------------------------------------------------
grid = grid.merge(holiday_flags, on="departure_week", how="left")
grid[["long_weekend", "bridge"]] = grid[["long_weekend", "bridge"]].fillna(0).astype(int)

print(grid["long_weekend"].mean().round(3), "share of long weekend weeks")
print(grid["bridge"].mean().round(3), "share of bridge weeks")
grid.head()


# In[126]:


# ---------------------------------------------------------------
# 13. Attach the destination name and its distance from France.
#     The name is needed for the seasonality of each destination.
# ---------------------------------------------------------------
grid = grid.merge(destinations, on="destination_id", how="left")

print(grid["distance_km"].isna().sum(), "rows without distance")
grid[["destination_id", "name", "distance_km"]].drop_duplicates()


# In[127]:


# ---------------------------------------------------------------
# 14a. The factors that drive demand.
#      These are the relationships the model will have to recover.
# ---------------------------------------------------------------
# average reservations per offer, selling point and week
BASE = 6

# Seasonality of each destination, January to December (mean = 1.0).
# It spreads demand across months without changing the yearly volume.
# French school holidays stay a separate effect (HOLIDAY_FACTOR).
# Profiles built from travel guides and French departure data (see doc).
DESTINATION_MONTH_FACTOR = {
    "Londres":   [0.70, 0.75, 0.85, 1.00, 1.10, 1.20, 1.25, 1.20, 1.05, 0.95, 0.85, 1.15],
    "Barcelone": [0.60, 0.65, 0.80, 1.00, 1.15, 1.30, 1.45, 1.40, 1.20, 1.00, 0.70, 0.75],
    "Madrid":    [0.75, 0.80, 1.00, 1.10, 1.20, 1.15, 1.05, 1.00, 1.15, 1.10, 0.80, 0.90],
    "Amsterdam": [0.65, 0.70, 0.85, 1.35, 1.25, 1.10, 1.20, 1.20, 1.05, 0.95, 0.75, 0.95],
    "Prague":    [0.55, 0.65, 0.80, 1.00, 1.15, 1.15, 1.30, 1.30, 1.10, 0.95, 0.80, 1.25],
    "New York":  [0.60, 0.65, 0.80, 1.00, 1.10, 1.10, 1.20, 1.15, 1.15, 1.15, 0.85, 1.25],
    "Miami":     [1.20, 1.15, 1.10, 1.05, 0.90, 0.85, 1.15, 1.15, 0.65, 0.70, 0.80, 1.30],
}

TIER_FACTOR = {"STANDARD": 1.0, "PREMIUM": 0.55, "LUXURY": 0.20}

TRAVEL_TYPE_FACTOR = {"family": 1.0, "solo": 0.6, "couple": 0.9, "group": 0.4}

# school holidays lift demand
HOLIDAY_FACTOR = 1.8

# Population: demand grows with population, but less than proportionally,
# since every region has the same number of agencies (square root of the
# ratio to the average selling point).
POPULATION_EXPONENT = 0.5

# Income: richer regions buy more upmarket offers. The ratio to the
# average income is raised to this power, per tier.
INCOME_EXPONENT = {"STANDARD": 0, "PREMIUM": 1, "LUXURY": 2}

# Public holidays lift short-haul destinations only
# (nobody flies to New York for a 3-day weekend).
SHORT_HAUL_KM = 1500
LONG_WEEKEND_FACTOR = 1.3
BRIDGE_FACTOR = 1.5

# Distance: far destinations are booked less often.
# Factor = (distance / 1000 km) ** -0.3, so Prague (about 1000 km) is 1.0.
DISTANCE_REFERENCE_KM = 1000
DISTANCE_EXPONENT = -0.3     


# In[128]:


# ---------------------------------------------------------------
# 14b. Expected demand: the base multiplied by every factor.
#      Weather and events still have no effect here: the model will
#      have to show whether they matter.
# ---------------------------------------------------------------
# Seasonality of the destination for the departure month
season_factor = [
    DESTINATION_MONTH_FACTOR[name][month - 1]
    for name, month in zip(grid["name"], grid["departure_month"])
]

# Population: square root of the ratio to the average selling point
population_factor = (grid["population"] / sales_points["population"].mean()) ** POPULATION_EXPONENT

# Income: ratio to the average income, raised to a power that depends on the tier
income_ratio = grid["median_income"] / sales_points["median_income"].mean()
income_factor = income_ratio ** grid["tier"].map(INCOME_EXPONENT)

# Public holidays: bridge or long weekend, short-haul destinations only,
# and only outside school holidays (families already off gain nothing)
short_haul = grid["distance_km"] < SHORT_HAUL_KM
outside_school = grid["school_holiday"] == 0
public_holiday_factor = np.where(
    short_haul & outside_school & (grid["bridge"] == 1), BRIDGE_FACTOR,
    np.where(short_haul & outside_school & (grid["long_weekend"] == 1), LONG_WEEKEND_FACTOR, 1.0)
)

# Distance: far destinations are booked less often
distance_factor = (grid["distance_km"] / DISTANCE_REFERENCE_KM) ** DISTANCE_EXPONENT

grid["expected_reservations"] = (
    BASE
    * np.array(season_factor)
    * grid["tier"].map(TIER_FACTOR)
    * grid["travel_type"].map(TRAVEL_TYPE_FACTOR)
    * (1 + (HOLIDAY_FACTOR - 1) * grid["school_holiday"])
    * population_factor
    * income_factor
    * public_holiday_factor
    * distance_factor
)

print(grid["expected_reservations"].isna().sum(), "missing values")
print(grid["expected_reservations"].describe().round(2))


# In[129]:


# ---------------------------------------------------------------
# 14c. Check: average expected demand per destination and month.
#      Combines every factor, so it shows the final seasonality.
# ---------------------------------------------------------------
check_season = grid.pivot_table(
    index="name", columns="departure_month",
    values="expected_reservations", aggfunc="mean",
).round(2)

check_season


# In[130]:


# ---------------------------------------------------------------
# 15a. Draw the actual count from the expected demand.
#     Poisson turns an average into a whole number, with realistic
#     variation around it.
# ---------------------------------------------------------------
grid["reservations"] = rng.poisson(grid["expected_reservations"])

print(grid["reservations"].sum(), "reservations in total")
print(grid["reservations"].describe().round(2))


# In[131]:


# ---------------------------------------------------------------
# 15b. Cap the reservations at the capacity of the offer.
#      Capacity is per weekly departure, all selling points together.
#      When the total is above it, the departure is full: we keep
#      exactly "capacity" bookings, drawn at random among all the
#      requested ones, so each selling point keeps its share.
# ---------------------------------------------------------------
demand_before_cap = grid["reservations"].sum()

totals = grid.groupby(["offer_id", "departure_week"])["reservations"].transform("sum")
over_capacity = grid[totals > grid["capacity"]]

for _, group in over_capacity.groupby(["offer_id", "departure_week"]):
    grid.loc[group.index, "reservations"] = rng.multivariate_hypergeometric(
        group["reservations"].to_numpy(), int(group["capacity"].iloc[0])
    )

print(over_capacity.groupby(["offer_id", "departure_week"]).ngroups, "full departures")


# In[132]:


# ---------------------------------------------------------------
# 15c. Check: no departure above its capacity, and share of demand
#      lost because departures were full. The demand before the cap
#      is only kept here, never saved: the model must not see it.
# ---------------------------------------------------------------
check_cap = grid.groupby(["offer_id", "departure_week"]).agg(
    total=("reservations", "sum"), capacity=("capacity", "max")
)

print((check_cap["total"] > check_cap["capacity"]).sum(), "departures above capacity")
print(round(len(check_cap[check_cap["total"] == check_cap["capacity"]]) / len(check_cap) * 100, 1), "% of departures full")
print(round((1 - grid["reservations"].sum() / demand_before_cap) * 100, 2), "% of demand lost")


# In[133]:


# ---------------------------------------------------------------
# 15d . Save the grid as the cross table: one row per combination,
#      with its number of reservations, including the zeros.
#      expected_reservations is dropped: it is the generation formula,
#      the model must never see it. name and distance_km are dropped:
#      they belong to the destinations table and come back by the join.
# ---------------------------------------------------------------
cross_table = grid.drop(columns=["expected_reservations", "name", "distance_km"])
cross_table["population"] = cross_table["population"].astype(int)

cross_table.to_csv("cross_table.csv", index=False)

db.save(cross_table, "cross_table", """
CREATE TABLE cross_table (
    row_id                    INT IDENTITY(1,1) PRIMARY KEY,
    offer_id                  INT NOT NULL FOREIGN KEY REFERENCES offers(offer_id),
    destination_id            INT NOT NULL,
    tier                      NVARCHAR(10) NOT NULL,
    capacity                  INT NOT NULL,
    travel_type               NVARCHAR(20) NOT NULL,
    departure_week            DATE NOT NULL,
    region                    NVARCHAR(60) NOT NULL,
    zone_id                   INT NOT NULL,
    agency_type               NVARCHAR(10) NOT NULL,
    population                INT NOT NULL,
    median_income             DECIMAL(10,2) NOT NULL,
    departure_month           INT NOT NULL,
    school_holiday            DECIMAL(5,4) NOT NULL,
    destination_temperature   DECIMAL(5,2),
    destination_precipitation DECIMAL(6,2),
    source_temperature        DECIMAL(5,2),
    source_precipitation      DECIMAL(6,2),
    weekly_events             INT,
    long_weekend              INT NOT NULL,
    bridge                    INT NOT NULL,
    reservations              INT NOT NULL
)
""")


# In[134]:


# ---------------------------------------------------------------
# 16. Repeat each row as many times as the number of reservations drawn
# ---------------------------------------------------------------
reservations = grid.loc[
    grid.index.repeat(grid["reservations"])
].reset_index(drop=True)

print(len(reservations), "reservations")
reservations.head()


# In[135]:


# ---------------------------------------------------------------
# 17. Each reservation gets one agency, drawn among those of its region
#     and of the same type, so a web sale never lands on a physical branch
# ---------------------------------------------------------------
agencies_by_point = agencies.groupby(["region", "agency_type"])["agency_id"].apply(list).to_dict()

reservations["agency_id"] = [
    rng.choice(agencies_by_point[(region, agency_type)])
    for region, agency_type in zip(reservations["region"], reservations["agency_type"])
]

print(reservations["agency_id"].nunique(), "agencies used")
reservations[["offer_id", "region", "agency_type", "agency_id"]].head()


# In[136]:


# ---------------------------------------------------------------
# 18. Each reservation is made before the departure.
#     The lead time is drawn in weeks, most bookings falling one to
#     three months ahead.
# ---------------------------------------------------------------
lead_weeks = rng.integers(1, 27, size=len(reservations))

reservations["booking_date"] = reservations["departure_week"] - pd.to_timedelta(
    lead_weeks * 7, unit="D"
)

reservations[["departure_week", "booking_date"]].head()


# In[137]:


# ---------------------------------------------------------------
# 19. The channel comes from the type of selling point
# ---------------------------------------------------------------
reservations["channel"] = np.where(
    reservations["agency_type"] == "web", "en_ligne", "agence"
)

print(reservations["channel"].value_counts())


# In[138]:


# ---------------------------------------------------------------
# 20a. Reference price per destination, before the tier coefficient.
#      Keyed on the name, not on the id, which depends on insertion order.
# ---------------------------------------------------------------
BASE_PRICE = {
    "Londres": 320, "Barcelone": 290, "Madrid": 300, "Amsterdam": 310,
    "Prague": 270, "New York": 850, "Miami": 790,
}

TIER_PRICE = {"STANDARD": 1.0, "PREMIUM": 1.8, "LUXURY": 3.5}


# In[139]:


# ---------------------------------------------------------------
# 20b. Price paid: base price of the destination, times the tier
#      coefficient, plus a small variation so that two reservations
#      on the same offer are not always at the same price.
# ---------------------------------------------------------------
variation = rng.normal(1.0, 0.05, size=len(reservations))

reservations["price_paid"] = (
    reservations["name"].map(BASE_PRICE)
    * reservations["tier"].map(TIER_PRICE)
    * variation
).round(2)

print(reservations["price_paid"].describe().round(2))


# In[140]:


# ---------------------------------------------------------------
# 21. Keep only the columns that exist in the reservations table.
#     Everything else was only needed to build the demand.
# ---------------------------------------------------------------
reservations = reservations.rename(columns={"departure_week": "departure_date"})

reservations = reservations[[
    "offer_id", "agency_id", "departure_date", "booking_date",
    "channel", "price_paid",
]]

print(len(reservations), "reservations")
reservations.head()


# In[141]:


# ---------------------------------------------------------------
# 22. Checks: no missing value, no booking after the departure,
#     no negative price
# ---------------------------------------------------------------
print(reservations.isna().sum())
print((reservations["booking_date"] > reservations["departure_date"]).sum(),
      "reservations after departure")
print((reservations["price_paid"] <= 0).sum(), "negative or zero prices")


# In[142]:


# ---------------------------------------------------------------
# 23. Save to CSV for a quick look, and to SQL Server as the real
#     storage. reservation_id is generated by SQL Server.
# ---------------------------------------------------------------
reservations.to_csv("reservations.csv", index=False)

db.save(reservations, "reservations", """
CREATE TABLE reservations (
    reservation_id INT IDENTITY(1,1) PRIMARY KEY,
    offer_id       INT  NOT NULL FOREIGN KEY REFERENCES offers(offer_id),
    agency_id      INT  NOT NULL FOREIGN KEY REFERENCES agencies(agency_id),
    departure_date DATE NOT NULL,
    booking_date   DATE NOT NULL,
    channel        NVARCHAR(10)  NOT NULL,
    price_paid     DECIMAL(10,2) NOT NULL
)
""")


# In[143]:


# ---------------------------------------------------------------
# 24. Close the connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connection closed")

