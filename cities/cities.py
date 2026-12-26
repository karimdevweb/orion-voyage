#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ---------------------------------------------------------------
# 1. Imports
#    requests : calls to the public APIs (education directory,
#               API Geo, INSEE Melodi)
#    OrionDB  : connection to the local SQL Server database
# ---------------------------------------------------------------
import sys

import pandas as pd
import requests

sys.path.append("../sqlServer")
from db_sql_class import OrionDB


# In[2]:


# ---------------------------------------------------------------
# 2. Settings
#    EXPORT        : full export of the education directory
#                    (/records is capped at 10000 rows)
#    TARGET_CITIES : number of agencies in the pilot
#    RANDOM_STATE  : fixed seed, so the same cities are drawn each time
#    EXCLUDED      : regions without a standard A/B/C school zone
# ---------------------------------------------------------------
EXPORT = (
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/"
    "datasets/fr-en-annuaire-education/exports/json"
)
TARGET_CITIES = 120
RANDOM_STATE = 42

EXCLUDED = [
    "Corse",
    "Guadeloupe",
    "Martinique",
    "Guyane",
    "La Réunion",
    "Mayotte",
    "TOM et Collectivités territoriales",
]


# In[7]:


# ---------------------------------------------------------------
# 3. All French communes with their population, in a single call
#    API Geo of the French state, no key. Paris, Lyon and Marseille
#    come as single communes (their districts are a separate type).
# ---------------------------------------------------------------
GEO_COMMUNES = "https://geo.api.gouv.fr/communes"

response = requests.get(
    GEO_COMMUNES,
    params={"fields": "code,nom,population,codeRegion,region,centre"},
    timeout=120,
)
response.raise_for_status()
communes = pd.json_normalize(response.json())

print(len(communes), "communes")
communes.sort_values("population", ascending=False).head(10)


# In[9]:


# ---------------------------------------------------------------
# 4. Keep the 10 largest cities of each region
#    Corsica (94) and overseas regions (01 to 06) have no A/B/C
#    school zone. Filtering on the region code avoids accent issues
#    with the names.
# ---------------------------------------------------------------
# The 12 regions of mainland France with an A/B/C school zone
# (Corsica and all overseas territories are left out).
# An explicit list of what we keep is safer than a list of exclusions.
METRO_REGION_CODES = ["11", "24", "27", "28", "32", "44",
                      "52", "53", "75", "76", "84", "93"]
CITIES_PER_REGION = 10

metro = communes[communes["codeRegion"].astype(str).isin(METRO_REGION_CODES)]

cities = (
    metro.sort_values("population", ascending=False)
    .groupby("codeRegion")
    .head(CITIES_PER_REGION)
    .reset_index(drop=True)
)

print(len(cities), "cities in", cities["codeRegion"].nunique(), "regions")
cities.groupby("region.nom")["population"].agg(["count", "min", "max"])


# In[10]:


# ---------------------------------------------------------------
# 5. Tidy the columns
#    API Geo gives the centre as [longitude, latitude].
#    Names in English, like the rest of the database.
# ---------------------------------------------------------------
cities["longitude"] = cities["centre.coordinates"].str[0]
cities["latitude"] = cities["centre.coordinates"].str[1]

cities = cities.rename(columns={
    "code": "city_code",
    "nom": "name",
    "region.nom": "region",
    "codeRegion": "region_code",
})
cities["population"] = cities["population"].astype(int)

cities = cities[["city_code", "name", "region_code", "region",
                 "latitude", "longitude", "population"]]
cities.head()


# In[12]:


# ---------------------------------------------------------------
# 6. School zone of each academy, from the official school calendar
#    Same logic as get_zones in the agencies notebook: year 2025-2026,
#    "Zone A" becomes "A", only the A/B/C zones are kept.
# ---------------------------------------------------------------
CALENDAR = (
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/"
    "datasets/fr-en-calendrier-scolaire/exports/json"
)

response = requests.get(
    CALENDAR,
    params={"select": "location,zones", "where": 'annee_scolaire="2025-2026"'},
    timeout=120,
)
response.raise_for_status()

academy_zone = pd.DataFrame(response.json()).drop_duplicates()
academy_zone["zone"] = academy_zone["zones"].str.replace("Zone ", "", regex=False)
academy_zone = academy_zone[academy_zone["zone"].isin(["A", "B", "C"])]
academy_zone = academy_zone.rename(columns={"location": "academy"})[["academy", "zone"]]

print(len(academy_zone), "academies")
academy_zone


# In[13]:


# ---------------------------------------------------------------
# 7. School zone of each region
#    The directory links each academy to its region code. A region
#    must have one zone only, otherwise its cities would be ambiguous.
# ---------------------------------------------------------------
response = requests.get(
    EXPORT,
    params={"select": "code_region,libelle_academie"},
    timeout=300,
)
response.raise_for_status()

region_academy = (
    pd.DataFrame(response.json())
    .drop_duplicates()
    .rename(columns={"code_region": "region_code", "libelle_academie": "academy"})
)

region_zone = region_academy.merge(academy_zone, on="academy")

zones_per_region = region_zone.groupby("region_code")["zone"].nunique()
print("regions with several zones:", (zones_per_region > 1).sum())

region_zone = region_zone[["region_code", "zone"]].drop_duplicates()
region_zone


# In[14]:


# ---------------------------------------------------------------
# 8. Give each city its school zone
#    region -> zone letter, then letter -> zone_id from the zones
#    table, so that cities gets a real foreign key.
# ---------------------------------------------------------------
db = OrionDB()
zones = db.read("SELECT zone_id, label FROM zones")

cities = cities.merge(region_zone, on="region_code")
cities = cities.merge(zones, left_on="zone", right_on="label")
cities = cities.drop(columns=["zone", "label"])

print(len(cities), "cities, without zone:", cities["zone_id"].isna().sum())
cities.head()


# In[18]:


# ---------------------------------------------------------------
# 9. Median income of a commune, from the INSEE Melodi API
#    Dataset DS_FILOSOFI_CC, indicator MED_SL: median standard of
#    living, in euros per year (Filosofi 2023). No key needed.
#    Returns None when no value is published for the commune.
# ---------------------------------------------------------------
MELODI_FILOSOFI = "https://api.insee.fr/melodi/data/DS_FILOSOFI_CC"


def get_median_income(code):
    response = requests.get(
        MELODI_FILOSOFI,
        params={"GEO": f"COM-{code}", "FILOSOFI_MEASURE": "MED_SL"},
        timeout=60,
    )
    if response.status_code != 200:
        return None
    for observation in response.json().get("observations", []):
        value = observation["measures"]["OBS_VALUE_NIVEAU"].get("value")
        if value is not None:
            return value
    return None


# In[19]:


# ---------------------------------------------------------------
# 10. Fetch the median income of the 120 cities and check it
# ---------------------------------------------------------------
cities["median_income"] = cities["city_code"].apply(get_median_income)

print("cities without income:", cities["median_income"].isna().sum())
cities.sort_values("median_income", ascending=False)[["name", "region", "median_income"]]


# In[20]:


# ---------------------------------------------------------------
# 11. Add the ONLINE row for the website agency
#     Not a real city: same zone (C) and coordinates (centre of
#     France) as in V1. Population and income stay empty: inventing
#     a figure would be wrong, and they are not link columns.
# ---------------------------------------------------------------
online = pd.DataFrame([{
    "city_code": "00000",
    "name": "ONLINE",
    "region_code": "00",
    "region": "ONLINE",
    "latitude": 46.6034,
    "longitude": 1.8883,
    "population": None,
    "median_income": None,
    "zone_id": zones.loc[zones["label"] == "C", "zone_id"].iloc[0],
}])

cities = pd.concat([cities, online], ignore_index=True)

print(len(cities), "lignes")
cities.tail(3)


# In[21]:


# ---------------------------------------------------------------
# 12. Save the cities table
#     Empty values become real SQL NULLs (pandas NaN is refused).
#     city_code is unique: a commune cannot appear twice.
#     population and median_income may be NULL for the ONLINE row only.
# ---------------------------------------------------------------
cities = cities.astype(object).where(cities.notna(), None)
cities.to_csv("cities.csv", index=False)

db.save(cities, "cities", """
CREATE TABLE cities (
    city_id        INT IDENTITY(1,1) PRIMARY KEY,
    city_code      NVARCHAR(5)   NOT NULL UNIQUE,
    name           NVARCHAR(100) NOT NULL,
    region_code    NVARCHAR(2)   NOT NULL,
    region         NVARCHAR(60)  NOT NULL,
    zone_id        INT           NOT NULL FOREIGN KEY REFERENCES zones(zone_id),
    latitude       DECIMAL(9,6)  NOT NULL,
    longitude      DECIMAL(9,6)  NOT NULL,
    population     INT           NULL,
    median_income  DECIMAL(10,2) NULL
)
""")

print(db.read("SELECT COUNT(*) AS rows FROM cities"))


# In[22]:


# ---------------------------------------------------------------
# 13. Close the connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connection closed")

