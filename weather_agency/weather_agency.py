#!/usr/bin/env python
# coding: utf-8

# In[6]:


# 1. Imports
import pandas as pd
import requests
import time

import sys
sys.path.append("../sqlServer")
from db_sql_class import OrionDB

# Period of the weather history
START = "2024-01-01"
END = "2026-11-15"


# In[7]:


# ---------------------------------------------------------------
# 2. Read the agencies with the coordinates of their city
#    Coordinates now live in cities: each agency reaches them
#    through its city_id.
# ---------------------------------------------------------------
db = OrionDB()
agencies = db.read("""
SELECT a.agency_id, c.name AS city, c.latitude, c.longitude
FROM agencies a
JOIN cities c ON c.city_id = a.city_id
""")

print(len(agencies), "agencies")
agencies.head()


# In[8]:


# ---------------------------------------------------------------
# 3. Call the Open-Meteo archive API for one location
# ---------------------------------------------------------------
def get_weather(latitude, longitude):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START,
        "end_date": END,
        "daily": "temperature_2m_mean,precipitation_sum",
        "timezone": "UTC",
    }
    daily = requests.get(url, params=params, timeout=60).json()["daily"]

    return pd.DataFrame({
        "date": daily["time"],
        "temperature_2m_mean": daily["temperature_2m_mean"],
        "precipitation_sum": daily["precipitation_sum"],
    })


# In[9]:


# Test on one agency before running the full loop
get_weather(48.8566, 2.3522).head()


# In[10]:


# ---------------------------------------------------------------
# 4. One call per agency, with a pause to stay within the API limits
# ---------------------------------------------------------------
parts = []

for row in agencies.itertuples():
    data = get_weather(row.latitude, row.longitude)
    data["agency_id"] = row.agency_id
    parts.append(data)
    print(row.city, "ok")
    time.sleep(1)

weather_agency = pd.concat(parts, ignore_index=True)
weather_agency = weather_agency[["agency_id", "date",
                                 "temperature_2m_mean", "precipitation_sum"]]

print(len(weather_agency), "lignes")
weather_agency.head()


# In[11]:


# Checks: no missing value, same number of days for every agency,
# and no duplicate on the key
print(weather_agency.isna().sum())
print(weather_agency.groupby("agency_id")["date"].count().describe())
print(weather_agency.duplicated(["agency_id", "date"]).sum(), "doublons")


# In[12]:


# ---------------------------------------------------------------
# 5. Save to CSV for a quick look, and to SQL Server as the real storage
# ---------------------------------------------------------------
weather_agency.to_csv("weather_agency.csv", index=False)

db.save(weather_agency, "weather_agency", """
CREATE TABLE weather_agency (
    agency_id           INT  NOT NULL FOREIGN KEY REFERENCES agencies(agency_id),
    [date]              DATE NOT NULL,
    temperature_2m_mean DECIMAL(5,2),
    precipitation_sum   DECIMAL(6,2),
    PRIMARY KEY (agency_id, [date])
)
""")


# In[13]:


# ---------------------------------------------------------------
# Close the connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connection closed")

