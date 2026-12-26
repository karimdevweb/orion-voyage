#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Imports
import pandas as pd
import requests
import time

import sys
sys.path.append("../sqlServer")
from db_sql_class import OrionDB

# Period of the weather history
START = "2024-01-01"
END = "2026-11-15"


# In[2]:


# The cities come from the destinations table, so the weather always matches
# the destinations actually loaded in the database.
db = OrionDB()

destinations = db.read("""
    SELECT destination_id, name, latitude, longitude
    FROM destinations
""")

print(len(destinations), "agences")
destinations.head()


# In[3]:


# Call the Open-Meteo archive API for one location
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


# In[4]:


# Test on one agency before running the full loop
get_weather(48.8566, 2.3522).head()


# In[5]:


# One call per destination, with a pause to stay within the API limits
parts = []

for row in destinations.itertuples():
    data = get_weather(row.latitude, row.longitude)
    data["destination_id"] = row.destination_id
    parts.append(data)
    print(row.name, "ok")
    time.sleep(1)

weather_destination = pd.concat(parts, ignore_index=True)
weather_destination = weather_destination[["destination_id", "date",
                                           "temperature_2m_mean", "precipitation_sum"]]

print(len(weather_destination), "lignes")
weather_destination.head()


# In[6]:


# Checks: no missing value, same number of days for every agency,
# and no duplicate on the key
print(weather_destination.isna().sum())
print(weather_destination.groupby("destination_id")["date"].count().describe())
print(weather_destination.duplicated(["destination_id", "date"]).sum(), "doublons")


# In[7]:


# Save to CSV for a quick look, and to SQL Server as the real storage
weather_destination.to_csv("weather_destination.csv", index=False)

db.save(weather_destination, "weather_destination", """
CREATE TABLE weather_destination (
    destination_id      INT  NOT NULL FOREIGN KEY REFERENCES destinations(destination_id),
    [date]              DATE NOT NULL,
    temperature_2m_mean DECIMAL(5,2),
    precipitation_sum   DECIMAL(6,2),
    PRIMARY KEY (destination_id, [date])
)
""")


# In[8]:


# ---------------------------------------------------------------
# Close the connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connexion fermee")

