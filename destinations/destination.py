#!/usr/bin/env python
# coding: utf-8

# In[3]:


# ---------------------------------------------------------------
# 1. Import libraries
# ---------------------------------------------------------------
import sys
import pandas as pd
import numpy as np

# Shared helper to write into SQL Server
sys.path.append("../sqlServer")
from db_sql_class import OrionDB


# In[4]:


# ---------------------------------------------------------------
# 2. Destinations
#    Only 7 destinations in the pilot, so we write them by hand.
#    Coordinates are needed to call Open-Meteo for each destination.
# ---------------------------------------------------------------
destinations = pd.DataFrame([
    [ "Londres",   "Royaume-Uni", 51.5074,  -0.1278],
    ["Barcelone", "Espagne",     41.3851,   2.1734],
    ["Madrid",    "Espagne",     40.4168,  -3.7038],
    [ "Amsterdam", "Pays-Bas",    52.3676,   4.9041],
    [ "Prague",    "Tchéquie",    50.0755,  14.4378],
    [ "New York",  "États-Unis",  40.7128, -74.0060],
    [ "Miami",     "États-Unis",  25.7617, -80.1918],
], columns=["name", "country", "latitude", "longitude"])

destinations


# In[5]:


# ---------------------------------------------------------------
# 3. Distance from France
#    Distance from the centre of France (same point as the ONLINE
#    agency) to each destination, great-circle formula (haversine), in km.
# ---------------------------------------------------------------

FRANCE_CENTER = (46.6034, 1.8883)
EARTH_RADIUS_KM = 6371

def distance_km(lat, lon):
    lat1, lon1, lat2, lon2 = map(np.radians, [FRANCE_CENTER[0], FRANCE_CENTER[1], lat, lon])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

destinations["distance_km"] = distance_km(
    destinations["latitude"], destinations["longitude"]
).round().astype(int)

destinations


# In[6]:


# ---------------------------------------------------------------
# 4. Save to SQL Server
#    The table is created explicitly so types and the primary key are defined.
# ---------------------------------------------------------------
db = OrionDB()

db.save(destinations, "destinations", """
CREATE TABLE destinations (
    destination_id INT IDENTITY(1,1) PRIMARY KEY,
    name           NVARCHAR(60) NOT NULL,
    country        NVARCHAR(60) NOT NULL,
    latitude       DECIMAL(9,6) NOT NULL,
    longitude      DECIMAL(9,6) NOT NULL,
    distance_km    INT          NOT NULL
)
""")


# In[7]:


# ---------------------------------------------------------------
# 5. Close the database connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connexion fermee")

