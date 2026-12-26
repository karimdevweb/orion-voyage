#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ---------------------------------------------------------------
# 1. Imports
#    The cities are already built in the cities table: this notebook
#    only creates one agency per city.
# ---------------------------------------------------------------
import sys

import pandas as pd

sys.path.append("../sqlServer")
from db_sql_class import OrionDB





# In[2]:


# ---------------------------------------------------------------
# 2. Read the cities
#    All database reads of this notebook are grouped here.
# ---------------------------------------------------------------
db = OrionDB()
cities = db.read("SELECT city_id, name FROM cities")

print(len(cities), "cities")
cities.tail(3)


# In[3]:


# ---------------------------------------------------------------
# 3. One agency per city
#    The ONLINE row is the website: type "web", name "ORION Online".
#    Every other city gets a physical agency named after it.
# ---------------------------------------------------------------
agencies = cities.copy()

is_online = agencies["name"] == "ONLINE"
agencies["agency_type"] = "physique"
agencies.loc[is_online, "agency_type"] = "web"

agencies["agency_name"] = "ORION " + agencies["name"]
agencies.loc[is_online, "agency_name"] = "ORION Online"

agencies = agencies[["agency_name", "agency_type", "city_id"]]

print(agencies["agency_type"].value_counts())
agencies.tail(3)


# In[4]:


# ---------------------------------------------------------------
# 4. Save the agencies table
#    weather_agency and reservations still reference the V1 agencies
#    table: they are dropped first (both are rebuilt later in the V2
#    chain), otherwise SQL Server refuses to drop agencies.
# ---------------------------------------------------------------
for table in ["reservations", "weather_agency"]:
    db.execute(f"IF OBJECT_ID('{table}') IS NOT NULL DROP TABLE {table}")

agencies.to_csv("agencies.csv", index=False)

db.save(agencies, "agencies", """
CREATE TABLE agencies (
    agency_id    INT IDENTITY(1,1) PRIMARY KEY,
    agency_name  NVARCHAR(100) NOT NULL,
    agency_type  NVARCHAR(10)  NOT NULL,
    city_id      INT           NOT NULL FOREIGN KEY REFERENCES cities(city_id)
)
""")

print(db.read("SELECT COUNT(*) AS rows FROM agencies"))


# In[ ]:


# ---------------------------------------------------------------
# 5. Close the connection
# ---------------------------------------------------------------
db.close()
print("connection closed")

