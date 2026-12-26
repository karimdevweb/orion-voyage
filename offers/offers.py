#!/usr/bin/env python
# coding: utf-8

# In[13]:


# ---------------------------------------------------------------
# 1. Import libraries and open the database connection
# ---------------------------------------------------------------
import sys
import numpy as np
import pandas as pd

sys.path.append("../sqlServer")
from db_sql_class import OrionDB

db = OrionDB()
print("connection opened")


# In[14]:


# ---------------------------------------------------------------
# 2. Read destinations and travel types from the database
#    The ids come from the database, not from a counter.
# ---------------------------------------------------------------
destinations = db.read("SELECT destination_id, name FROM destinations")
travel_types = db.read("SELECT travel_type_id, label FROM travel_types")

print(len(destinations), "destinations |", len(travel_types), "travel types")


# In[15]:


# ---------------------------------------------------------------
# 3. Settings
#    Fixed seed so the generated capacities are the same on every run.
#    A luxury offer has fewer seats than a standard one, and group
#    travel fewer than family travel.
# ---------------------------------------------------------------
rng = np.random.default_rng(42)

TIERS = {"STANDARD": 1.0, "PREMIUM": 0.5, "LUXURY": 0.2}
TYPE_FACTOR = {"family": 1.0, "solo": 0.6, "couple": 0.9, "group": 0.4}

# Capacity = seats per weekly departure, all selling points together.
# The random base is scaled so that about 5% of offer-weeks are full:
# capacity is sized for high season, sold-out departures stay rare
# (factor taken from the 95th percentile of demand / capacity, see doc).
CAPACITY_SCALE = 1.7

print(f"Capacity scale: {CAPACITY_SCALE}")


# In[16]:


# ---------------------------------------------------------------
# 4. Build one offer per destination, travel type and tier.
#    Capacity depends on the tier and the travel type, on a random
#    base between 80 and 220 seats, scaled by CAPACITY_SCALE.
# ---------------------------------------------------------------
def build_offers(destinations, travel_types):
    rows = []

    for dest in destinations.itertuples():
        for travel_type in travel_types.itertuples():
            for tier, tier_factor in TIERS.items():
                capacity = round(rng.integers(80, 220)
                                 * CAPACITY_SCALE
                                 * tier_factor
                                 * TYPE_FACTOR[travel_type.label])

                rows.append({
                    "destination_id": dest.destination_id,
                    "travel_type_id": travel_type.travel_type_id,
                    "tier": tier,
                    "capacity": max(5, capacity),
                })

    return pd.DataFrame(rows)


offers = build_offers(destinations, travel_types)

print(len(offers), "offers")
offers.head()


# In[17]:


# ---------------------------------------------------------------
# 5. Save to CSV and SQL Server
#    This table points to destinations and travel_types, so both must
#    already exist in the database before it is created.
# ---------------------------------------------------------------
offers.to_csv("offers.csv", index=False)

db.save(offers, "offers", """
CREATE TABLE offers (
    offer_id       INT IDENTITY(1,1) PRIMARY KEY,
    destination_id INT NOT NULL FOREIGN KEY REFERENCES destinations(destination_id),
    travel_type_id INT NOT NULL FOREIGN KEY REFERENCES travel_types(travel_type_id),
    tier           NVARCHAR(10) NOT NULL,
    capacity       INT NOT NULL
)
""")


# In[18]:


# ---------------------------------------------------------------
# 6. Close the database connection
# ---------------------------------------------------------------
db.close()
print("connection closed")

