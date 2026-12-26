#!/usr/bin/env python
# coding: utf-8

# In[8]:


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


# In[9]:


# ---------------------------------------------------------------
# 2. Settings
#    Same period as the weather tables.
#    Fixed seed so the generated events are the same on every run.
# ---------------------------------------------------------------
START = "2024-01-01"
END = "2026-11-15"

rng = np.random.default_rng(42)

# Average number of ticketed events per day, by destination.
# Bigger cities host more events.
BASE_PER_DAY = {
    "New York": 20, "Londres": 17, "Madrid": 11, "Barcelone": 10,
    "Amsterdam": 8, "Miami": 8, "Prague": 6,
}

# Festivals cluster in summer, December has end of year shows.
MONTH_FACTOR = {
    1: 0.8, 2: 0.8, 3: 0.9, 4: 1.0, 5: 1.1, 6: 1.3,
    7: 1.4, 8: 1.3, 9: 1.1, 10: 1.0, 11: 0.9, 12: 1.2,
}

# Monday is 0, Sunday is 6. Weekends carry more shows.
WEEKDAY_FACTOR = {0: 0.7, 1: 0.8, 2: 0.9, 3: 1.0, 4: 1.4, 5: 1.5, 6: 1.1}

print(f"Period: {START} to {END}")


# In[10]:


# ---------------------------------------------------------------
# 3. Read destinations from the database
# ---------------------------------------------------------------
destinations = db.read("SELECT destination_id, name FROM destinations")
destinations


# In[11]:


# ---------------------------------------------------------------
# 4. Build the list of days
# ---------------------------------------------------------------
days = pd.DataFrame({"event_date": pd.date_range(START, END, freq="D")})

print(len(days), "days")
days.head()


# In[12]:


# ---------------------------------------------------------------
# 5. Cross join: every destination combined with every day
# ---------------------------------------------------------------
grid = destinations.merge(days, how="cross")

print(len(grid), "rows")
grid.head()


# In[13]:


# ---------------------------------------------------------------
# 6. Expected number of events for this city on this day
# ---------------------------------------------------------------
grid["expected_events"] = (
    grid["name"].map(BASE_PER_DAY)
    * grid["event_date"].dt.month.map(MONTH_FACTOR)
    * grid["event_date"].dt.weekday.map(WEEKDAY_FACTOR)
)

grid.head()


# In[14]:


# ---------------------------------------------------------------
# 7. Draw the actual count from the expected number of events
# ---------------------------------------------------------------
grid["n_events"] = rng.poisson(grid["expected_events"])

print(grid["n_events"].sum(), "events in total")
grid.head()


# In[15]:


# ---------------------------------------------------------------
# 8. Keep only the columns of the events table
#    name and expected_events were only needed to build the counts.
# ---------------------------------------------------------------
events = grid[["destination_id", "event_date", "n_events"]]
events.head()


# In[16]:


# ---------------------------------------------------------------
# 9. Save to SQL Server
#    One row per destination and per day, with the number of events.
#    This is an aggregate of what Ticketmaster returns, kept simple
#    for the pilot. The pair destination and date is unique.
# ---------------------------------------------------------------
db.save(events, "events", """
CREATE TABLE events (
    event_id       INT IDENTITY(1,1) PRIMARY KEY,
    destination_id INT  NOT NULL FOREIGN KEY REFERENCES destinations(destination_id),
    event_date     DATE NOT NULL,
    n_events       INT  NOT NULL,
    CONSTRAINT uq_events UNIQUE (destination_id, event_date)
)
""")


# In[17]:


# ---------------------------------------------------------------
# 10. Close the database connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connection closed")

