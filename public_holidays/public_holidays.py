#!/usr/bin/env python
# coding: utf-8

# In[14]:


# ---------------------------------------------------------------
# 1. Imports
#    requests : call to the public holidays API (Nager)
#    OrionDB  : connection to the local SQL Server database
# ---------------------------------------------------------------
import sys

import pandas as pd
import requests

sys.path.append("../sqlServer")
from db_sql_class import OrionDB


# In[16]:


# ---------------------------------------------------------------
# 2. Settings
#    Official French state API: metropolitan public holidays, 20 years
#    back and 5 years ahead, in a single call. No key needed.
#    (The Nager v4 API refuses years before 2025.)
#    Same period as the weather tables, so all sources stay aligned.
# ---------------------------------------------------------------
db = OrionDB()
HOLIDAYS_API = "https://calendrier.api.gouv.fr/jours-feries/metropole.json"

START = "2024-01-01"
END = "2026-11-15"


# In[12]:


# ---------------------------------------------------------------
# 3. Fetch public holidays from the official API
#    The API returns a dict {date: name}, converted to a table.
# ---------------------------------------------------------------
response = requests.get(HOLIDAYS_API, timeout=30)
response.raise_for_status()

public_holidays = pd.DataFrame(
    list(response.json().items()), columns=["date", "name"]
)
public_holidays["date"] = pd.to_datetime(public_holidays["date"])

print(f"Public holidays fetched: {len(public_holidays)}")
print(f"From {public_holidays['date'].min().date()} to {public_holidays['date'].max().date()}")
public_holidays.head()


# In[13]:


# ---------------------------------------------------------------
# 4. Keep only the project period (same as the weather tables)
# ---------------------------------------------------------------
public_holidays = public_holidays[
    public_holidays["date"].between(START, END)
].sort_values("date").reset_index(drop=True)

print(f"Public holidays kept: {len(public_holidays)}")
public_holidays


# In[17]:


# ---------------------------------------------------------------
# 5. Save to CSV and SQL Server
# ---------------------------------------------------------------
public_holidays.to_csv("public_holidays.csv", index=False)

db.save(public_holidays, "public_holidays", """
CREATE TABLE public_holidays (
    public_holiday_id  INT IDENTITY(1,1) PRIMARY KEY,
    date               DATE          NOT NULL UNIQUE,
    name               NVARCHAR(40)  NOT NULL
)
""")


# In[18]:


# ---------------------------------------------------------------
# 6. Close the database connection
# ---------------------------------------------------------------
db.close()
print("connection closed")

