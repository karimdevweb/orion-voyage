#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Imports
import sys
import pandas as pd

sys.path.append("../sqlServer")
from db_sql_class import OrionDB


# In[2]:


# Three holiday zones in metropolitan France.
# Shared reference table, so agencies and holidays are linked by id
# instead of by the letter A, B or C.
zones = pd.DataFrame({"label": ["A", "B", "C"]})
zones


# In[3]:


db = OrionDB()

db.save(zones, "zones", """
CREATE TABLE zones (
    zone_id INT IDENTITY(1,1) PRIMARY KEY,
    label   CHAR(1) NOT NULL UNIQUE
)
""")


# In[ ]:


# ---------------------------------------------------------------
# Close the connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connexion fermee")

