#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Imports
import sys
import pandas as pd

sys.path.append("../sqlServer")
from db_sql_class import OrionDB


# In[ ]:


# Four travel types, describing who travels.
# Kept as a reference table so offers can point to it by id.
# The id is created by SQL Server (IDENTITY), in this order:
# 1 family, 2 solo, 3 couple, 4 group.
travel_types = pd.DataFrame([
    ["family"],
    ["solo"],
    ["couple"],
    ["group"],
], columns=["label"])

travel_types


# In[ ]:


travel_types.to_csv("travel_types.csv", index=False)

db = OrionDB()

db.save(travel_types, "travel_types", """
CREATE TABLE travel_types (
    travel_type_id INT IDENTITY(1,1) PRIMARY KEY,
    label          NVARCHAR(20) NOT NULL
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

