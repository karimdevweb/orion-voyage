#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ---------------------------------------------------------------
# 1. Imports and database connection
#    The dataset is read from SQL Server, not from the CSV,
#    so the notebook always works on the stored data.
# ---------------------------------------------------------------
import pandas as pd
import sys

sys.path.append("../sqlServer")
from db_sql_class import OrionDB

db = OrionDB()
print("connection opened")


# In[2]:


# ---------------------------------------------------------------
# 2. Read the stored dataset
#    The destination name is joined here so the model columns are
#    readable (destination_londres) instead of an id (destination_1).
#    The distance comes from the destinations table, not from
#    cross_table, so it is stored in one place only.
#    All database reads are grouped in this cell.
# ---------------------------------------------------------------
dataset = db.read("""
SELECT t.*, d.name AS destination, d.distance_km
FROM cross_table t
JOIN destinations d ON d.destination_id = t.destination_id
""")

print(dataset.shape)
print(dataset.dtypes)


# In[3]:


# ---------------------------------------------------------------
# 3. Drop the columns that are not explanatory variables
#    row_id         : surrogate key
#    offer_id       : only designates destination_id + tier + travel_type,
#                     which are already columns
#    destination_id : replaced by the readable destination name
#    zone_id        : fully determined by the region, so redundant.
#                     The zone was already used to compute school_holiday.
# ---------------------------------------------------------------
dataset = dataset.drop(columns=["row_id", "offer_id", "zone_id", "destination_id"])

print(dataset.columns.tolist())
dataset.head()


# In[4]:


# ---------------------------------------------------------------
# 4. Cast the categorical column stored as a number
#    departure_month is a label, not a quantity: December is not
#    twelve times January.
# ---------------------------------------------------------------
dataset["departure_month"] = dataset["departure_month"].astype(str)

print(dataset.dtypes)


# In[5]:


# ---------------------------------------------------------------
# 5. One-hot encoding of the categorical variables
#    The list is explicit so departure_week stays a date and is not
#    encoded as one column per week.
#    drop_first keeps one modality as the reference level, otherwise
#    the dummies of a same variable always sum to 1 and duplicate
#    the model intercept.
# ---------------------------------------------------------------
CATEGORICAL = [
    "tier",
    "travel_type",
    "region",
    "agency_type",
    "departure_month",
    "destination",
]

dataset = pd.get_dummies(
    dataset, columns=CATEGORICAL, drop_first=True, dtype=int
)

print(dataset.shape)
dataset.head()


# In[6]:


# ---------------------------------------------------------------
# 6. Clean the column names
#    One-hot generates names with spaces, hyphens and apostrophes
#    (region_Provence-Alpes-Cote d'Azur) which break SQL statements.
#    Keep only letters, digits and underscores.
# ---------------------------------------------------------------
dataset.columns = (
    dataset.columns
    .str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
    .str.replace(r"[^0-9a-zA-Z_]", "_", regex=True)
    .str.lower()
)

print(dataset.columns.tolist())
print(dataset.shape)


# In[7]:


# ---------------------------------------------------------------
# 7. Drop the duplicated online column
#    ONLINE is the only region of the web channel and the web is the
#    only channel of that region, so region_online and agency_type_web
#    are the exact same column.
# ---------------------------------------------------------------
dataset = dataset.drop(columns=["region_online"])

print(dataset.shape)
dataset.head()


# In[8]:


# ---------------------------------------------------------------
# 8. Save the encoded dataset
#    Kept apart from cross_table: one table holds the readable
#    business data, this one holds the matrix the model consumes.
#    departure_week stays in the table so the train/test split can be
#    done chronologically in the modelling notebook.
#    school_holiday is a decimal: the website gets the share of the
#    three zones on holiday (0, 1/3, 2/3 or 1).
# ---------------------------------------------------------------
dataset.to_csv("training_dataset.csv", index=False)

db.save(dataset, "training_dataset", """
CREATE TABLE training_dataset (
    row_id                            INT IDENTITY(1,1) PRIMARY KEY,
    capacity                          INT NOT NULL,
    departure_week                    DATE NOT NULL,
    population                        INT NOT NULL,
    median_income                     DECIMAL(10,2) NOT NULL,
    school_holiday                    DECIMAL(5,4) NOT NULL,
    destination_temperature           DECIMAL(5,2),
    destination_precipitation         DECIMAL(6,2),
    source_temperature                DECIMAL(5,2),
    source_precipitation              DECIMAL(6,2),
    weekly_events                     INT,
    long_weekend                      TINYINT NOT NULL,
    bridge                            TINYINT NOT NULL,
    reservations                      INT NOT NULL,
    distance_km                       INT NOT NULL,
    tier_premium                      TINYINT NOT NULL,
    tier_standard                     TINYINT NOT NULL,
    travel_type_family                TINYINT NOT NULL,
    travel_type_group                 TINYINT NOT NULL,
    travel_type_solo                  TINYINT NOT NULL,
    region_bourgogne_franche_comte    TINYINT NOT NULL,
    region_bretagne                   TINYINT NOT NULL,
    region_centre_val_de_loire        TINYINT NOT NULL,
    region_grand_est                  TINYINT NOT NULL,
    region_hauts_de_france            TINYINT NOT NULL,
    region_ile_de_france              TINYINT NOT NULL,
    region_normandie                  TINYINT NOT NULL,
    region_nouvelle_aquitaine         TINYINT NOT NULL,
    region_occitanie                  TINYINT NOT NULL,
    region_pays_de_la_loire           TINYINT NOT NULL,
    region_provence_alpes_cote_d_azur TINYINT NOT NULL,
    agency_type_web                   TINYINT NOT NULL,
    departure_month_2                 TINYINT NOT NULL,
    departure_month_3                 TINYINT NOT NULL,
    departure_month_4                 TINYINT NOT NULL,
    departure_month_5                 TINYINT NOT NULL,
    departure_month_6                 TINYINT NOT NULL,
    departure_month_7                 TINYINT NOT NULL,
    departure_month_8                 TINYINT NOT NULL,
    departure_month_9                 TINYINT NOT NULL,
    departure_month_10                TINYINT NOT NULL,
    departure_month_11                TINYINT NOT NULL,
    departure_month_12                TINYINT NOT NULL,
    destination_barcelone             TINYINT NOT NULL,
    destination_londres               TINYINT NOT NULL,
    destination_madrid                TINYINT NOT NULL,
    destination_miami                 TINYINT NOT NULL,
    destination_new_york              TINYINT NOT NULL,
    destination_prague                TINYINT NOT NULL
)
""")


# In[9]:


# ---------------------------------------------------------------
# 9. Close the connection
#     An open connection keeps locks on the tables and blocks
#     DROP TABLE in the other notebooks.
# ---------------------------------------------------------------
db.close()
print("connection closed")

