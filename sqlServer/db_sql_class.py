"""Small helper to load pandas DataFrames into SQL Server or Azure SQL.

The connection is chosen by environment variables (read from a .env
file that is never committed):
    ORION_DB_AUTH   windows (local SQL Server) or entra (Azure SQL)
    ORION_DB_SERVER server name
    ORION_DB_NAME   database name
    ORION_DB_DRIVER ODBC driver name
"""

import os
import struct
import time

import pandas as pd
import pyodbc
from dotenv import load_dotenv

load_dotenv()

# Scope of the Microsoft Entra token for Azure SQL, and the ODBC
# attribute that passes the token to the driver instead of a password
SQL_SCOPE = "https://database.windows.net/.default"
SQL_COPT_SS_ACCESS_TOKEN = 1256


class OrionDB:

    def __init__(self):
        server = os.getenv("ORION_DB_SERVER", "localhost")
        database = os.getenv("ORION_DB_NAME", "orion")
        driver = os.getenv("ORION_DB_DRIVER", "ODBC Driver 17 for SQL Server")
        auth = os.getenv("ORION_DB_AUTH", "windows")

        base = f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"

        if auth == "windows":
            # Local SQL Server: the Windows account of the user
            self.conn = pyodbc.connect(base + "Trusted_Connection=yes;")

        elif auth == "entra":
            # Azure SQL: a Microsoft Entra token, no password.
            # On a PC it is the user account (Azure CLI login first,
            # a browser window otherwise), in Azure ML it is the
            # managed identity of the compute.
            from azure.identity import DefaultAzureCredential

            credential = DefaultAzureCredential(
                exclude_interactive_browser_credential=False,
                process_timeout=60,
            )
            token = credential.get_token(SQL_SCOPE).token.encode("utf-16-le")
            token_struct = struct.pack(f"<I{len(token)}s", len(token), token)

            # A serverless database that was paused can take more than a
            # minute to wake up: retry up to 3 times, 30 seconds apart,
            # as Microsoft recommends for transient Azure SQL errors.
            for attempt in range(1, 4):
                try:
                    self.conn = pyodbc.connect(
                        base + "Encrypt=yes;Connection Timeout=60;",
                        attrs_before={SQL_COPT_SS_ACCESS_TOKEN: token_struct},
                    )
                    break
                except pyodbc.OperationalError as error:
                    if attempt == 3:
                        raise
                    print(f"connection attempt {attempt} failed, retrying in 30 s: {error}")
                    time.sleep(30)

        else:
            raise ValueError(f"Unknown ORION_DB_AUTH value: {auth}")

    def execute(self, sql):
        """Run a statement that returns nothing, such as CREATE TABLE."""
        cursor = self.conn.cursor()
        cursor.execute(sql)
        self.conn.commit()

    def read(self, sql):
        """Run a SELECT and return a DataFrame."""
        return pd.read_sql(sql, self.conn)

    def save(self, df, table, create_sql=None):
        """Insert a DataFrame into a table, creating it first if asked."""
        if create_sql:
            self.execute(f"IF OBJECT_ID('{table}') IS NOT NULL DROP TABLE {table}")
            self.execute(create_sql)

        columns = ", ".join(df.columns)
        placeholders = ", ".join("?" * len(df.columns))

        cursor = self.conn.cursor()
        cursor.fast_executemany = True
        cursor.executemany(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",
            df.values.tolist(),
        )
        self.conn.commit()

        print(f"{table}: {len(df)} rows inserted")

    def close(self):
        self.conn.close()