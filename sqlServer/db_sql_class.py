"""Small helper to load pandas DataFrames into SQL Server."""

import pyodbc
import pandas as pd


class OrionDB:

    def __init__(self, server="localhost", database="orion"):
        self.conn = pyodbc.connect(
            "DRIVER={ODBC Driver 17 for SQL Server};"
            f"SERVER={server};"
            f"DATABASE={database};"
            "Trusted_Connection=yes;"
        )
        # Makes bulk inserts much faster
        self.conn.cursor().fast_executemany = True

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