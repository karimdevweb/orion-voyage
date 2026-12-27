"""Connection to Azure SQL for the API.

No password: the token comes from DefaultAzureCredential, which uses the
managed identity of the App Service in Azure and the Azure CLI session
locally. The settings come from environment variables (application
settings of the App Service, or the .env file locally).
"""
import os
import struct
import time

import pyodbc
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

SQL_SCOPE = "https://database.windows.net/.default"
SQL_COPT_SS_ACCESS_TOKEN = 1256

credential = DefaultAzureCredential(process_timeout=60)


def connect():
    """Open a connection; retried because the serverless database may be paused."""
    server = os.environ["ORION_DB_SERVER"]
    database = os.environ["ORION_DB_NAME"]
    driver = os.getenv("ORION_DB_DRIVER", "ODBC Driver 18 for SQL Server")
    connection_string = (
        f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
        "Encrypt=yes;Connection Timeout=60;"
    )

    token = credential.get_token(SQL_SCOPE).token.encode("utf-16-le")
    token_struct = struct.pack(f"<I{len(token)}s", len(token), token)

    for attempt in range(1, 4):
        try:
            return pyodbc.connect(connection_string, attrs_before={SQL_COPT_SS_ACCESS_TOKEN: token_struct})
        except pyodbc.OperationalError:
            if attempt == 3:
                raise
            time.sleep(10)


def fetch(conn, sql, params=()):
    """Run a query with parameters and return the rows as dictionaries."""
    cursor = conn.cursor()
    cursor.execute(sql, params)
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]