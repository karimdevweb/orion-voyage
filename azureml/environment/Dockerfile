# ---------------------------------------------------------------
# Image used by the Azure ML jobs of the ORION data chain.
# - Python 3.13, the same version as the local environment
# - Microsoft ODBC Driver 18 for SQL Server: pyodbc needs it to
#   reach Azure SQL from Linux. ACCEPT_EULA=Y accepts its licence.
# - the libraries of requirements.txt, with pinned versions
# Debian 12 (bookworm) is pinned because the driver supports it.
# ---------------------------------------------------------------
FROM python:3.13-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl gnupg unixodbc \
 && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
 && curl -fsSL https://packages.microsoft.com/config/debian/12/prod.list -o /etc/apt/sources.list.d/mssql-release.list \
 && apt-get update \
 && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt