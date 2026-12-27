"""ORION forecast API.

Reads the forecasts table (Azure SQL) and serves:
    GET /               the web page (static/index.html)
    GET /health         health check for App Service
    GET /api/filters    values of the filters (sales points, destinations, tiers, travel types, weeks)
    GET /api/forecasts  forecast table for one sales point and some weeks

The destination temperature is the average observed in past years for
that week, not a weather forecast.
"""
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from database import connect, fetch

app = FastAPI(title="ORION forecast API")

PAGE = Path(__file__).parent / "static" / "index.html"
DEFAULT_WEEKS = 3


def current_monday():
    """Monday of the current week."""
    today = date.today()
    return today - timedelta(days=today.weekday())


def describe_week(monday):
    """Week number, start (Monday) and end (Sunday) of a week."""
    return {
        "week_number": monday.isocalendar().week,
        "week_start": monday.isoformat(),
        "week_end": (monday + timedelta(days=6)).isoformat(),
    }


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(PAGE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/filters")
def filters():
    """Values of the filters. Only the weeks from the current one are offered."""
    with closing(connect()) as conn:
        regions = fetch(conn, "SELECT DISTINCT region FROM forecasts ORDER BY region")
        destinations = fetch(conn, "SELECT DISTINCT destination FROM forecasts ORDER BY destination")
        tiers = fetch(conn, "SELECT DISTINCT tier FROM forecasts ORDER BY tier")
        travel_types = fetch(conn, "SELECT DISTINCT travel_type FROM forecasts ORDER BY travel_type")
        weeks = fetch(
            conn,
            "SELECT DISTINCT departure_week FROM forecasts WHERE departure_week >= ? ORDER BY departure_week",
            [current_monday()],
        )

    weeks = [describe_week(row["departure_week"]) for row in weeks]
    return {
        "regions": [row["region"] for row in regions],
        "destinations": [row["destination"] for row in destinations],
        "tiers": [row["tier"] for row in tiers],
        "travel_types": [row["travel_type"] for row in travel_types],
        "weeks": weeks,
        "default_weeks": [week["week_start"] for week in weeks[:DEFAULT_WEEKS]],
    }


@app.get("/api/forecasts")
def forecasts(
    region: str,
    weeks: list[date] | None = Query(None, description="Mondays of the weeks; default: current week and the next two"),
    destination: str | None = None,
    tier: str | None = None,
    travel_type: str | None = None,
):
    """Forecasts of one sales point, with the total of all sales points and the capacity."""
    if not weeks:
        weeks = [current_monday() + timedelta(weeks=i) for i in range(DEFAULT_WEEKS)]
    if len(weeks) > 52:
        raise HTTPException(status_code=400, detail="52 weeks at most")

    # Only "?" placeholders are added to the SQL text; every value is a parameter
    placeholders = ", ".join("?" for _ in weeks)
    sql = f"""
        SELECT f.departure_week, f.destination, f.tier, f.travel_type,
               f.predicted_reservations, t.total_predicted, f.capacity,
               f.destination_temperature,
               f.model_version
        FROM forecasts f
        JOIN (
            SELECT offer_id, departure_week, SUM(predicted_reservations) AS total_predicted
            FROM forecasts
            GROUP BY offer_id, departure_week
        ) t ON t.offer_id = f.offer_id AND t.departure_week = f.departure_week
        WHERE f.region = ? AND f.departure_week IN ({placeholders})
    """
    params = [region, *weeks]
    if destination:
        sql += " AND f.destination = ?"
        params.append(destination)
    if tier:
        sql += " AND f.tier = ?"
        params.append(tier)
    if travel_type:
        sql += " AND f.travel_type = ?"
        params.append(travel_type)
    sql += " ORDER BY f.departure_week, f.destination, f.tier, f.travel_type"

    with closing(connect()) as conn:
        rows = fetch(conn, sql, params)

    for row in rows:
        row.update(describe_week(row.pop("departure_week")))
    return {"region": region, "rows": rows}