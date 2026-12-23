"""Download hand-measured snow, used to check whether the Copernicus snow can be trusted.

Run from the project root:  python snow/download_measurements.py
It saves two kinds of United States government measurements for the simulation area:
  data/snow-measurements/surveys.json       mountain snow surveys (USDA NRCS)
  data/snow-measurements/stations.csv       daily snow depth at weather stations (NOAA)
  data/snow-measurements/station-list.txt   where each weather station is
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

NORTH, WEST, SOUTH, EAST = 49, -123, 47, -119
FOLDER = Path(__file__).resolve().parents[1] / "data" / "snow-measurements"
SURVEYS = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
STATIONS = "https://www.ncei.noaa.gov/access/services/data/v1"
STATION_LIST = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt"


def fetch(address, **query):
    if query:
        address += "?" + urllib.parse.urlencode(query, safe="*:,")
    with urllib.request.urlopen(address, timeout=300) as reply:
        return reply.read()


def in_area(latitude, longitude):
    return SOUTH <= latitude <= NORTH and WEST <= longitude <= EAST


def batches(items, size):
    return [items[start:start + size] for start in range(0, len(items), size)]


def save(name, content):
    partial = FOLDER / f"{name}.part"
    partial.write_bytes(content)
    partial.rename(FOLDER / name)
    print(f"Saved {name}, {len(content):,} bytes")


def download_surveys():
    places = json.loads(fetch(f"{SURVEYS}/stations", stationTriplets="*:WA:SNOW", activeOnly="false"))
    places = {p["stationTriplet"]: p for p in places if in_area(p["latitude"], p["longitude"])}
    for batch in batches(list(places), 20):
        found = json.loads(fetch(
            f"{SURVEYS}/data", stationTriplets=",".join(batch), elements="WTEQ",
            duration="SEMIMONTHLY", beginDate="1940-01-01", endDate="2026-12-31"))
        for place in found:
            places[place["stationTriplet"]]["data"] = place["data"]
    save("surveys.json", json.dumps(list(places.values())).encode())


def download_stations():
    """Get daily snow depth from stations open in 1950 and still open in 2005 or later."""
    kept = []
    for line in fetch(STATION_LIST).decode().splitlines():
        name, latitude, longitude, element, first, last = line.split()
        if (element == "SNWD" and in_area(float(latitude), float(longitude))
                and int(first) <= 1950 and int(last) >= 2005):
            kept.append(line)
    names = [line.split()[0] for line in kept]
    rows = []
    for batch in batches(names, 10):
        text = fetch(
            STATIONS, dataset="daily-summaries", stations=",".join(batch), dataTypes="SNWD",
            startDate="1949-01-01", endDate="2026-11-30", units="metric", format="csv").decode()
        header, *body = text.splitlines()
        rows += body
    save("stations.csv", "\n".join([header, *rows, ""]).encode())
    save("station-list.txt", "\n".join([*kept, ""]).encode())


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not (FOLDER / "surveys.json").exists():
        download_surveys()
    if not (FOLDER / "station-list.txt").exists():
        download_stations()
    print(f"Measurements are in {FOLDER}")
