"""Download past snow for the simulation area, every month from 1950 to November 2026.

Run from the project root:  python snow/download_snow.py
The Copernicus key is read from ~/.cdsapirc by cdsapi. Never put it in this project.
"""

from pathlib import Path

import cdsapi

DATASET = "reanalysis-era5-land-monthly-means"
NORTH, WEST, SOUTH, EAST = 49, -123, 47, -119
FIRST_YEAR, LAST_YEAR = 1950, 2026
FOLDER = Path(__file__).resolve().parents[1] / "data" / "era5-land"
# One file each, because a request for both returns only snow cover. Snow cover drives the
# simulation. Water content is used only to compare with mountain surveys.
FILES = {
    "snow_cover": FOLDER / "snow-1950-2026.nc",
    "snow_depth_water_equivalent": FOLDER / "snow-water-1950-2026.nc",
}


def download(variable, target):
    """Download one ERA5-Land variable for 1950 to today, keeping the file only if it finishes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": [variable],
        "year": [str(year) for year in range(FIRST_YEAR, LAST_YEAR + 1)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [NORTH, WEST, SOUTH, EAST],
    }
    cdsapi.Client().retrieve(DATASET, request, str(partial))
    partial.rename(target)


if __name__ == "__main__":
    for variable, target in FILES.items():
        if target.exists():
            print(f"Already downloaded: {target}")
        else:
            download(variable, target)
            print(f"Saved {target}, {target.stat().st_size:,} bytes")
