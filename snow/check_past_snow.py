"""Check whether the early Copernicus snow can be trusted, using measurements made by hand.

Run from the project root, after snow/download_snow.py and snow/download_measurements.py:
  python snow/check_past_snow.py

Copernicus snow comes from a model, so being wrong by a steady amount at a site is expected:
one grid point covers about 9 km. What would rule out the early years is an error that
changes with time, so every comparison here is against the same site's own later years.
"""

import json
import sys

import numpy as np
import pandas as pd

from make_snowy_weeks import PERIODS, PROJECT, SNOW, WINTER_MONTHS, WINTER_WEEKS, read_grid, read_snow

WATER = SNOW.with_name("snow-water-1950-2026.nc")
MEASURED = PROJECT / "data" / "snow-measurements"
SNOWY_FROM = (25, 100)  # millimeters of snow for a station day to count as snowy: 1 or 4 inches
ENOUGH_DAYS = 100    # of the 121 days from December to March
INCHES = 39.37       # per meter


def at_places(values, places):
    """Return the model's monthly values at the nearest land point to each place."""
    on_land = np.isfinite(values.values).all(axis=0)
    latitude, longitude = np.meshgrid(values["latitude"], values["longitude"], indexing="ij")
    series = {}
    for name, (north, east) in places.items():
        distance = np.hypot(latitude - north, (longitude - east) * np.cos(np.radians(north)))
        row, column = np.unravel_index(np.where(on_land, distance, np.inf).argmin(), distance.shape)
        series[name] = values.values[:, row, column]
    return pd.DataFrame(series, index=values["valid_time"].to_index())


def winter_of(dates):
    return dates.year + (dates.month == 12)


def period_of(years):
    return pd.cut(years, [first - 1 for first, _ in PERIODS] + [PERIODS[-1][1]],
                  labels=[f"{first}-{last}" for first, last in PERIODS])


def change_over_time(errors):
    """Show each period's error after removing every site's own average error since 1981."""
    recent = errors[errors["year"] >= 1981].groupby("site")["error"].agg(["mean", "size"])
    usual = recent["mean"][recent["size"] >= 5]
    errors = errors[errors["site"].isin(usual.index)].copy()
    errors["shift"] = errors["error"] - errors["site"].map(usual)
    by_site = errors.groupby([period_of(errors["year"]), "site"], observed=True)["shift"].mean()
    groups = by_site.groupby(level=0, observed=True)
    return pd.DataFrame({"sites": groups.size(), "shift": groups.mean(),
                         "standard error": groups.std() / np.sqrt(groups.size())}).round(2)


def check_stations(cover):
    """Compare Copernicus snow with daily snow depth at weather stations."""
    places = {}
    for line in (MEASURED / "station-list.txt").read_text().splitlines():
        name, latitude, longitude, *_ = line.split()
        places[name] = float(latitude), float(longitude)
    days = pd.read_csv(MEASURED / "stations.csv", parse_dates=["DATE"]).dropna(subset="SNWD")
    days = days[days["DATE"].dt.month.isin(WINTER_MONTHS)]
    days["year"] = winter_of(days["DATE"].dt)
    model = at_places(cover, places)
    model = model[model.index.month.isin(WINTER_MONTHS)]
    weights = pd.Series(model.index.days_in_month, model.index)
    winters = winter_of(model.index)
    model = model.mul(weights, axis=0).groupby(winters).sum().div(
        weights.groupby(winters).sum(), axis=0) / 100 * WINTER_WEEKS
    for depth in SNOWY_FROM:
        snowy = (days["SNWD"] >= depth).groupby([days["STATION"], days["year"]]).agg(["mean", "size"])
        measured = snowy[snowy["size"] >= ENOUGH_DAYS]["mean"] * WINTER_WEEKS
        both = pd.DataFrame({"measured": measured, "model": model.T.stack()}).dropna().reset_index()
        both.columns = ["site", "year", "measured", "model"]
        both = both[both["year"] >= PERIODS[0][0]]
        both["error"] = both["model"] - both["measured"]
        usual = both.groupby("site")[["measured", "model"]].mean().mean()
        print(f"\nWEATHER STATIONS, snowy winter weeks, counting days with {depth} mm or more: "
              f"{both['site'].nunique()} stations, {len(both)} winters")
        print(f"Average measured {usual['measured']:.1f} weeks, Copernicus {usual['model']:.1f}")
        print("Change in error against each station's own average since 1981:")
        print(change_over_time(both).to_string())


def check_surveys(water):
    """Compare snow water near April 1 and May 1 with the model's two months around that day."""
    sites = json.loads((MEASURED / "surveys.json").read_text())
    model = at_places(water, {s["stationId"]: (s["latitude"], s["longitude"]) for s in sites})
    rows = []
    for site in sites:
        for series in site.get("data", []):
            if series["stationElement"]["elementCode"] != "WTEQ":
                continue
            for value in series["values"]:
                if value.get("value") is None or not value.get("collectionDate"):
                    continue
                date = pd.Timestamp(value["collectionDate"])
                for month in (4, 5):
                    first = pd.Timestamp(date.year, month, 1)
                    if abs((date - first).days) <= 7 and first in model.index:
                        around = model.loc[[first - pd.DateOffset(months=1), first],
                                           site["stationId"]]
                        rows.append((site["stationId"], month, date.year, value["value"],
                                     around.mean() * INCHES))
    both = pd.DataFrame(rows, columns=["site", "month", "year", "measured", "model"])
    both["error"] = both["model"] - both["measured"]
    for month, name in ((4, "April 1"), (5, "May 1")):
        part = both[both["month"] == month]
        part = part.groupby(["site", "year"], as_index=False)[["measured", "model", "error"]].mean()
        print(f"\nMOUNTAIN SURVEYS near {name}, inches of water in the snow: "
              f"{part['site'].nunique()} sites")
        print(change_over_time(part).to_string())
        usual = part[part["year"].between(1981, 2020)].groupby("site")[["measured", "model"]].mean()
        print(f"Average at {len(usual)} sites, 1981-2020: measured {usual['measured'].mean():.1f}, "
              f"Copernicus {usual['model'].mean():.1f}")
        early = part[part["year"].between(1950, 1956)].set_index("site")
        early = early[early.index.isin(usual.index)]
        totals = early.groupby("year")[["measured", "model"]].sum()
        print("Sites measured each year:", early.groupby("year").size().to_dict())
        normal = usual.loc[early.index].groupby(early["year"].values).sum()
        print("Snow as a percent of the 1981-2020 average at the same sites:")
        print((100 * totals / normal).round(0).to_string())


def check_summers(cover):
    july = cover[cover["valid_time"].dt.month == 7].mean(["latitude", "longitude"])
    july = pd.Series(july.values, july["valid_time"].dt.year.values)
    print("\nJULY, average snow cover in percent. Snowiest years:")
    print(july.sort_values(ascending=False).head(10).round(1).to_string())
    print("1950 to 1960:", july.loc[1950:1960].round(1).to_dict())
    print("Average 1950-1976, 1977-1980 and 1981-2010:",
          [round(float(july.loc[a:b].mean()), 1) for a, b in ((1950, 1976), (1977, 1980), (1981, 2010))])


def main():
    for needed, script in ((SNOW, "download_snow.py"), (WATER, "download_snow.py"),
                           (MEASURED / "surveys.json", "download_measurements.py"),
                           (MEASURED / "station-list.txt", "download_measurements.py")):
        if not needed.exists():
            sys.exit(f"Missing {needed}. Run python snow/{script} first.")
    water = read_grid(WATER, "sd")
    cover = read_snow()
    check_summers(cover)
    check_surveys(water)
    check_stations(cover)


if __name__ == "__main__":
    main()
