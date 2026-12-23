"""Give each square its number of snowy winter weeks for each period from 1950 to today.

Run from the project root, after snow/download_snow.py and snow/make_squares.py:
  python snow/make_snowy_weeks.py

It saves three files in results/:
  snowy-weeks.csv             one row per square and period, for the simulation
  snow-comparison.csv         Copernicus and Mills snow days for each square, worst match first
  snow-comparison.png         the same comparison as a figure

A winter runs from December to March, as in Mills et al. 2018, and is named after the
year it ends in: winter 1951 is December 1950 to March 1951. It is the first complete
winter in the data, and the first one hares counted in spring 1950 go through.
"""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")  # save the figure without opening a window
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
SNOW = PROJECT / "data" / "era5-land" / "snow-1950-2026.nc"
SQUARES = PROJECT / "results" / "squares.csv"
WEEKS_TABLE = PROJECT / "results" / "snowy-weeks.csv"
COMPARISON_TABLE = PROJECT / "results" / "snow-comparison.csv"
FIGURE = PROJECT / "results" / "snow-comparison.png"

WINTER_WEEKS = 16
WINTER_MONTHS = (12, 1, 2, 3)
# First and last winter of each period. The last is shorter because 2026 is the newest winter.
PERIODS = [(1951, 1960), (1961, 1970), (1971, 1980), (1981, 1990),
           (1991, 2000), (2001, 2010), (2011, 2020), (2021, 2026)]
MILLS_YEARS = (2001, 2015)  # the Mills map averages September 2000 to August 2015
GRID_STEP = 0.1  # degrees between Copernicus points


def read_squares():
    with SQUARES.open() as file:
        squares = list(csv.DictReader(file))
    for square in squares:
        for name in ("south", "north", "west", "east", "snow_days"):
            square[name] = float(square[name])
    return squares


def read_grid(path, variable):
    """Return one variable from a Copernicus file, with longitude counted from -180 to 180."""
    with xr.open_dataset(path) as data:
        values = data[variable].load()
    return values.assign_coords(longitude=(values["longitude"] + 180) % 360 - 180)


def read_snow():
    """Return snow cover in percent."""
    snow = read_grid(SNOW, "snowc")
    assert snow.attrs["units"] == "%", "snow cover is not in percent"
    assert 0 <= float(snow.min()) and float(snow.max()) <= 100, "snow cover outside 0 to 100"
    return snow


def overlap(low, high, points):
    """Return how much of each grid cell, centered on its point, lies between two edges."""
    return np.clip(np.minimum(high, points + GRID_STEP / 2)
                   - np.maximum(low, points - GRID_STEP / 2), 0, None)


def to_squares(snow, squares):
    """Average the grid cells that each square overlaps. Returns months x squares."""
    on_land = np.isfinite(snow.values).all(axis=0)
    cover = np.where(on_land, snow.values, 0)
    latitude, longitude = snow["latitude"].values, snow["longitude"].values
    columns = []
    for square in squares:
        weight = np.outer(overlap(square["south"], square["north"], latitude),
                          overlap(square["west"], square["east"], longitude)) * on_land
        if weight.sum() == 0:  # the grid calls all of this square water: use the nearest land
            middle = (square["south"] + square["north"]) / 2, (square["west"] + square["east"]) / 2
            distance = np.hypot(latitude[:, None] - middle[0],
                                (longitude - middle[1]) * np.cos(np.radians(middle[0])))
            weight = (distance == distance[on_land].min()) & on_land
            print(f"{square['square']}: no Copernicus land in this square, so it uses the nearest")
        columns.append((cover * weight).sum(axis=(1, 2)) / weight.sum())
    return np.stack(columns, axis=1)


def snow_days(cover, dates, first, last, months, starts_in):
    """Average days of snow per year, from the year that ends in `first` to the one in `last`.

    A year starts in the month `starts_in` of the calendar year before. Also returns how many
    days those months hold, on average.
    """
    ending = dates.year + (dates.month >= starts_in)
    chosen = (ending >= first) & (ending <= last) & dates.month.isin(months)
    years = last - first + 1
    assert chosen.sum() == years * len(months), f"missing months between {first} and {last}"
    days = dates.days_in_month.values[chosen]
    return (cover[chosen] / 100 * days[:, None]).sum(axis=0) / years, days.sum() / years


def draw_comparison(squares, copernicus, mills, difference):
    """Draw Copernicus snow against the 2000-2015 Mills snow map."""
    ink, quiet = "#222222", "#666666"
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5), layout="constrained", gridspec_kw={"width_ratios": [1, 1.5]})

    top = 1.05 * max(copernicus.max(), mills.max())
    left.plot([0, top], [0, top], color=quiet, linewidth=1)
    left.annotate("equal", (top, top), (-34, -6), textcoords="offset points", ha="right", color=quiet)
    left.scatter(mills, copernicus, s=14, color="#2370cd", alpha=0.6, linewidth=0)
    left.set(xlim=(0, top), ylim=(0, top), aspect="equal",
             xlabel="Mills satellite map: snow days per year",
             ylabel="Copernicus: snow days per year")
    left.set_title("Each dot is one square", loc="left", color=ink, fontsize=11)

    rows = max(int(s["row"]) for s in squares)
    columns = max(int(s["column"]) for s in squares)
    grid = np.full((rows, columns), np.nan)
    for square, value in zip(squares, difference):
        grid[int(square["row"]) - 1, int(square["column"]) - 1] = value
    limit = np.abs(difference).max()
    right.set_facecolor("#e4e2dd")
    west, east = min(s["west"] for s in squares), max(s["east"] for s in squares)
    south, north = min(s["south"] for s in squares), max(s["north"] for s in squares)
    mesh = right.pcolormesh(
        np.linspace(west, east, columns + 1), np.linspace(north, south, rows + 1), grid,
        cmap="RdBu", vmin=-limit, vmax=limit, edgecolors="white", linewidth=0.4)
    right.set_aspect(1 / np.cos(np.radians((north + south) / 2)))
    right.set_xticks(range(-123, -118), [f"{-degrees}°W" for degrees in range(-123, -118)])
    right.set_yticks([47, 47.5, 48, 48.5, 49], ["47°N", "47.5°N", "48°N", "48.5°N", "49°N"])
    right.set(xlabel="Longitude", ylabel="Latitude")
    right.set_title("Copernicus minus Mills. Gray is water.", loc="left", color=ink, fontsize=11)
    bar = figure.colorbar(mesh, ax=right, shrink=0.8)
    bar.set_label("Difference in snow days per year", color=ink)
    bar.outline.set_visible(False)
    for axes in (left, right):
        axes.tick_params(colors=quiet, length=0, pad=7)
        axes.spines[:].set_visible(False)
    figure.suptitle("Copernicus has more snow than the Mills map in the mountains, less around Puget Sound "
                    "(2000-2015 average)", x=0.01, ha="left", color=ink)
    figure.savefig(FIGURE, dpi=200)
    plt.close(figure)


def save(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Turn the Copernicus snow into snowy winter weeks for each square and period, and compare with Mills."""
    for needed, script in ((SNOW, "snow/download_snow.py"), (SQUARES, "snow/make_squares.py")):
        if not needed.exists():
            sys.exit(f"Missing {needed}. Run python {script} first.")
    squares = read_squares()
    snow = read_snow()
    dates = snow["valid_time"].to_index()
    cover = to_squares(snow, squares)

    rows = []
    for first, last in PERIODS:
        days, winter_days = snow_days(cover, dates, first, last, WINTER_MONTHS, starts_in=12)
        # December to March is 121 days, a little over 16 weeks, so use the share with snow.
        # Rounding removes tiny arithmetic errors, such as 16.000000000000004 weeks.
        weeks = (WINTER_WEEKS * days / winter_days).round(6)
        assert ((weeks >= 0) & (weeks <= WINTER_WEEKS)).all(), "weeks outside 0 to 16"
        rows += [{"square": s["square"], "first_winter": first, "last_winter": last,
                  "snowy_winter_weeks": round(float(w), 3)} for s, w in zip(squares, weeks)]
        print(f"Winters {first}-{last}: {weeks.min():.1f} to {weeks.max():.1f} snowy weeks, "
              f"average {weeks.mean():.2f}")
    save(WEEKS_TABLE, rows)

    copernicus, _ = snow_days(cover, dates, *MILLS_YEARS, range(1, 13), starts_in=9)
    mills = np.array([s["snow_days"] for s in squares])
    difference = copernicus - mills
    order = np.argsort(-np.abs(difference))
    save(COMPARISON_TABLE, [
        {"square": squares[i]["square"], "copernicus_snow_days": round(float(copernicus[i]), 1),
         "mills_snow_days": round(float(mills[i]), 1), "difference": round(float(difference[i]), 1)}
        for i in order])
    draw_comparison(squares, copernicus, mills, difference)
    print(f"Against the Mills map, 2000-2015: correlation {np.corrcoef(copernicus, mills)[0, 1]:.2f}, "
          f"average difference {difference.mean():+.1f} days, "
          f"half of squares within {np.median(np.abs(difference)):.0f} days")
    print("Largest differences: " + ", ".join(
        f"{squares[i]['square']} {difference[i]:+.0f}" for i in order[:10]))
    print(f"Saved {WEEKS_TABLE}, {COMPARISON_TABLE} and {FIGURE}")


if __name__ == "__main__":
    main()
