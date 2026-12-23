"""Divide the simulation area into squares and give each its recent snow and temperature.

Run from the project root:  python snow/make_squares.py
It saves results/squares.csv, with one row per kept square, and results/squares.png.

Needs two downloads, left zipped:
  data/doi_10_5061_dryad_8m0p1__v20190104.zip  Mills et al. 2018, with the map of snow and temperature
  data/natural-earth/ne_10m_land.zip           Natural Earth coastline, used only to draw the figure
"""

import csv
import struct
import sys
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from rasterio.windows import from_bounds

matplotlib.use("Agg")  # save the figure without opening a window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

PROJECT = Path(__file__).resolve().parents[1]
MILLS_ZIP = PROJECT / "data" / "doi_10_5061_dryad_8m0p1__v20190104.zip"
COAST_ZIP = PROJECT / "data" / "natural-earth" / "ne_10m_land.zip"
TABLE = PROJECT / "results" / "squares.csv"
FIGURE = PROJECT / "results" / "squares.png"

# The simulation area. At this latitude, 22 rows and 30 columns make
# squares 10.1 km tall and 9.7 to 10.1 km wide.
NORTH, WEST, SOUTH, EAST = 49, -123, 47, -119
ROWS, COLUMNS = 22, 30

# The map's layers, counted from 1, in the order given by the Mills R script.
# Units are kept as they are, because the Mills records use the same ones.
LAYERS = {
    "snow_days": 1,  # days with snow cover per year, average of 2000-2015
    "bio2": 2,       # average daily temperature range, in tenths of a degree C
    "bio3": 3,       # daily range as a percent of the yearly range
}
ALTITUDE_LAYER = 4   # meters, used only to find water in southern Puget Sound
FILLED_IN_SOUTH_OF = 47.45  # below this latitude, temperature is given over salt water too


def read_area():
    """Read only the simulation area from the map, without unzipping the 2.4 GB file."""
    with rasterio.open(f"/vsizip/{MILLS_ZIP}/rasterstack4cov.tif") as raster:
        window = from_bounds(WEST, SOUTH, EAST, NORTH, raster.transform)
        window = window.round_offsets().round_lengths()
        layers = raster.read([*LAYERS.values(), ALTITUDE_LAYER], window=window, masked=True)
    return dict(zip([*LAYERS, "altitude"], layers.filled(np.nan)))


def make_squares(area):
    """Average the map's small cells into squares, and leave out squares that are mostly water."""
    # Water must not count toward a square's averages: the snow layer says about 0
    # days there. The temperature layers are empty over salt water, except in southern
    # Puget Sound, where they are filled in. There, cells at or below sea level are the
    # water. Farther north that rule would wrongly remove low farmland.
    land = np.isfinite(area["bio2"])
    tall, wide = land.shape
    latitude = NORTH - (np.arange(tall) + 0.5) * (NORTH - SOUTH) / tall
    filled_in = latitude < FILLED_IN_SOUTH_OF
    land[filled_in] &= area["altitude"][filled_in] > 0
    assert np.isfinite(area["bio3"][land]).all(), "some land has no bio3 value"
    assert np.isfinite(area["snow_days"][land]).all(), "some land has no snow value"

    # Each small cell belongs to the square that holds its center.
    row_of_cell = ((np.arange(tall) + 0.5) * ROWS / tall).astype(int)
    column_of_cell = ((np.arange(wide) + 0.5) * COLUMNS / wide).astype(int)

    squares = []
    for row in range(ROWS):
        for column in range(COLUMNS):
            cells = np.ix_(row_of_cell == row, column_of_cell == column)
            on_land = land[cells]
            land_share = 100 * on_land.mean()  # percent
            if land_share < 50:
                continue
            squares.append({
                "square": f"{chr(ord('A') + row)}{column + 1}",  # A1 is the northwest corner
                "row": row + 1,
                "column": column + 1,
                "south": NORTH - (row + 1) * (NORTH - SOUTH) / ROWS,
                "north": NORTH - row * (NORTH - SOUTH) / ROWS,
                "west": WEST + column * (EAST - WEST) / COLUMNS,
                "east": WEST + (column + 1) * (EAST - WEST) / COLUMNS,
                "land_share": land_share,
                **{name: area[name][cells][on_land].mean() for name in LAYERS},
            })
    return squares


def save_table(squares):
    TABLE.parent.mkdir(exist_ok=True)
    with TABLE.open("w", newline="") as file:
        writer = csv.DictWriter(file, squares[0].keys(), lineterminator="\n")
        writer.writeheader()
        for square in squares:
            writer.writerow({
                name: round(float(value), 5) if isinstance(value, (float, np.floating)) else value
                for name, value in square.items()
            })


def read_coastline():
    """Return every shoreline in the Natural Earth file as an array of longitudes and latitudes."""
    with zipfile.ZipFile(COAST_ZIP) as folder:
        data = folder.read("ne_10m_land.shp")

    # Layout from the ESRI shapefile description: a 100-byte header, then records.
    # A polygon record lists its number of rings and points, where each ring starts,
    # and then all the points.
    shorelines = []
    position = 100
    while position < len(data):
        length = 2 * struct.unpack_from(">i", data, position + 4)[0]
        body = position + 8
        assert struct.unpack_from("<i", data, body)[0] == 5, "expected only polygons"
        rings, points = struct.unpack_from("<2i", data, body + 36)
        starts = np.frombuffer(data, "<i4", rings, body + 44)
        places = np.frombuffer(data, "<f8", 2 * points, body + 44 + 4 * rings).reshape(-1, 2)
        shorelines += np.split(places, starts[1:])
        position = body + length
    return shorelines


def draw_map(squares):
    """Draw the squares colored by their snow days."""
    snow = np.full((ROWS, COLUMNS), np.nan)
    for square in squares:
        snow[square["row"] - 1, square["column"] - 1] = square["snow_days"]

    blues = LinearSegmentedColormap.from_list(
        "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    ink, quiet, left_out = "#222222", "#666666", "#e4e2dd"

    figure, axes = plt.subplots(figsize=(9, 6.6), layout="constrained")
    axes.set_facecolor(left_out)
    mesh = axes.pcolormesh(
        np.linspace(WEST, EAST, COLUMNS + 1), np.linspace(NORTH, SOUTH, ROWS + 1),
        snow, cmap=blues, vmin=0, edgecolors="white", linewidth=0.6)
    for shoreline in read_coastline():
        axes.plot(*shoreline.T, color=ink, linewidth=1.1)

    axes.set(xlim=(WEST, EAST), ylim=(SOUTH, NORTH), xlabel="Longitude", ylabel="Latitude")
    axes.set_aspect(1 / np.cos(np.radians((NORTH + SOUTH) / 2)))  # so 10 km looks the same both ways
    axes.set_xticks(range(WEST, EAST + 1), [f"{-degrees}°W" for degrees in range(WEST, EAST + 1)])
    axes.set_yticks([47, 47.5, 48, 48.5, 49], ["47°N", "47.5°N", "48°N", "48.5°N", "49°N"])
    axes.tick_params(colors=quiet, length=0, pad=7)
    axes.spines[:].set_visible(False)
    axes.set_title(
        f"{len(squares)} squares, each about 10 km wide, cover the Washington Cascades",
        loc="left", color=ink, fontsize=13, pad=26)
    axes.legend(
        handles=[
            Patch(color=left_out, label=f"Left out, mostly water ({ROWS * COLUMNS - len(squares)} squares)"),
            plt.Line2D([], [], color=ink, linewidth=1.1, label="Coastline (Natural Earth)"),
        ],
        loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, borderaxespad=0.2)
    bar = figure.colorbar(mesh, ax=axes, shrink=0.8)
    bar.set_label("Days with snow cover per year, 2000-2015 average", color=ink)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=quiet, length=0)

    figure.savefig(FIGURE, dpi=200)
    plt.close(figure)


def check(squares):
    for square in squares:
        name = square["square"]
        assert 0 <= square["snow_days"] <= 365.3, f"{name}: impossible snow days"
        assert 0 < square["bio2"] < 300, f"{name}: impossible daily temperature range"
        assert 0 < square["bio3"] <= 100, f"{name}: impossible bio3"


def main():
    """Make the squares from the downloads, check them, and save the table and map."""
    for download in (MILLS_ZIP, COAST_ZIP):
        if not download.exists():
            sys.exit(f"Missing download: {download}. README.md says where to get it.")

    squares = make_squares(read_area())
    check(squares)
    save_table(squares)
    draw_map(squares)
    print(f"Kept {len(squares)} of {ROWS * COLUMNS} squares. The rest are mostly water.")
    for name in LAYERS:
        values = [square[name] for square in squares]
        print(f"{name}: {min(values):.1f} to {max(values):.1f}, average {np.mean(values):.1f}")
    print(f"Saved {TABLE} and {FIGURE}")


if __name__ == "__main__":
    main()
