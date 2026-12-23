"""Clean the historical hare records, sort them by period, and draw the "then" map.

Run from the project root:  python records/clean_records.py
It saves three files in results/:
  records.csv        one row per snowshoe hare record in the region, with its period
  records-steps.csv  how many records were kept and removed at each step
  then-map.png       white and brown records from before 1960

Needs the same two downloads as snow/make_squares.py, left zipped.
"""

import csv
import io
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

PROJECT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT / "snow"))
import make_squares  # the simulation area, the coastline and where the downloads are

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Outline

RECORDS = PROJECT / "results" / "records.csv"
STEPS = PROJECT / "results" / "records-steps.csv"
FIGURE = PROJECT / "results" / "then-map.png"

# The region on the then and now maps (spec, "Maps and area")
SOUTH, NORTH, WEST, EAST = 41.9, 55, -130, -115

COLORS = {"1": "white", "2": "brown"}  # codes from the Mills README
THEN, MIDDLE, NOW, UNDATED = "before 1960", "1960-1999", "since 2000", "undated"


def read_spreadsheet():
    """Return every row of the Mills spreadsheet as a dictionary, without unzipping the 2.4 GB map."""
    with zipfile.ZipFile(make_squares.MILLS_ZIP) as download:
        spreadsheet = io.BytesIO(download.read("Mills_data_final_2018.xlsx"))
    # An .xlsx file is zipped XML: one file holds the text, another the cells that point to it.
    with zipfile.ZipFile(spreadsheet) as parts:
        texts = ElementTree.fromstring(parts.read("xl/sharedStrings.xml"))
        sheet = ElementTree.fromstring(parts.read("xl/worksheets/sheet1.xml"))
    tag = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    texts = ["".join(piece.text or "" for piece in text.iter(tag + "t")) for text in texts]

    rows = []
    for row in sheet.iter(tag + "row"):
        cells = {}
        for cell in row:
            value = cell.find(tag + "v")
            if value is not None:
                column = re.match("[A-Z]+", cell.get("r"))[0]
                cells[column] = texts[int(value.text)] if cell.get("t") == "s" else value.text
        rows.append(cells)
    names = rows[0]
    return [{name: row.get(column, "") for column, name in names.items()} for row in rows[1:]]


def period_of(year):
    if year in ("", "NA"):
        return UNDATED
    if int(year) < 1960:
        return THEN
    return MIDDLE if int(year) < 2000 else NOW


def inside(row, south, north, west, east):
    return south <= float(row["decLat"]) <= north and west <= float(row["decLong"]) <= east


def clean(rows):
    """Return the records in the region, and a table of what each step kept and removed."""
    steps = []

    def keep(step, wanted):
        nonlocal rows
        kept = [row for row in rows if wanted(row)]
        colors = Counter(COLORS.get(row["colorSymbol"]) for row in kept)
        steps.append({"step": step, "removed": len(rows) - len(kept), "kept": len(kept),
                      "white": colors["white"], "brown": colors["brown"]})
        rows = kept

    keep("All records in the Mills spreadsheet", lambda row: True)
    keep("Snowshoe hares only", lambda row: row["scient_name"].strip() == "Lepus americanus")
    keep("Winter coat recorded as white or brown", lambda row: row["colorSymbol"] in COLORS)
    keep("Has a location", lambda row: row["decLat"] not in ("", "NA") and row["decLong"] not in ("", "NA"))
    keep("Inside the Pacific Northwest region", lambda row: inside(row, SOUTH, NORTH, WEST, EAST))
    in_region = rows
    keep("Has a year", lambda row: period_of(row["year"]) != UNDATED)
    keep("Not from since 2000", lambda row: period_of(row["year"]) != NOW)
    keep("Not from 1960-1999", lambda row: period_of(row["year"]) != MIDDLE)

    area = make_squares.SOUTH, make_squares.NORTH, make_squares.WEST, make_squares.EAST
    records = [{
        "record": row["OBJECTID_1"],
        "period": period_of(row["year"]),
        "year": "" if period_of(row["year"]) == UNDATED else row["year"],
        "date": row["verbDate"],
        "color": COLORS[row["colorSymbol"]],
        "latitude": float(row["decLat"]),
        "longitude": float(row["decLong"]),
        "in_simulation_area": "yes" if inside(row, *area) else "no",
        "locality": row["locality"],
        "source": row["source"],
    } for row in in_region]
    return records, steps


def save(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_land(axes):
    shorelines = make_squares.read_coastline()
    outline = Outline.make_compound_path(*(Outline(line, closed=True) for line in shorelines))
    axes.add_patch(PathPatch(outline, facecolor="#dcdacb", edgecolor="#8b8a80", linewidth=0.6))


def draw_records(axes, records, nearby):
    """Draw one circle per group of nearby records, sized by their number and split by color.

    Records within `nearby` degrees of a group's first record join it, unless the edge of
    the simulation area runs between them.
    """
    groups = []
    for record in records:
        for group in groups:
            first = group[0]
            if (abs(record["latitude"] - first["latitude"]) <= nearby
                    and abs(record["longitude"] - first["longitude"]) <= nearby
                    and record["in_simulation_area"] == first["in_simulation_area"]):
                group.append(record)
                break
        else:
            groups.append([record])
    # Largest first, so a small circle is never hidden under a big one.
    for group in sorted(groups, key=len, reverse=True):
        place = np.mean([(record["longitude"], record["latitude"]) for record in group], axis=0)
        white = sum(record["color"] == "white" for record in group) / len(group)
        size = circle_size(len(group))
        axes.scatter(*place, s=size, color=FILL["brown" if white < 1 else "white"],
                     edgecolor=INK, linewidth=0.9, zorder=3)
        if 0 < white < 1:
            axes.scatter(*place, s=size, marker=slice_of_circle(white), color=FILL["white"],
                         edgecolor=INK, linewidth=0.9, zorder=3)


def slice_of_circle(share):
    """A marker shaped like a pie slice, starting at the top and going clockwise."""
    angles = np.linspace(0, 2 * np.pi * share, 60)
    edge = np.column_stack([np.sin(angles), np.cos(angles)])
    # Matplotlib scales a marker by its farthest point, so a slice matches a circle of radius 0.5.
    return Outline(np.vstack([[0, 0], edge, [0, 0]]) / 2)


def circle_size(records):
    return 38 * records


FILL = {"white": "#ffffff", "brown": "#8f4a14"}
INK, QUIET, WATER = "#222222", "#666666", "#eef3f6"


def set_up_axes(axes, south, north, west, east, step):
    axes.set_facecolor(WATER)
    axes.set(xlim=(west, east), ylim=(south, north))
    axes.set_aspect(1 / np.cos(np.radians((south + north) / 2)))  # so distances look the same both ways
    longitudes = np.arange(west, east + step / 2, step)
    latitudes = np.arange(np.ceil(south / step) * step, north + step / 2, step)
    axes.set_xticks(longitudes, [f"{-degrees:g}°W" for degrees in longitudes])
    axes.set_yticks(latitudes, [f"{degrees:g}°N" for degrees in latitudes])
    axes.tick_params(colors=QUIET, length=0, pad=6, labelsize=9)
    axes.spines[:].set_color("#b9b8b0")


def draw_then_map(records):
    """Draw the map of white and brown records from before 1960."""
    then = [record for record in records if record["period"] == THEN]
    in_area = [record for record in then if record["in_simulation_area"] == "yes"]
    colors = Counter(record["color"] for record in then)
    area_colors = Counter(record["color"] for record in in_area)
    south, north = make_squares.SOUTH, make_squares.NORTH
    west, east = make_squares.WEST, make_squares.EAST

    figure, (region, area) = plt.subplots(
        1, 2, figsize=(12.5, 8), width_ratios=[1.15, 1], layout="constrained")
    figure.get_layout_engine().set(rect=(0, 0.07, 1, 0.82), wspace=0.06)

    set_up_axes(region, SOUTH, NORTH, WEST, EAST, 5)
    set_up_axes(area, south, north, west, east, 1)
    for axes in (region, area):
        draw_land(axes)
    draw_records(region, then, nearby=0.3)
    draw_records(area, in_area, nearby=0.15)
    region.add_patch(Rectangle((west, south), east - west, north - south,
                               fill=False, edgecolor=INK, linewidth=1.2, linestyle="--", zorder=2))
    region.set_title(f"Pacific Northwest: {len(then)} records", loc="left", color=INK, fontsize=11.5)
    area.set_title(f"Simulation area (dashed box): {len(in_area)} records, "
                   f"{area_colors['white']} white and {area_colors['brown']} brown",
                   loc="left", color=INK, fontsize=11.5)
    for name, longitude, latitude in (("British Columbia", -124.6, 53.9), ("Washington", -119.6, 46.6),
                                      ("Oregon", -120.2, 44.1)):
        region.text(longitude, latitude, name, color=QUIET, fontsize=9.5, ha="center", style="italic")

    def circle(color, records, label):
        return plt.Line2D([], [], linestyle="", marker="o", markersize=circle_size(records) ** 0.5,
                          color=color, markeredgecolor=INK, markeredgewidth=0.9, label=label)

    figure.suptitle("Where white and brown winter hares were recorded before 1960",
                    x=0.012, y=0.985, ha="left", color=INK, fontsize=16)
    figure.legend(
        handles=[circle(FILL["white"], 3, f"White in winter ({colors['white']})"),
                 circle(FILL["brown"], 3, f"Brown in winter ({colors['brown']})"),
                 circle("#c9c8c0", 1, "1 record"), circle("#c9c8c0", 5, "5 records"),
                 circle("#c9c8c0", 10, "10 records (nearby ones share a circle)")],
        loc="upper left", bbox_to_anchor=(0.005, 0.95), ncols=5, frameon=False, fontsize=10,
        handletextpad=0.9, columnspacing=2.2)
    figure.text(0.012, 0.018,
                "These are collected records, not a survey: they show where people recorded hares, "
                "not what share of hares were brown.\n"
                "Records: Mills et al. 2018. Coastline: Natural Earth.",
                color=INK, fontsize=10, linespacing=1.5)
    figure.savefig(FIGURE, dpi=180)
    plt.close(figure)


def main():
    """Clean the Mills records, then save the tables and the then map."""
    for download in (make_squares.MILLS_ZIP, make_squares.COAST_ZIP):
        if not download.exists():
            sys.exit(f"Missing download: {download}. README.md says where to get it.")

    records, steps = clean(read_spreadsheet())
    assert len({record["record"] for record in records}) == len(records), "a record number is repeated"
    save(RECORDS, records)
    save(STEPS, steps)
    draw_then_map(records)

    print(f"{'Step':<40}{'Removed':>8}{'Kept':>6}{'White':>7}{'Brown':>7}")
    for step in steps:
        print(f"{step['step']:<40}{step['removed']:>8}{step['kept']:>6}{step['white']:>7}{step['brown']:>7}")
    print(f"\n{'Period':<14}{'Region':>7}{'Simulation area':>17}")
    for period in (THEN, MIDDLE, NOW, UNDATED):
        group = [record for record in records if record["period"] == period]
        nearby = sum(record["in_simulation_area"] == "yes" for record in group)
        print(f"{period:<14}{len(group):>7}{nearby:>17}")
    print(f"\nSaved {RECORDS}, {STEPS} and {FIGURE}")


if __name__ == "__main__":
    main()
