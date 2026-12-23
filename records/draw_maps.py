"""Draw the then and now maps side by side, with a count of every record on them.

Run from the project root:  python records/draw_maps.py
It saves five files in results/:
  then-and-now-maps.png       the Pacific Northwest, then (before 1960) beside now (since 2000)
  then-and-now-maps-area.png  the same two maps, zoomed to the simulation area
  map-records.csv             one row per record on the maps
  map-counts.csv              records by source and coat color, for each map
  map-duplicates.csv          records dropped because another source already holds the same hare

Needs results/records.csv (records/clean_records.py), the GBIF download, the labels from
labeling/label_photos.py and results/extra-records.csv (records/extra_records.py).
"""

import argparse
import csv
import datetime
import io
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT / "snow"))
sys.path.append(str(PROJECT / "records"))
import clean_records as base  # the then map's drawing, region and colors
import make_squares  # the simulation area and the coastline
import extra_records  # which square a hare falls in
sys.path.append(str(PROJECT / "labeling"))
from records import photo_links, WINTER_MONTHS as PHOTO_MONTHS  # labeling/records.py: finds each record's photos

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as Outline

MILLS, SPECIMENS, PHOTOS = "Mills et al. 2018", "GBIF museum specimens", "GBIF photos"
INAT, JONES = "iNaturalist (extra)", "Jones et al. 2018"
SOURCES = {"then": [MILLS, SPECIMENS], "now": [MILLS, SPECIMENS, PHOTOS, INAT, JONES]}
WINTER_MONTHS = {12, 1, 2, 3}  # the Mills winter, 1 December to 31 March
SAME_HARE_KM = 1  # records of one day this close are taken to be one hare
EXTRA_SOURCES = {"Jones 2018": JONES, "iNaturalist": INAT}  # names in extra-records.csv
DATE_FORMATS = ["%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%B %d, %Y", "%b %d, %Y"]
COLORS = ["white", "brown", "mixed", "unclear", "no hare", "unlabeled"]
MAP_TITLES = {"then": "Then (before 1960)", "now": "Now (since 2000)"}
JONES_FILL = "#9db4c8"


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def record_row(map_name, source, source_id, date, color, latitude, longitude, area, detail="", uncertainty=""):
    return {"map": map_name, "source": source, "source_id": source_id, "date": date, "color": color,
            "latitude": latitude, "longitude": longitude,
            "in_simulation_area": "yes" if area else "no", "detail": detail, "uncertainty_m": uncertainty}


FAR = 10000  # meters: a location off by more than this may sit in the wrong square
NO_ESTIMATE = {MILLS, JONES}  # sources that never say how well they know a location


def flag_locations(rows, squares):
    """Say how well each location is known and which square it is in."""
    for row in rows:
        uncertainty = row["uncertainty_m"]
        row["location_flag"] = ("not given" if uncertainty == "" else
                                "over 10 km" if float(uncertainty) > FAR else "10 km or better")
        row["source_gives_estimate"] = "no" if row["source"] in NO_ESTIMATE else "yes"
        row["square"] = extra_records.square_of(
            {"latitude": row["latitude"], "longitude": row["longitude"], "accuracy_m": row["uncertainty_m"]},
            squares) if row["in_simulation_area"] == "yes" else ""


def in_region(latitude, longitude):
    return base.SOUTH <= latitude <= base.NORTH and base.WEST <= longitude <= base.EAST


def in_simulation_area(latitude, longitude):
    return (make_squares.SOUTH <= latitude <= make_squares.NORTH
            and make_squares.WEST <= longitude <= make_squares.EAST)


def mills_rows(path):
    """Return every Mills record, each on the map of its period. Records from 1960-1999 or undated have no map."""
    maps = {base.THEN: "then", base.NOW: "now"}
    return [record_row(maps.get(row["period"], ""), MILLS, row["record"], row["date"], row["color"],
                       float(row["latitude"]), float(row["longitude"]), row["in_simulation_area"] == "yes",
                       row["source"])
            for row in read(path)]


def read_gbif(path):
    """Return the GBIF occurrence rows and the photo links of each record."""
    with zipfile.ZipFile(path) as download:
        links = photo_links(download.read("multimedia.txt").decode("utf-8"))
        with download.open("occurrence.txt") as file:
            text = io.TextIOWrapper(file, "utf-8", newline="")
            rows = list(csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE))
    return rows, links


def specimen_rows(gbif, mills):
    """Return the museum specimens from a winter that no Mills record on a map already covers, and the repeats."""
    kept, repeats = [], []
    for row in gbif:
        if row["basisOfRecord"] != "PRESERVED_SPECIMEN" or not row["decimalLatitude"]:
            continue
        latitude, longitude = float(row["decimalLatitude"]), float(row["decimalLongitude"])
        if not row["year"]:
            continue  # undated records are on neither map
        year, month = int(row["year"]), int(row["month"] or 0)
        map_name = "then" if year < 1960 else "now" if year >= 2000 else ""
        if not (map_name and month in WINTER_MONTHS and in_region(latitude, longitude)):
            continue
        record = record_row(map_name, SPECIMENS, row["gbifID"], row["eventDate"], "unlabeled", latitude, longitude,
                            in_simulation_area(latitude, longitude), row["catalogNumber"],
                            row["coordinateUncertaintyInMeters"])
        twin = mills_twin(row, mills)
        # A twin Mills dates to 1960-1999 or leaves undated is on neither map, so this record is the only one.
        if twin and twin["map"]:
            repeats.append({"map": map_name, "source": SPECIMENS, "source_id": row["gbifID"],
                            "same_as": f"{MILLS} {twin['source_id']}",
                            "why": f"same catalog number: {row['institutionCode']} {catalog_number(row)}"})
        else:
            kept.append(record)
    return kept, repeats


def photo_rows(gbif, links, labels, mills):
    """Return the December to February photo records, with its hand label, and the repeats.

    A record is dropped if a Mills record shows the same day within 1 km: it counts once, as Mills.
    """
    kept, repeats = [], []
    for row in gbif:
        if (row["basisOfRecord"] != "HUMAN_OBSERVATION" or row["month"] not in PHOTO_MONTHS
                or not row["year"] or int(row["year"]) < 2000  # the now map is since 2000
                or row["gbifID"] not in links or not row["decimalLatitude"]):
            continue
        latitude, longitude = float(row["decimalLatitude"]), float(row["decimalLongitude"])
        if not in_region(latitude, longitude):
            continue
        record = record_row("now", PHOTOS, row["gbifID"], row["eventDate"][:10],
                            labels.get(row["gbifID"], "unlabeled"), latitude, longitude,
                            in_simulation_area(latitude, longitude), row["catalogNumber"],
                            row["coordinateUncertaintyInMeters"])
        twin = same_day_nearby(record, [other for other in mills if other["map"] == "now"])
        if twin:
            repeats.append({"map": "now", "source": PHOTOS, "source_id": row["gbifID"],
                            "same_as": f"{twin['source']} {twin['source_id']}",
                            "why": f"same day, within {SAME_HARE_KM} km"})
        else:
            kept.append(record)
    return kept, repeats




def extra_rows(table, hares, already):
    """Return the extra hares that records/extra_records.py marked as used, and any that repeat a record on the map."""
    accuracy = {(hare["source"], hare["source_id"]): hare["accuracy_m"] for hare in hares}
    kept, repeats = [], []
    for row in table:
        if row["used"] != "yes" or not row["date"][:4].isdigit() or int(row["date"][:4]) < 2000:
            continue
        latitude, longitude = float(row["latitude"]), float(row["longitude"])
        record = record_row("now", EXTRA_SOURCES[row["source"]], row["source_id"], row["date"], row["color"],
                            latitude, longitude, in_simulation_area(latitude, longitude), row["link"],
                            accuracy.get((row["source"], row["source_id"]), ""))
        twin = same_day_nearby(record, already)
        if twin:
            repeats.append({"map": "now", "source": record["source"], "source_id": row["source_id"],
                            "same_as": f"{twin['source']} {twin['source_id']}",
                            "why": f"same day, within {SAME_HARE_KM} km"})
        else:
            kept.append(record)
    return kept, repeats


def read_date(text):
    for form in DATE_FORMATS:
        try:
            return datetime.datetime.strptime(text.strip(), form).date()
        except ValueError:
            pass
    return None


def distance_km(first, second):
    north = (first["latitude"] - second["latitude"]) * 111.2
    east = (first["longitude"] - second["longitude"]) * 111.2 * math.cos(math.radians(first["latitude"]))
    return math.hypot(north, east)


def same_day_nearby(record, others):
    """Return the first of `others` recorded on the same day within a kilometer of `record`, if any."""
    day = read_date(record["date"])
    for other in others:
        if day and read_date(other["date"]) == day and distance_km(record, other) <= SAME_HARE_KM:
            return other
    return None


def catalog_number(row):
    """The number at the end of a GBIF catalog number, such as 91079 in MVZ:Mamm:91079."""
    numbers = re.findall(r"\d+", row["catalogNumber"])
    return str(int(numbers[-1])) if numbers else ""  # no leading zeros: GBIF pads 3210 to 03210


def mills_twin(specimen, mills):
    """Return the Mills record that lists this specimen, found by its institution and catalog number."""
    number = catalog_number(specimen)
    if not number or not specimen["institutionCode"]:
        return None
    number_in_text = re.compile(rf"(?<![\d.])0*{number}(?!\d)")
    for row in mills:
        if (specimen["institutionCode"].lower() in row["detail"].lower()
                and number_in_text.search(row["detail"])):
            return row
    return None


def count(rows, where):
    """Count the records of each source by color, for the whole region or only the simulation area."""
    counts = []
    for map_name, sources in SOURCES.items():
        for source in sources:
            group = [row for row in rows if (row["map"], row["source"]) == (map_name, source)
                     and (where == "region" or row["in_simulation_area"] == "yes")]
            colors = Counter(row["color"] for row in group)
            counts.append({"where": where, "map": map_name, "source": source,
                           **{color: colors[color] for color in COLORS}, "total": len(group),
                           "over_10_km": sum(row["location_flag"] == "over 10 km" for row in group),
                           "not_given": sum(row["location_flag"] == "not given" for row in group)})
    return counts


def style_of(row):
    """Outline a record whose source gives location estimates when the estimate is missing or over 10 km."""
    return "dashed" if row["location_flag"] != "10 km or better" and row["source_gives_estimate"] == "yes" else "solid"


def groups_of(records, nearby):
    """Group records that sit within `nearby` degrees of a group's first record and share a style."""
    groups = []
    for record in records:
        for group in groups:
            first = group[0]
            if (abs(record["latitude"] - first["latitude"]) <= nearby
                    and abs(record["longitude"] - first["longitude"]) <= nearby
                    and record["in_simulation_area"] == first["in_simulation_area"]
                    and style_of(record) == style_of(first)):
                group.append(record)
                break
        else:
            groups.append([record])
    return groups


def draw_records(axes, records, nearby):
    # Jones et al. chose hares of both colors on purpose, so they get a marker that cannot be read as a share.
    """Draw one map's records as circles (Mills, GBIF, iNaturalist) and squares (Jones et al.)."""
    jones = [row for row in records if row["source"] == JONES]
    for group in groups_of(jones, nearby):
        place = np.mean([(row["longitude"], row["latitude"]) for row in group], axis=0)
        # Under the circles and see-through, so a circle at the same place is never hidden.
        axes.scatter(*place, s=base.circle_size(len(group)), marker="s", color=JONES_FILL, alpha=0.7,
                     edgecolor=base.INK, linewidth=0.9, zorder=2.5)
    drawn = [row for row in records if row["color"] in ("white", "brown") and row["source"] != JONES]
    # Largest first, so a small circle is never hidden under a big one.
    for group in sorted(groups_of(drawn, nearby), key=len, reverse=True):
        place = np.mean([(row["longitude"], row["latitude"]) for row in group], axis=0)
        white = sum(row["color"] == "white" for row in group) / len(group)
        size = base.circle_size(len(group))
        edge = {"edgecolor": base.INK, "linewidth": 0.9, "zorder": 3,
                "linestyle": "--" if style_of(group[0]) == "dashed" else "-"}
        axes.scatter(*place, s=size, color=base.FILL["brown" if white < 1 else "white"], **edge)
        if 0 < white < 1:
            axes.scatter(*place, s=size, marker=base.slice_of_circle(white), color=base.FILL["white"], **edge)


def draw_land(axes, shorelines, extent):
    """Draw only the shorelines that reach this map, because the whole world is slow to draw."""
    south, north, west, east = extent
    nearby = [line for line in shorelines
              if line[:, 1].max() >= south and line[:, 1].min() <= north
              and line[:, 0].max() >= west and line[:, 0].min() <= east]
    outline = Outline.make_compound_path(*(Outline(line, closed=True) for line in nearby))
    axes.add_patch(PathPatch(outline, facecolor="#dcdacb", edgecolor="#8b8a80", linewidth=0.6))


def draw_pair(rows, counts, where, path, title, notes, dpi, shorelines):
    """Draw the then map and the now map side by side, with a table of counts under each."""
    if where == "region":
        extent, step, nearby, size = (base.SOUTH, base.NORTH, base.WEST, base.EAST), 5, 0.3, (13, 13.8)
        ratios = [8, 1.8]
    else:
        extent = (make_squares.SOUTH, make_squares.NORTH, make_squares.WEST, make_squares.EAST)
        step, nearby, size, ratios = 1, 0.15, (13, 9.6), [3.6, 1.8]
    south, north, west, east = extent

    figure = plt.figure(figsize=size, layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=ratios)
    # Room in inches for the title and legend above the maps and the notes below them.
    height = size[1]
    figure.get_layout_engine().set(rect=(0, 1.6 / height, 1, 1 - 2.6 / height), wspace=0.04)
    for column, map_name in enumerate(SOURCES):
        axes = figure.add_subplot(grid[0, column])
        base.set_up_axes(axes, south, north, west, east, step)
        draw_land(axes, shorelines, extent)
        group = [row for row in rows if row["map"] == map_name
                 and (where == "region" or row["in_simulation_area"] == "yes")]
        draw_records(axes, group, nearby)
        if where == "region":
            axes.add_patch(Rectangle((make_squares.WEST, make_squares.SOUTH),
                                     make_squares.EAST - make_squares.WEST,
                                     make_squares.NORTH - make_squares.SOUTH,
                                     fill=False, edgecolor=base.INK, linewidth=1.2, linestyle="--", zorder=2))
        drawn = sum(row["color"] in ("white", "brown") for row in group)
        axes.set_title(f"{MAP_TITLES[map_name]}: {len(group)} records, {drawn} drawn",
                       loc="left", color=base.INK, fontsize=11.5)
        draw_table(figure.add_subplot(grid[1, column]), [row for row in counts
                                                         if row["map"] == map_name and row["where"] == where])

    def circle(color, records, label):
        return plt.Line2D([], [], linestyle="", marker="o", markersize=base.circle_size(records) ** 0.5,
                          color=color, markeredgecolor=base.INK, markeredgewidth=0.9, label=label)

    figure.suptitle(title, x=0.012, y=0.985, ha="left", color=base.INK, fontsize=16)
    figure.legend(
        handles=[circle(base.FILL["white"], 3, "White in winter"), circle(base.FILL["brown"], 3, "Brown in winter"),
                 circle("#c9c8c0", 1, "1 record"), circle("#c9c8c0", 5, "5 records"),
                 circle("#c9c8c0", 10, "10 records (nearby ones share a circle)"),
                 plt.Line2D([], [], linestyle="", marker="s", markersize=base.circle_size(3) ** 0.5, color=JONES_FILL,
                            markeredgecolor=base.INK, markeredgewidth=0.9,
                            label="Jones et al. hares: both colors, chosen on purpose"),
                 Patch(facecolor="#c9c8c0", edgecolor=base.INK, linestyle="--",
                       label="Dashed: location over 10 km off, or no estimate")],
        loc="upper left", bbox_to_anchor=(0.005, 1 - 0.45 / height), ncols=4, frameon=False, fontsize=9.5,
        handletextpad=0.9, columnspacing=2.2)
    figure.text(0.012, 0.012, "\n".join(notes), color=base.INK, fontsize=9.5, linespacing=1.5, va="bottom")
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def notes_for(rows, repeats, where, extra_used):
    """The lines of small print under a figure: what the maps are, what is missing and what was left out."""
    shown = [row for row in rows if where == "region" or row["in_simulation_area"] == "yes"]
    photos = [row for row in shown if row["source"] == PHOTOS]
    missing = sum(row["color"] == "unlabeled" for row in photos)
    flagged = [row for row in shown if row["location_flag"] != "10 km or better"]
    flagged_with_estimate = [row for row in flagged if row["source_gives_estimate"] == "yes"]
    no_estimate = sum(row["source_gives_estimate"] == "no" for row in shown)
    repeated = len(repeats)
    return [
        "These are collected records, not a survey: they show where people recorded hares, "
        "not the brown share of hares.",
        (f"{missing} of {len(photos)} winter photo records have no label yet. They are counted as unlabeled "
         "and not drawn." if missing else f"All {len(photos)} winter photo records in this view have a label."),
        "White and brown records are drawn. Mixed, unclear, no hare and unlabeled records are only counted in the tables. "
        "Museum specimens record no coat color, so they count as unlabeled.",
        "Jones et al. 2018 picked hares of both colors on purpose, so their square shows that both lived there, "
        "not how common each was, and their hares are left out of the totals.",
        "Known limits of the Mills records: the then map keeps 19 records dated 1914-15 that may be "
        "from 2014-15, and 8 museum specimens that Mills lists twice.",
        f"{len(flagged_with_estimate)} records have a location estimate over 10 km or none (dashed). Mills et al. and "
        f"Jones et al. give no estimate for any of their {no_estimate} records here, so none is dashed.",
        f"Extra hares: only the {extra_used} marked as used in results/extra-records.csv. "
        f"{repeated} records listed by two sources are counted once (results/map-duplicates.csv).",
        "Records: Mills et al. 2018, GBIF (doi 10.15468/dl.j45pmh), iNaturalist, Jones et al. 2018. Coastline: Natural Earth.",
    ]


def draw_table(axes, counts):
    """Draw the table of counts under a map."""
    axes.axis("off")
    names = ["Source", *[color.capitalize() for color in COLORS], "Total"]
    cells = [[row["source"], *[row[color] for color in COLORS], row["total"]] for row in counts]
    # Jones et al. chose their hares to include both colors, so they stay out of the totals.
    others = [row for row in counts if row["source"] != JONES]
    cells.append(["All but Jones et al.", *[sum(row[color] for row in others) for color in COLORS],
                  sum(row["total"] for row in others)])
    table = axes.table(cellText=cells, colLabels=names, loc="upper center",
                       colWidths=[0.28] + [0.105] * 7, cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#c9c8c0")
        if column == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.04
        if row in (0, len(cells)):
            cell.set_text_props(fontweight="bold")


def main():
    """Gather every source's records, drop repeats, then draw the maps and save the counts."""
    results = PROJECT / "results"
    parser = argparse.ArgumentParser(description="Draw the then and now maps and count their records.")
    parser.add_argument("--records", type=Path, default=results / "records.csv")
    parser.add_argument("--gbif", type=Path, default=make_squares.PROJECT / "data" / "0007380-261214114630708.zip")
    parser.add_argument("--labels", type=Path, default=PROJECT / "labeling" / "winter-labels.csv")
    parser.add_argument("--extra", type=Path, default=results / "extra-records.csv")
    parser.add_argument("--extra-hares", type=Path, default=PROJECT / "records" / "extra-hares.csv")
    parser.add_argument("--squares", type=Path, default=results / "squares.csv")
    parser.add_argument("--output", type=Path, default=results)
    parser.add_argument("--dpi", type=int, default=180, help="sharpness of the figures; tests use less")
    options = parser.parse_args()

    shorelines = make_squares.read_coastline()
    mills = mills_rows(options.records)
    gbif, links = read_gbif(options.gbif)
    specimens, repeats = specimen_rows(gbif, mills)
    labels = {row["gbifID"]: row["label"] for row in read(options.labels)}
    photos, photo_repeats = photo_rows(gbif, links, labels, mills)
    repeats += photo_repeats
    rows = [row for row in mills if row["map"]] + specimens + photos
    extras, extra_repeats = extra_rows(read(options.extra), read(options.extra_hares), [r for r in rows if r["map"] == "now"])
    repeats += extra_repeats
    rows += extras
    flag_locations(rows, read(options.squares))
    options.output.mkdir(exist_ok=True)
    columns = ["map", "source", "source_id", "date", "color", "latitude", "longitude", "in_simulation_area",
               "square", "uncertainty_m", "location_flag", "source_gives_estimate", "detail"]
    save(options.output / "map-records.csv", rows, columns)
    counts = count(rows, "region") + count(rows, "simulation area")
    save(options.output / "map-counts.csv", counts,
         ["where", "map", "source", *COLORS, "total", "over_10_km", "not_given"])
    save(options.output / "map-duplicates.csv", repeats, ["map", "source", "source_id", "same_as", "why"])

    used = len(extras) + len(extra_repeats)
    draw_pair(rows, counts, "region", options.output / "then-and-now-maps.png",
              "Where white and brown winter hares were recorded, then and now",
              notes_for(rows, repeats, "region", used), options.dpi, shorelines)
    draw_pair(rows, counts, "simulation area", options.output / "then-and-now-maps-area.png",
              "Then and now inside the simulation area",
              notes_for(rows, repeats, "simulation area", used), options.dpi, shorelines)
    print(f"Saved the maps and tables in {options.output}")


if __name__ == "__main__":
    main()
