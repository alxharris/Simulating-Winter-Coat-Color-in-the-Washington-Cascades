"""Estimate the share of brown hares each square starts with, from the records before 1960.

Run from the project root, after snow/make_squares.py and records/clean_records.py:
  python records/starting_map.py
The map leaves out the 19 records dated 1914-15 that are probably from 2014-15.
It saves four files in results/:
  starting-map.csv             one row per square: brown share, brown variant frequency and group
  starting-map.png             the same, drawn as a map
  starting-map-score.csv       how well the map predicts records held out while it was built
  starting-map-without-19.csv  each square with and without those 19 records, for comparison

Needs the same two downloads as snow/make_squares.py, left zipped.
"""

import csv
import sys
from collections import Counter

import clean_records  # also lets Python find make_squares
import make_squares

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from rasterio.windows import Window

RESULTS = clean_records.PROJECT / "results"
MAP = RESULTS / "starting-map.csv"
FIGURE = RESULTS / "starting-map.png"
SCORE = RESULTS / "starting-map-score.csv"
COMPARISON = RESULTS / "starting-map-without-19.csv"

PREDICTORS = list(make_squares.LAYERS)  # snow_days, bio2 and bio3, as in Mills et al. 2018
MINIMUM_FREQUENCY = 0.0124  # the brown variant never starts rarer than this (measured in Montana)
MOSTLY_BROWN, MIXED, MOSTLY_WHITE = "mostly brown", "mixed area", "mostly white"
MIXED_FROM, MIXED_TO = 20, 80  # brown share, in percent; both ends count as mixed area

# Records closer together than this are held out together, so that a hare is never
# scored by a map built from its neighbors. 10 km is the width of a square. 50 km is
# a harder test: predicting places far from any record.
HOLD_OUT_KM = (10, 50)
ALL_RECORDS = "all records"
WITHOUT_19 = "without the 19"  # the map the project uses
KM_PER_DEGREE = 111.2


def read_table(path, made_by):
    if not path.exists():
        sys.exit(f"Missing {path}. Run this first: python {made_by}")
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def probably_misdated(record):
    """The 19 sightings dated 1914-15 that are probably from 2014-15."""
    return record["source"] == "Field observation NA" and record["year"] in ("1914", "1915")


def read_predictors(records):
    """Read snow and temperature at each record's location, from the map the squares came from.

    The Mills spreadsheet has its own values, but its snow does not match the map.
    """
    values = []
    with rasterio.open(f"/vsizip/{make_squares.MILLS_ZIP}/rasterstack4cov.tif") as raster:
        for record in records:
            row, column = raster.index(record["longitude"], record["latitude"])
            cell = raster.read(list(make_squares.LAYERS.values()),
                               window=Window(column, row, 1, 1), masked=True)
            values.append(cell.astype(float).filled(np.nan).ravel())
    values = np.array(values)
    assert np.isfinite(values).all(), "a record has no snow or temperature value"
    return values


def fit(predictors, brown):
    """Fit a logistic regression. Return a function that predicts the chance of brown, and the weights.

    The same kind of model as Mills et al. 2018: no interactions, no penalty.
    """
    average, spread = predictors.mean(axis=0), predictors.std(axis=0)

    def prepare(values):
        return np.column_stack([np.ones(len(values)), (values - average) / spread])

    inputs = prepare(predictors)
    weights = np.zeros(inputs.shape[1])
    for _ in range(100):  # Newton's method
        chance = 1 / (1 + np.exp(-inputs @ weights))
        curvature = inputs.T @ (inputs * (chance * (1 - chance))[:, None])
        step = np.linalg.solve(curvature, inputs.T @ (brown - chance))
        weights += step
        if np.abs(step).max() < 1e-10:
            break
    else:
        sys.exit("The starting map model did not settle on an answer.")

    def predict(values):
        return 1 / (1 + np.exp(-prepare(values) @ weights))

    return predict, dict(zip(PREDICTORS, weights[1:]))


def group_neighbors(records, km):
    """Number the records so that any two within `km`, directly or through others, match."""
    latitude = np.radians([record["latitude"] for record in records])
    longitude = np.radians([record["longitude"] for record in records])
    middle = (latitude[:, None] + latitude) / 2
    north_south = latitude[:, None] - latitude
    east_west = (longitude[:, None] - longitude) * np.cos(middle)
    near = np.degrees(np.hypot(north_south, east_west)) * KM_PER_DEGREE <= km

    groups = np.arange(len(records))
    while True:
        joined = np.array([groups[row].min() for row in near])
        if (joined == groups).all():
            return groups
        groups = joined


def predict_held_out(predictors, brown, groups):
    """Predict each group of records from a model built without it.

    The second result is the guess to beat: the share of the other records that are brown.
    """
    model, guess = np.empty(len(brown)), np.empty(len(brown))
    for group in np.unique(groups):
        held_out = groups == group
        predict, _ = fit(predictors[~held_out], brown[~held_out])
        model[held_out] = predict(predictors[held_out])
        guess[held_out] = brown[~held_out].mean()
    return model, guess


def score_map(name, records, predictors, brown):
    """Score the map on records held out in groups of neighbors, and on a no-map guess."""
    in_area = np.array([record["in_simulation_area"] == "yes" for record in records])
    rows = []
    for km in HOLD_OUT_KM:
        groups = group_neighbors(records, km)
        model, guess = predict_held_out(predictors, brown, groups)
        for place, chosen in (("region", np.full(len(records), True)), ("simulation area", in_area)):
            truth = brown[chosen]
            rows.append({
                "map": name,
                "held_out_km": km,
                "scored_in": place,
                "records": len(truth),
                "places": len(np.unique(groups[chosen])),
                "error": np.mean((model[chosen] - truth) ** 2),
                "error_of_guess": np.mean((guess[chosen] - truth) ** 2),
                "percent_correct": 100 * np.mean((model[chosen] > 0.5) == truth),
                "percent_correct_of_guess": 100 * np.mean((guess[chosen] > 0.5) == truth),
            })
    return rows


def group_of(brown_share):
    if brown_share > MIXED_TO:
        return MOSTLY_BROWN
    return MIXED if brown_share >= MIXED_FROM else MOSTLY_WHITE


def make_map(predict, squares):
    """Predict each square's brown share and brown variant frequency from its snow and temperature."""
    values = np.array([[float(square[name]) for name in PREDICTORS] for square in squares])
    rows = []
    for square, chance in zip(squares, predict(values)):
        # A brown hare needs two copies, so brown share is the frequency squared.
        frequency = max(chance ** 0.5, MINIMUM_FREQUENCY)
        brown_share = 100 * frequency ** 2
        rows.append({
            "square": square["square"],
            "row": int(square["row"]),
            "column": int(square["column"]),
            "brown_share": brown_share,
            "brown_variant_frequency": frequency,
            "group": group_of(brown_share),
        })
    return rows


def compare(with_19, without_19):
    """One row per square: the map from all records, the map without the 19 records, and the difference."""
    return [{
        "square": before["square"],
        "brown_share": before["brown_share"],
        "brown_share_without_19": after["brown_share"],
        "difference": after["brown_share"] - before["brown_share"],  # percentage points
        "group": before["group"],
        "group_without_19": after["group"],
    } for before, after in zip(with_19, without_19, strict=True)]


def save(path, rows):
    clean_records.save(path, [
        {name: round(float(value), 5) if isinstance(value, float) else value
         for name, value in row.items()} for row in rows])


def draw(starting_map, records, scores):
    """Draw the starting map and the records it was built from."""
    shares = np.full((make_squares.ROWS, make_squares.COLUMNS), np.nan)
    groups = shares.copy()
    order = [MOSTLY_WHITE, MIXED, MOSTLY_BROWN]
    for square in starting_map:
        place = square["row"] - 1, square["column"] - 1
        shares[place] = square["brown_share"]
        groups[place] = order.index(square["group"])

    browns = ["#faf3ea", "#e3c19b", "#c08a55", "#8f4a14", "#572a08"]
    three = [browns[0], "#d3a473", "#7a3d0f"]
    ink, left_out = clean_records.INK, "#dfe3e6"
    west, east = make_squares.WEST, make_squares.EAST
    south, north = make_squares.SOUTH, make_squares.NORTH
    edges = (np.linspace(west, east, make_squares.COLUMNS + 1),
             np.linspace(north, south, make_squares.ROWS + 1))

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 7.3), layout="constrained")
    figure.get_layout_engine().set(rect=(0, 0.17, 1, 0.75), wspace=0.06)
    for axes in (left, right):
        clean_records.set_up_axes(axes, south, north, west, east, 1)
        axes.set_facecolor(left_out)
    mesh = left.pcolormesh(*edges, shares, vmin=0, vmax=100, edgecolors="white", linewidth=0.4,
                           cmap=LinearSegmentedColormap.from_list("browns", browns))
    right.pcolormesh(*edges, groups, vmin=-0.5, vmax=2.5, edgecolors="white", linewidth=0.4,
                     cmap=ListedColormap(three))
    for axes in (left, right):
        for shoreline in make_squares.read_coastline():
            axes.plot(*shoreline.T, color=ink, linewidth=0.8)
    in_area = [record for record in records if record["in_simulation_area"] == "yes"]
    clean_records.draw_records(left, in_area, nearby=0.15)

    left.set_title(f"Brown share, with the {len(in_area)} records inside the area",
                   loc="left", color=ink, fontsize=11.5)
    right.set_title("The three groups used to judge the results", loc="left", color=ink, fontsize=11.5)
    bar = figure.colorbar(mesh, ax=left, location="bottom", shrink=0.7, aspect=35, pad=0.04)
    bar.set_label("Estimated brown share (%). Circles: white and brown records, larger for more.",
                  color=ink)
    bar.outline.set_visible(False)
    count = Counter(square["group"] for square in starting_map)
    right.legend(
        handles=[Patch(facecolor=three[0], edgecolor="#8b8a80", label=f"Mostly white, under {MIXED_FROM}% ({count[MOSTLY_WHITE]})"),
                 Patch(facecolor=three[1], edgecolor="#8b8a80", label=f"Mixed area, {MIXED_FROM}-{MIXED_TO}% ({count[MIXED]})"),
                 Patch(facecolor=three[2], edgecolor="#8b8a80", label=f"Mostly brown, over {MIXED_TO}% ({count[MOSTLY_BROWN]})"),
                 Patch(facecolor=left_out, edgecolor="#8b8a80", label="Left out, mostly water")],
        loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2, frameon=False, fontsize=10)
    region, area = (next(
        row for row in scores if row["map"] == WITHOUT_19
        and row["held_out_km"] == HOLD_OUT_KM[0] and row["scored_in"] == place)
        for place in ("region", "simulation area"))
    figure.suptitle("Estimated share of brown hares in each square at the start, 1950",
                    x=0.012, y=0.985, ha="left", color=ink, fontsize=16)
    figure.text(
        0.012, 0.018,
        f"An estimate from {len(records)} records collected before 1960 across the Pacific Northwest, "
        "not a survey. Built from snow duration and two temperature measures.\n"
        "Leaves out 19 records dated 1914-15 that are probably from 2014-15.\n"
        f"Held-out records predicted correctly: {region['percent_correct']:.0f}% across the region "
        f"({region['percent_correct_of_guess']:.0f}% by always guessing brown), and "
        f"{area['percent_correct']:.0f}% inside this area ({area['percent_correct_of_guess']:.0f}% by guessing). "
        "Edges between groups are approximate.\n"
        "Records and climate: Mills et al. 2018. Coastline: Natural Earth.",
        color=ink, fontsize=10, linespacing=1.5)
    figure.savefig(FIGURE, dpi=180)
    plt.close(figure)


def main():
    """Fit the starting map to the records before 1960, score it and save the files."""
    for download in (make_squares.MILLS_ZIP, make_squares.COAST_ZIP):
        if not download.exists():
            sys.exit(f"Missing download: {download}. README.md says where to get it.")
    squares = read_table(make_squares.TABLE, "snow/make_squares.py")
    records = [record for record in read_table(clean_records.RECORDS, "records/clean_records.py")
               if record["period"] == clean_records.THEN]
    for record in records:
        for name in ("latitude", "longitude"):
            record[name] = float(record[name])
    assert all(int(record["year"]) < 1960 for record in records), "a recent record got in"

    predictors = read_predictors(records)
    brown = np.array([record["color"] == "brown" for record in records], dtype=float)
    kept = np.array([not probably_misdated(record) for record in records])
    assert (~kept).sum() == 19, "expected 19 records that are probably misdated"

    maps, scores, used_by = [], [], {}
    for name, chosen in ((ALL_RECORDS, np.full(len(records), True)), (WITHOUT_19, kept)):
        used = [record for record, wanted in zip(records, chosen) if wanted]
        used_by[name] = used
        predict, weights = fit(predictors[chosen], brown[chosen])
        maps.append(make_map(predict, squares))
        scores += score_map(name, used, predictors[chosen], brown[chosen])
        effects = ", ".join(f"{key} {value:+.2f}" for key, value in weights.items())
        print(f"Map from {len(used)} records ({name}). Groups: {dict(Counter(row['group'] for row in maps[-1]))}")
        print(f"  Effect on brown of a typical difference in each measure (log odds): {effects}")
    with_19, starting_map = maps
    comparison = compare(with_19, starting_map)

    save(MAP, starting_map)
    save(SCORE, scores)
    save(COMPARISON, comparison)
    draw(starting_map, used_by[WITHOUT_19], scores)

    print("\nScores on held-out records (error: 0 is perfect, lower is better)")
    for row in scores:
        print(f"  {row['map']:<15}{row['held_out_km']:>3} km, {row['scored_in']:<16}{row['records']:>3} records: "
              f"error {row['error']:.3f} (guess {row['error_of_guess']:.3f}), "
              f"correct {row['percent_correct']:.0f}% (guess {row['percent_correct_of_guess']:.0f}%)")
    difference = np.array([row["difference"] for row in comparison])
    moved = sum(row["group"] != row["group_without_19"] for row in comparison)
    print(f"\nWithout the 19 records, brown share differs by {difference.mean():+.1f} points on average "
          f"({difference.min():+.1f} to {difference.max():+.1f}), and {moved} of {len(comparison)} squares change group.")
    print(f"Saved {MAP}, {FIGURE}, {SCORE} and {COMPARISON}")


if __name__ == "__main__":
    main()
