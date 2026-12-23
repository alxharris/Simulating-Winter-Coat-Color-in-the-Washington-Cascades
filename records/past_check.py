"""Check the simulated today against real hares.

Run from the project root, after the real-area-to-today runs and records/draw_maps.py:
  python records/past_check.py
It reads results/real-area-to-today.csv.gz, results/map-records.csv and results/starting-map.csv,
and saves in results/:
  past-check.csv          one row per score: which records, which year, which predictor
  past-check-records.csv  one row per recent record: scored or left out, and why
  past-check.png          the comparison

The error is the average squared difference between the predicted chance of brown (brown share / 100)
and each hare's color (1 brown, 0 white). Lower is better.
"""

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from draw_maps import distance_km, read_date, save  # the same distances, date formats and tables as the maps

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"
GUESS = "no change since 1950"
TODAY = 2026
FIRST_YEAR = 2000  # "now" means since 2000
CLOSE_ENOUGH_M = 5000  # the rule for extra records, applied to every record
PLACE_KM = 10  # hares closer than this are one place
SEED = 17
TRAPPING_SQUARES = ("O13", "O14")  # Mills trapping sites, winter 2014-15


def is_jones(record):
    """Chosen for similar numbers of each color, so not a brown share."""
    return record["source"].startswith("Jones")


def is_mills_trapping(record):
    """May be the same hares as the 19 records dated 1914-15, left out of the starting map."""
    return (record["source"].startswith("Mills") and record["winter"] == 2015
            and record["square"] in TRAPPING_SQUARES)


RECORD_SETS = {
    "main": lambda r: not is_jones(r),
    "with Jones": lambda r: True,
    "without Mills 2014-15 trapping": lambda r: not is_jones(r) and not is_mills_trapping(r),
}


def rows_of(path):
    """Each row of a table, one at a time: the runs table is too large to hold whole."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def read(path):
    return list(rows_of(path))


def winter_of(date):
    """A winter is named after the year it ends in, so a December hare counts toward the next year."""
    day = read_date(date)
    if day is None:
        return None
    return day.year + 1 if day.month == 12 else day.year


def why_not(record):
    """Why a recent record in the simulation area is not scored, or "" if it is."""
    if record["color"] not in ("white", "brown"):
        return f"labeled {record['color']}"
    if record["winter"] is None:
        return "date not readable"
    if record["winter"] < FIRST_YEAR:
        return f"seen before {FIRST_YEAR}"
    if record["winter"] > TODAY:
        return f"its winter, {record['winter']}, is after the last simulated year, {TODAY}"
    if record["uncertainty_m"] and float(record["uncertainty_m"]) > CLOSE_ENOUGH_M:
        return f"location known only to within {float(record['uncertainty_m']) / 1000:.0f} km"
    if not record["square"]:
        return "no square"
    return ""


def model_shares(path, wanted):
    """{(setup, square, year): {run: brown share}} for the (square, year) pairs in `wanted`."""
    shares = {}
    for row in rows_of(path):
        key = (row["square"], int(row["year"]))
        if key in wanted:
            shares.setdefault((row["settings"], *key), {})[int(row["run"])] = float(row["brown_share"])
    return shares


def places_of(records):
    """Number each record's place: records linked by chains of distances under PLACE_KM share one."""
    points = [{"latitude": float(r["latitude"]), "longitude": float(r["longitude"])} for r in records]
    place = list(range(len(records)))

    def root(i):
        while place[i] != i:
            i = place[i]
        return i

    for i in range(len(points)):
        for j in range(i):
            if distance_km(points[i], points[j]) < PLACE_KM:
                place[root(i)] = root(j)
    roots = sorted({root(i) for i in range(len(points))})
    return np.array([roots.index(root(i)) for i in range(len(points))])


def resample_places(places, resamples, rng):
    """A (resamples x records) array: how many times each record is drawn when whole places are."""
    count = places.max() + 1
    drawn = rng.integers(0, count, size=(resamples, count))
    times = np.stack([np.bincount(row, minlength=count) for row in drawn])
    return times[:, places]


def predictions(shares, setup, places):
    """A (records x repeats) array of predicted chances of brown, for each record's (square, year)."""
    by_run = [shares[setup, square, year] for square, year in places]
    runs = sorted(by_run[0])
    assert all(sorted(r) == runs for r in by_run), f"{setup}: not every repeat has every square and year"
    return np.array([[r[run] / 100 for run in runs] for r in by_run])


def score(predicted, guess, brown, places, weights):
    """The error of each repeat, as its median, lowest and highest, then 95% ranges from resampling places.

    Within each resample the error is the median of the repeats, so the ranges show where the hares
    were found, not chance in the simulation. The difference is the model's error minus the guess's.
    """
    squared, guessed = (predicted - brown[:, None]) ** 2, (guess - brown[:, None]) ** 2
    errors = squared.mean(axis=0)
    resampled = np.median(weights @ squared, axis=1) / weights.sum(axis=1)
    differences = resampled - (weights @ guessed)[:, 0] / weights.sum(axis=1)

    def rounded(value):
        return round(float(value), 4)

    return {"hares": len(brown), "brown_hares": int(brown.sum()), "places": int(places.max()) + 1,
            "repeats": len(errors), "error": rounded(np.median(errors)),
            "error_lowest": rounded(errors.min()), "error_highest": rounded(errors.max()),
            "places_low": rounded(np.percentile(resampled, 2.5)),
            "places_high": rounded(np.percentile(resampled, 97.5)),
            "difference": rounded(np.median(errors) - guessed.mean()),
            "difference_low": rounded(np.percentile(differences, 2.5)),
            "difference_high": rounded(np.percentile(differences, 97.5)),
            "beats_guess_in": rounded(np.mean(differences < 0))}


def notes_on(record):
    """Doubts that do not leave a record out, so they can be counted."""
    notes = []
    day = read_date(record["date"])
    if day and day.month == 3:
        notes.append("seen in March, when the spring molt may have begun")
    if day and (day.month, day.day) == (1, 1):
        notes.append("dated 1 January, which may be a placeholder")
    if not record["uncertainty_m"]:
        notes.append("no location estimate")
    return "; ".join(notes)


MODEL_COLOR, GUESS_COLOR = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated defaults)
TEXT, MUTED = "#191919", "#666666"
SET_TITLES = {"main": "Main: Jones hares left out",
              "with Jones": "With the 10 Jones hares",
              "without Mills 2014-15 trapping": "Without the 14 Mills trapping hares"}

SET_NOTES = {"without Mills 2014-15 trapping": "; 4 white photo hares"}


def label_of(predictor):
    if predictor == GUESS:
        return "No change since 1950"
    _, cost, _, movement = predictor.split("-")
    return f"{cost}% cost, movement {movement}"


def draw(rows, path):
    """One panel per set of records, scored against the winter each hare was seen."""
    sets = list(RECORD_SETS)
    figure, axes = plt.subplots(1, len(sets), figsize=(12, 5.2), sharey=True)
    for axis, set_name in zip(axes, sets):
        chosen = [r for r in rows if r["records"] == set_name and r["year"] == "year seen"]
        for y, row in enumerate(chosen):
            color = GUESS_COLOR if row["predictor"] == GUESS else MODEL_COLOR
            axis.plot([row["error_lowest"], row["error_highest"]], [y, y], color=color, linewidth=6,
                      solid_capstyle="round")
            axis.plot(row["error"], y, "o", markersize=8, color=color, markeredgecolor="white",
                      markeredgewidth=1.5)
            axis.annotate(f"{row['error']:.3f}", (row["error"], y), xytext=(0, 7),
                          textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        axis.axvline(0.25, color=MUTED, linewidth=1, linestyle="--")
        first, models = chosen[0], [r for r in chosen if r["predictor"] != GUESS]
        low = min(r["difference_low"] for r in models)
        high = max(r["difference_high"] for r in models)
        axis.set_title(f"{SET_TITLES[set_name]}\n{first['hares']} hares ({first['brown_hares']} brown), "
                       f"{first['places']} places{SET_NOTES.get(set_name, '')}\n"
                       f"Model minus guess: {low:+.2f} to {high:+.2f} (95%, places)",
                       fontsize=9.5, color=TEXT, loc="left")
        axis.set_yticks(range(len(chosen)), [label_of(r["predictor"]) for r in chosen], fontsize=9)
        axis.set_xlim(-0.02, 0.65)
        axis.set_xlabel("Error: average squared difference (lower is better)", fontsize=9, color=MUTED)
        axis.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=MUTED, length=0)
    axes[0].invert_yaxis()
    figure.suptitle("The simulation does worse than assuming nothing changed since 1950:\n"
                    "it loses brown hares where 9 of 14 trapped hares in 2014-15 were brown",
                    x=0.01, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    figure.text(0.01, 0.01,
                "Dot: median error of 20 repeats; bar: lowest to highest repeat (often hidden by the dot). "
                "Dashed line: 0.25, the error of saying 50% for every hare.\n"
                "Places: hares within 10 km are one place, resampled whole 10,000 times. Each hare is compared with "
                "the simulated winter it was seen in; against 2026 every error moves by under 0.01.\n"
                "Recent records were not collected at random. Blue: simulation. Orange: the guess.",
                fontsize=8, color=MUTED, va="bottom")
    figure.tight_layout(rect=(0, 0.09, 1, 0.94))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    """Score the saved runs against recent hare records and save the tables and figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RESULTS / "real-area-to-today.csv.gz")
    parser.add_argument("--records", type=Path, default=RESULTS / "map-records.csv")
    parser.add_argument("--starting-map", type=Path, default=RESULTS / "starting-map.csv")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()

    listed = [r for r in read(args.records) if r["map"] == "now" and r["in_simulation_area"] == "yes"]
    starting = {row["square"]: float(row["brown_share"]) for row in read(args.starting_map)}
    for record in listed:
        record["winter"] = winter_of(record["date"])
        record["why_not"] = why_not(record)
        record["scored"] = "no" if record["why_not"] else "yes"
        record["notes"] = notes_on(record)
    records = [r for r in listed if r["scored"] == "yes"]
    year_rules = {"year seen": lambda r: r["winter"], str(TODAY): lambda r: TODAY}
    wanted = {(r["square"], year(r)) for r in records for year in year_rules.values()}
    shares = model_shares(args.runs, wanted)
    setups = sorted({setup for setup, _, _ in shares})

    rows = []
    for set_name, keep in RECORD_SETS.items():
        chosen = [r for r in records if keep(r)]
        brown = np.array([r["color"] == "brown" for r in chosen], dtype=float)
        guess = np.array([[starting[r["square"]] / 100] for r in chosen])
        places = places_of(chosen)
        weights = resample_places(places, args.resamples, np.random.default_rng(SEED))
        for rule, year in year_rules.items():
            predictors = {GUESS: guess}
            for setup in setups:
                predictors[setup] = predictions(shares, setup, [(r["square"], year(r)) for r in chosen])
            for name, predicted in predictors.items():
                row = {"records": set_name, "year": rule, "predictor": name,
                       **score(predicted, guess, brown, places, weights)}
                if name == GUESS:  # compared with itself
                    row.update(difference="", difference_low="", difference_high="", beats_guess_in="")
                rows.append(row)
        if set_name == "with Jones":  # every scored record: its place and what each predictor said
            for record, place in zip(chosen, places):
                record["place"] = int(place) + 1
                record["starting_brown_share"] = starting[record["square"]]
                for setup in setups:
                    by_run = shares[setup, record["square"], record["winter"]]
                    record[setup] = round(float(np.median(list(by_run.values()))), 2)

    args.out.mkdir(parents=True, exist_ok=True)
    columns = ["source", "source_id", "date", "color", "square", "uncertainty_m", "location_flag",
               "winter", "scored", "why_not", "notes", "place", "starting_brown_share", *setups]
    save(args.out / "past-check-records.csv", [{c: r.get(c, "") for c in columns} for r in listed], columns)
    save(args.out / "past-check.csv", rows, list(rows[0]))
    draw(rows, args.out / "past-check.png")


if __name__ == "__main__":
    main()
