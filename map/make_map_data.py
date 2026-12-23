"""Shrink a results table into the small files the map page loads.

    python map/make_map_data.py results/example-set.csv.gz --sample
    python map/make_map_data.py results/all-runs.csv.gz --today 2026

Reads only the results table, never the simulation. For every setup it averages the runs and
saves one file in map/data/. The page loads the squares and the first setup at once and every
other setup only when it is chosen, so a visit stays small even with all 18 setups.

Files written to map/data/ (every one is a script, so the page also opens by double-clicking
index.html, where browsers refuse to read plain data files):
    manifest.js      title, whether these are samples, today's year, the choices (every setting
                     that differs between setups) and the list of setups
    squares.js       each square's name, row and column
    records.js       hare records counted per square (null if the --records file is not found)
    setup-<id>.js    per square and year: mean brown share and mean number of hares
    spread-<id>.js   per square and year: lowest and highest brown share across runs. Not
                     loaded at first; kept apart so the first visit carries half as much

Numbers are saved as base64 of 16-bit little-endian whole numbers, in square-major order
(all years of the first square, then the second, ...). Brown share is in tenths of a percentage
point (0 to 1000). Hares are rounded to whole hares. 65535 means no value.

A run with no hares left in a square has no brown share (run.py leaves it blank). Brown share
is averaged over only the runs that still have hares there, and the number of hares over all
runs, so a square that died out in some runs is not pulled toward white. A square that died
out in every run has brown share 65535 and 0 hares.

The choices are found, not written down: any column of the table that is the same within a setup
but differs between setups becomes a choice on the page. A new setting, such as a lower cost for
brown hares on snow, or a snow future, therefore appears on the page when it appears in the table.
KNOWN_CHOICES below only gives the familiar ones a title and a plain-language explanation.

Hare records come from results/map-records.csv (records/draw_maps.py). They are counted per square,
source and color, so the page never holds one hare's exact place and no photo is republished.

The table is read in chunks, so the real table of about 34 million rows needs little memory.
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = 65535
CHUNK_ROWS = 1_000_000
BASE_READ = ["settings", "square", "row", "column", "year", "brown_share", "hares"]
PROJECT = Path(__file__).resolve().parent.parent

# Columns that describe a square, a year, a run or an outcome, never a choice of setup.
NOT_CHOICES = {
    "square", "row", "column", "year", "run", "seed", "settings", "starting_hares",
    "starting_brown_share", "snowy_winter_weeks", "birth_adjustment", "young_born_per_female",
    "births_realistic", "brown_share", "hares", "brown_variant_frequency",
    "young_weaned", "young_left", "young_arrived", "young_survivors",
}

# Titles and plain explanations for familiar choices (wording follows GLOSSARY.md).
# Any other choice is shown with its column name made readable, and no explanation.
KNOWN_CHOICES = {
    "mismatch_cost": (
        "Mismatch cost",
        "How much one week of camouflage mismatch lowers a hare's chance of surviving that week. "
        "Mismatch is a white coat on bare ground or a brown coat on snow. We do not know the true "
        "cost, so we try several."),
    "snow_future": (
        "Snow future",
        "One of the paths snow could take after today. It changes only the years after today; the "
        "past is the same in every snow future."),
    "movement": (
        "Movement",
        "Whether young hares settle and breed in a neighboring square, bringing their gene "
        "variants with them. Off means every square is on its own."),
    "movement_rate": (
        "Movement rate",
        "The share of young hares that settle in a neighboring square each year, when movement is on."),
}
GENERIC_HELP = ("A setting that differs between the saved setups. The report explains what it means "
                "and how its values were chosen.")
CHOICE_ORDER = ["mismatch_cost", "snow_future", "movement"]

LAYERS = [
    {"id": "then", "label": "Then records", "detail": "before 1960"},
    {"id": "now", "label": "Now records", "detail": "since 2000"},
]
KNOWN_COLORS = {"white", "brown", "mixed", "unclear", "no hare", "unlabeled"}

# Rows are summed into per-(setup, square, year) totals, which can be merged chunk by chunk.
KEYS = ["setup", "square", "year"]
COMBINE = dict(
    row=("row", "first"), column=("column", "first"),
    brown_sum=("brown_sum", "sum"), brown_runs=("brown_runs", "sum"),
    brown_low=("brown_low", "min"), brown_high=("brown_high", "max"),
    hares_sum=("hares_sum", "sum"), runs=("runs", "sum"),
)


def clean(value):
    """A value that can go into JSON: no numpy types, and a blank cell is None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value.item() if hasattr(value, "item") else value


def read_totals(table):
    """Return one row per setup, square and year with the sums needed for the averages,
    and the value each setting column takes in each setup. A setup is the table's `settings`
    name, plus the snow future when the table has one ("snow-severe-cost-1-movement-off")."""
    header = list(pd.read_csv(table, nrows=0).columns)
    missing = [c for c in BASE_READ if c not in header]
    if missing:
        sys.exit(f"{table} has no column {', '.join(missing)}")
    candidates = [c for c in header if c not in NOT_CHOICES]
    split = "snow_future" in header
    seen = {c: set() for c in candidates}      # (setup, value) pairs per candidate column
    totals = None
    for chunk in pd.read_csv(table, usecols=BASE_READ + candidates, chunksize=CHUNK_ROWS):
        # The same setup name is run once per snow future, so the future is part of the setup.
        chunk["setup"] = ("snow-" + chunk["snow_future"].astype(str) + "-" + chunk["settings"]) if split else chunk["settings"]
        for c in candidates:
            for setup, value in chunk[["setup", c]].drop_duplicates().itertuples(index=False):
                seen[c].add((setup, clean(value)))
        part = chunk.groupby(KEYS, sort=False).agg(
            row=("row", "first"), column=("column", "first"),
            brown_sum=("brown_share", "sum"),      # blank (no hares left) counts as nothing
            brown_runs=("brown_share", "count"),   # runs that still had hares
            brown_low=("brown_share", "min"), brown_high=("brown_share", "max"),
            hares_sum=("hares", "sum"), runs=("hares", "size"),
        )
        totals = part if totals is None else (
            pd.concat([totals, part]).groupby(level=KEYS, sort=False).agg(**COMBINE))
    if totals is None:
        sys.exit(f"{table} has no rows")
    return totals.reset_index(), setting_values(seen)


def setting_values(seen):
    """{column: {setup: value}} for every column that is one value within a setup and differs
    between setups. A column that varies inside a setup describes something else (such as a
    square), and one that is the same everywhere is not a choice."""
    values = {}
    for column, pairs in seen.items():
        by_setup = {}
        for setup, value in pairs:
            by_setup.setdefault(setup, []).append(value)
        if any(len(v) > 1 for v in by_setup.values()):
            continue
        per_setup = {setup: v[0] for setup, v in by_setup.items()}
        if len({repr(v) for v in per_setup.values()}) > 1:
            values[column] = per_setup
    return without_copies(values)


def without_copies(values):
    """Drop a setting that takes the same value as an earlier one in every setup (the brown
    hares' cost equals the mismatch cost until a setup separates them): the page would offer
    combinations that were never run. KNOWN_CHOICES and CHOICE_ORDER decide which one stays."""
    order = [c for c in CHOICE_ORDER if c in values] + [c for c in values if c not in CHOICE_ORDER]
    kept = {}
    for column in order:
        copy = any(all(repr(values[column][s]) == repr(values[other][s]) for s in values[column])
                   for other in kept)
        if not copy:
            kept[column] = values[column]
    return kept


def sort_key(value):
    """Blank first, then numbers by size, then text alphabetically."""
    if value is None:
        return (0, 0, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (1, value, "")
    return (2, 0, str(value))


def value_label(column, value):
    if value is None:
        return "Not set"
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, (int, float)):
        return f"{value:g}%" if column in ("mismatch_cost", "movement_rate") or column.endswith("_cost") else f"{value:g}"
    text = str(value).replace("_", " ")
    return text[:1].upper() + text[1:]


def title_of(column):
    if column in KNOWN_CHOICES:
        return KNOWN_CHOICES[column][0]
    text = column.replace("_", " ")
    return text[:1].upper() + text[1:]


def build_choices(values):
    """The choices the page shows, each with its options, from the setting columns found."""
    order = [c for c in CHOICE_ORDER if c in values] + [c for c in values if c not in CHOICE_ORDER]
    choices = []
    for column in order:
        options = sorted({repr(v): v for v in values[column].values()}.values(), key=sort_key)
        choices.append({
            "key": column, "title": title_of(column),
            "help": KNOWN_CHOICES.get(column, ("", GENERIC_HELP))[1],
            "options": [{"value": o, "label": value_label(column, o)} for o in options]})
    return choices


def read_records(path):
    """Hare records counted per layer, square, source and color. Returns the data for records.js,
    or None if the file does not exist."""
    if not path.exists():
        return None
    table = pd.read_csv(path)
    table["color"] = table["color"].where(table["color"].isin(KNOWN_COLORS), "unlabeled")
    # A location is uncertain only if the source gave an estimate and it is not within 10 km.
    table["uncertain"] = (table["source_gives_estimate"] == "yes") & (table["location_flag"] != "10 km or better")
    table["placed"] = table["square"].notna()
    layers = []
    for layer in LAYERS:
        rows = table[table["map"] == layer["id"]]
        placed = rows[rows["placed"]]
        known = placed["color"].isin(["white", "brown"])
        layers.append({**layer, "inArea": len(placed), "knownColor": int(known.sum()),
                       "outside": len(rows) - len(placed)})
    placed = table[table["placed"] & table["map"].isin([l["id"] for l in LAYERS])]
    counts = (placed.groupby(["map", "square", "source", "color"])
              .agg(n=("uncertain", "size"), uncertain=("uncertain", "sum")).reset_index())
    return {"layers": layers, "rows": [
        {"layer": r["map"], "square": r["square"], "source": r["source"], "color": r["color"],
         "n": int(r["n"]), "uncertain": int(r["uncertain"])} for _, r in counts.iterrows()]}


def tenths(percent):
    """Percent to whole tenths. The sums are rounded to 6 places first, so a value that sits
    exactly on a tie (x.x5) rounds the same way in every file: the same past in each snow future
    would otherwise differ by 0.1 point from floating-point noise."""
    return np.rint(np.round(percent * 10, 6))


def encode(values):
    return base64.b64encode(values.astype("<u2").tobytes()).decode("ascii")


def script(call, *arguments):
    """One line of JavaScript that hands its data to the page."""
    return f"HareMap.{call}(" + ",".join(json.dumps(a, separators=(",", ":")) for a in arguments) + ");\n"


def label(choices, setting):
    """Words for a setup, such as "Mismatch cost: 1%; Movement: Off"."""
    parts = []
    for choice in choices:
        option = next(o for o in choice["options"] if o["value"] == setting[choice["key"]])
        parts.append(f"{choice['title']}: {option['label']}")
    return "; ".join(parts) or "the only setup"


def main():
    """Turn a joined results table into the map page's data files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("table", type=Path, help="joined results table, such as results/example-set.csv.gz")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data",
                        help="folder for the page's data files (default: map/data)")
    parser.add_argument("--sample", action="store_true",
                        help="mark the results as samples; the page then says so everywhere")
    parser.add_argument("--today", type=int, default=2026,
                        help="the year the past ends and the future begins (default: 2026, the last winter of past snow)")
    parser.add_argument("--default", help="the setup shown first (default: the first, in alphabetical order)")
    parser.add_argument("--records", type=Path, default=PROJECT / "results" / "map-records.csv",
                        help="hare records to show on the map (default: results/map-records.csv; "
                             "left out if the file does not exist)")
    parser.add_argument("--title", default="Hares on a Melting Map")
    args = parser.parse_args()

    totals, values = read_totals(args.table)
    choices = build_choices(values)

    squares = (totals[["square", "row", "column"]].drop_duplicates("square")
               .sort_values(["row", "column"]).reset_index(drop=True))
    square_number = {name: i for i, name in enumerate(squares["square"])}
    years = np.arange(totals["year"].min(), totals["year"].max() + 1)
    if args.today < years[0] or args.today > years[-1]:
        sys.exit(f"--today {args.today} is outside the years in the table ({years[0]} to {years[-1]})")

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.js"):
        old.unlink()  # a smaller set of setups must not leave old files behind

    setups = []
    for setup, rows in totals.groupby("setup", sort=True):
        shape = (len(squares), len(years))
        brown, low, high, hares = (np.full(shape, MISSING, dtype=np.int64) for _ in range(4))
        at = (rows["square"].map(square_number).to_numpy(), (rows["year"] - years[0]).to_numpy())
        alive = (rows["brown_runs"] > 0).to_numpy()   # some run still had hares here
        at_alive = (at[0][alive], at[1][alive])
        brown[at_alive] = tenths(rows["brown_sum"][alive] / rows["brown_runs"][alive])
        low[at_alive] = tenths(rows["brown_low"][alive])
        high[at_alive] = tenths(rows["brown_high"][alive])
        hares[at] = np.rint(rows["hares_sum"] / rows["runs"])
        repeats = int(rows["runs"].max())
        setting = {c["key"]: values[c["key"]][setup] for c in choices}
        setups.append({"id": setup, "label": label(choices, setting), "settings": setting, "repeats": repeats})
        (args.out / f"setup-{setup}.js").write_text(script("setup", setup, {
            "repeats": repeats, "brown": encode(brown), "hares": encode(hares)}))
        (args.out / f"spread-{setup}.js").write_text(script("spread", setup, {
            "low": encode(low), "high": encode(high)}))

    default = args.default or setups[0]["id"]
    if default not in {s["id"] for s in setups}:
        sys.exit(f"--default {default} is not one of the setups: {', '.join(s['id'] for s in setups)}")

    (args.out / "squares.js").write_text(script("squares", {
        "ids": squares["square"].tolist(), "rows": squares["row"].tolist(),
        "columns": squares["column"].tolist()}))
    (args.out / "manifest.js").write_text(script("manifest", {
        "title": args.title, "sample": args.sample, "today": args.today,
        "firstYear": int(years[0]), "lastYear": int(years[-1]),
        "default": default,
        "choices": choices,
        "setups": setups}))
    # Always written, so the page never asks for a missing file. null means no records yet.
    (args.out / "records.js").write_text(script("records", read_records(args.records)))
    size = sum(f.stat().st_size for f in args.out.glob("*.js"))
    print(f"Saved {len(setups)} setups, {len(choices)} choices, {len(squares)} squares, {len(years)} years "
          f"in {args.out} ({size / 1e3:.0f} kB in all)")


if __name__ == "__main__":
    main()
