"""List the extra hares found outside Mills and GBIF, and say which ones the past check can use.

Run from the project root:  python records/extra_records.py
It saves results/extra-records.csv, with one row per extra hare.

Needs results/squares.csv (snow/make_squares.py) and the labels from
labeling/label_photos.py --extra. Nothing here changes results/records.csv.
"""

import argparse
import csv
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
HARES = PROJECT / "records" / "extra-hares.csv"
SQUARES = PROJECT / "results" / "squares.csv"
LABELS = PROJECT / "labeling" / "extra-labels.csv"
OUTPUT = PROJECT / "results" / "extra-records.csv"

WINTER_MONTHS = {"12", "01", "02", "03"}  # the Mills winter, 1 December to 31 March
LARGEST_ERROR = 5000  # meters, half the width of a square


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def square_of(hare, squares):
    """Return the name of the square that holds this hare, or nothing if that is not known."""
    if not hare["latitude"] or float(hare["accuracy_m"] or 0) > LARGEST_ERROR:
        return ""
    latitude, longitude = float(hare["latitude"]), float(hare["longitude"])
    for square in squares:
        if (float(square["south"]) < latitude <= float(square["north"])
                and float(square["west"]) <= longitude < float(square["east"])):
            return square["square"]
    return ""


def why_not(hare, square):
    """Return why this hare cannot be used, or nothing if it can."""
    if hare["leave_out"]:
        return hare["leave_out"]
    if not hare["color"]:
        return "not labeled yet"
    if hare["color"] not in ("white", "brown"):
        return f"labeled {hare['color']}"
    if not hare["latitude"]:
        return "no location"
    if hare["date"][5:7] not in WINTER_MONTHS:
        return "not from December to March"
    if float(hare["accuracy_m"] or 0) > LARGEST_ERROR:
        return "location not precise enough for one square"
    if not square:
        return "not in a square the simulation uses"
    return ""


def make_table(hares, squares, labels):
    """Put each extra hare in its square and say whether the past check can use it."""
    for hare in hares:
        hare["color"] = hare["color"] or labels.get(hare["source_id"], "")
    rows = []
    for hare in hares:
        square = square_of(hare, squares)
        reason = why_not(hare, square)
        rows.append({
            "source": hare["source"],
            "source_id": hare["source_id"],
            "date": hare["date"],
            "color": hare["color"],
            "latitude": hare["latitude"],
            "longitude": hare["longitude"],
            "square": square,
            "used": "no" if reason else "yes",
            "why_not": reason,
            "license": hare["license"],
            "link": hare["link"],
        })
    # One hare counts once: a second record of it is used only if the first cannot be.
    used = {row["source_id"] for row in rows if row["used"] == "yes"}
    for hare, row in zip(hares, rows):
        if row["used"] == "yes" and hare["repeat_of"] in used:
            row["used"], row["why_not"] = "no", f"probably the same hare as {hare['repeat_of']}"
    return rows


def main():
    """Save the table of extra hares."""
    parser = argparse.ArgumentParser(description="Save the table of extra hares.")
    parser.add_argument("--hares", type=Path, default=HARES)
    parser.add_argument("--squares", type=Path, default=SQUARES)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()

    labels = {row["inat_id"]: row["label"] for row in read(options.labels)}
    rows = make_table(read(options.hares), read(options.squares), labels)
    with options.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'Source':<20}{'Hares':>6}{'Used':>6}{'White':>7}{'Brown':>7}")
    for source in dict.fromkeys(row["source"] for row in rows):
        group = [row for row in rows if row["source"] == source]
        used = [row["color"] for row in group if row["used"] == "yes"]
        print(f"{source:<20}{len(group):>6}{len(used):>6}{used.count('white'):>7}{used.count('brown'):>7}")
    print(f"\nSaved {options.output}")


if __name__ == "__main__":
    main()
