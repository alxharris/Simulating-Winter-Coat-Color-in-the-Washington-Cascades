"""Runs records/extra_records.py the way a person would and checks the table it saves."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent

HARES_HEADER = "source,source_id,date,color,latitude,longitude,accuracy_m,license,link,repeat_of,leave_out"
# Two neighboring squares: A1 to the west of A2.
SQUARES = """square,south,north,west,east
A1,48.0,48.1,-121.0,-120.9
A2,48.0,48.1,-120.9,-120.8
"""


def extra_records(folder, hares, labels=""):
    """Run the command on made-up hares and return the saved rows by source ID."""
    (folder / "hares.csv").write_text("\n".join([HARES_HEADER, *hares]) + "\n")
    (folder / "squares.csv").write_text(SQUARES)
    (folder / "labels.csv").write_text("inat_id,label,labeled_at\n" + labels)
    subprocess.run(
        [sys.executable, PROJECT / "records" / "extra_records.py",
         "--hares", folder / "hares.csv", "--squares", folder / "squares.csv",
         "--labels", folder / "labels.csv", "--output", folder / "out.csv"],
        check=True, capture_output=True, text=True)
    with (folder / "out.csv").open(newline="") as file:
        return {row["source_id"]: row for row in csv.DictReader(file)}


def test_a_winter_hare_with_a_color_and_place_is_used_in_its_square(tmp_path):
    rows = extra_records(tmp_path, ["Jones 2018,S1,2010-01-20,brown,48.05,-120.85,,,,,"])
    assert (rows["S1"]["square"], rows["S1"]["color"], rows["S1"]["used"], rows["S1"]["why_not"]) == (
        "A2", "brown", "yes", "")


def test_a_photo_record_gets_its_color_from_the_label(tmp_path):
    rows = extra_records(tmp_path, ["iNaturalist,7,2020-12-05,,48.05,-120.95,10,,,,"],
                         labels="7,white,2026-12-20T14:00:00-05:00\n")
    assert (rows["7"]["square"], rows["7"]["color"], rows["7"]["used"]) == ("A1", "white", "yes")


@pytest.mark.parametrize("hare, label, reason", [
    ("iNaturalist,7,2020-12-05,,48.05,-120.95,10,,,,", "mixed", "labeled mixed"),
    ("iNaturalist,7,2020-12-05,,48.05,-120.95,10,,,,", "unclear", "labeled unclear"),
    ("iNaturalist,7,2020-12-05,,48.05,-120.95,10,,,,", "no hare", "labeled no hare"),
    ("iNaturalist,7,2020-12-05,,48.05,-120.95,10,,,,", None, "not labeled yet"),
    ("Jones 2018,7,2011-02-04,brown,,,,,,,", None, "no location"),
    ("iNaturalist,7,2020-12-05,,48.05,-120.95,16545,,,,", "white", "location not precise enough for one square"),
    ("Jones 2018,7,2010-01-20,white,47.5,-120.95,,,,,", None, "not in a square the simulation uses"),
    ("Jones 2018,7,2010-04-01,white,48.05,-120.95,,,,,", None, "not from December to March"),
    ("Jones 2018,7,2014-12-16,brown,48.05,-120.95,,,,,may repeat a Mills record", None, "may repeat a Mills record"),
])
def test_a_hare_that_cannot_be_used_stays_in_the_table_with_the_reason(tmp_path, hare, label, reason):
    rows = extra_records(tmp_path, [hare], labels=f"7,{label},2026-12-20T14:00:00-05:00\n" if label else "")
    assert (rows["7"]["used"], rows["7"]["why_not"]) == ("no", reason)


@pytest.mark.parametrize("first_label, second_is_used", [("white", "no"), ("no hare", "yes")])
def test_one_hare_photographed_twice_counts_once(tmp_path, first_label, second_is_used):
    rows = extra_records(
        tmp_path,
        ["iNaturalist,2,2019-12-29,,48.05,-120.95,10,,,1,", "iNaturalist,1,2019-12-29,,48.05,-120.95,10,,,,"],
        labels=f"1,{first_label},2026-12-20T14:00:00-05:00\n2,white,2026-12-20T14:00:00-05:00\n")
    assert rows["2"]["used"] == second_is_used
