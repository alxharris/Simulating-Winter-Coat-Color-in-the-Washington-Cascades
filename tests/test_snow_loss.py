"""Runs analysis/snow_loss.py the way a person would, on tiny made-up tables, and checks the table it saves.

Expected values are worked out by hand in each test."""

import csv
import gzip
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT / "analysis" / "snow_loss.py"
FUTURES = ["none", "moderate", "severe"]
SETUP = "cost-4-movement-off"
TABLE_HEADER = ["snow_future", "square", "year", "run", "settings", "brown_share", "hares"]


def write_table(path, rows):
    """rows: {(future, setup, run, square, year): (hares, brown share)}. Brown share is blank with no hares."""
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.DictWriter(file, TABLE_HEADER)
        writer.writeheader()
        for (future, setup, run, square, year), (hares, share) in rows.items():
            writer.writerow({"snow_future": future, "square": square, "year": year, "run": run,
                             "settings": setup, "hares": hares, "brown_share": "" if hares == 0 else share})
    return path


def write_groups(path, groups):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["square", "brown_share", "group"])
        writer.writerows([square, 50.0, group] for square, group in groups.items())
    return path


def same_in_every_future(rows):
    """Copy rows written for 'none' to the other futures, as the shared past and a future with no effect."""
    return {(future, *key[1:]): value for key, value in rows.items() for future in FUTURES}


def run_script(tmp_path, rows, groups):
    out = tmp_path / "out"
    command = [sys.executable, str(SCRIPT),
               "--table", str(write_table(tmp_path / "table.csv.gz", rows)),
               "--starting-map", str(write_groups(tmp_path / "start.csv", groups)),
               "--out", str(out)]
    done = subprocess.run(command, capture_output=True, text=True)
    return done, out


def summary(out):
    with (out / "snow-loss.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def line(rows, future="none", group="mixed area", setup=SETUP):
    [row] = [r for r in rows if r["snow_future"] == future and r["group"] == group and r["settings"] == setup]
    return row


def test_change_in_brown_share_counts_every_hare_in_the_group_once(tmp_path):
    rows = same_in_every_future({
        ("none", SETUP, 1, "A1", 2026): (100, 10.0), ("none", SETUP, 1, "A1", 2100): (200, 40.0),
        ("none", SETUP, 1, "A2", 2026): (300, 0.0), ("none", SETUP, 1, "A2", 2100): (100, 20.0),
    })
    done, out = run_script(tmp_path, rows, {"A1": "mixed area", "A2": "mixed area"})
    assert done.returncode == 0, done.stderr
    found = line(summary(out))
    # Today 10 brown of 400 hares = 2.5%. In 2100 (80 + 20) brown of 300 = 33.33%. Change +30.83 points.
    assert float(found["brown_share_today_median"]) == pytest.approx(2.5)
    assert float(found["brown_share_2100_median"]) == pytest.approx(33.333, abs=0.001)
    assert float(found["change_median"]) == pytest.approx(30.833, abs=0.001)
    # The plain average of the two squares: 5% to 30%, +25 points.
    assert float(found["change_plain_median"]) == pytest.approx(25.0)
    # Brown hares, so a rising share can be told apart from white hares dying: 10 today, 100 in 2100.
    assert float(found["brown_hares_today_median"]) == pytest.approx(10)
    assert float(found["brown_hares_2100_median"]) == pytest.approx(100)


def test_each_future_is_compared_with_the_same_repeat_under_no_further_loss(tmp_path):
    rows = same_in_every_future({("none", SETUP, run, "A1", 2026): (100, 10.0) for run in (1, 2)})
    in_2100 = {("none", 1): 20.0, ("moderate", 1): 20.0, ("severe", 1): 50.0,
               ("none", 2): 40.0, ("moderate", 2): 40.0, ("severe", 2): 45.0}
    rows |= {(future, SETUP, run, "A1", 2100): (100, share) for (future, run), share in in_2100.items()}
    done, out = run_script(tmp_path, rows, {"A1": "mostly white"})
    assert done.returncode == 0, done.stderr
    found = line(summary(out), future="severe", group="mostly white")
    # Repeat 1: 50 - 20 = +30 points. Repeat 2: 45 - 40 = +5. Pairing repeat 1 with repeat 2 would give 10 to 25.
    assert float(found["change_vs_none_min"]) == pytest.approx(5.0)
    assert float(found["change_vs_none_max"]) == pytest.approx(30.0)
    assert float(found["change_vs_none_median"]) == pytest.approx(17.5)
    assert float(line(summary(out), future="moderate", group="mostly white")["change_vs_none_max"]) == 0


def test_each_result_has_its_median_and_range_with_hares_and_empty_squares_beside_it(tmp_path):
    in_2100 = {1: [(100, 90.0), (100, 90.0)], 2: [(100, 100.0), (100, 100.0)], 3: [(50, 84.0), (0, None)]}
    rows = {}
    for run, squares in in_2100.items():
        for square, value in zip(["A1", "A2"], squares):
            rows[("none", SETUP, run, square, 2026)] = (100, 80.0)
            rows[("none", SETUP, run, square, 2100)] = value
    done, out = run_script(tmp_path, same_in_every_future(rows), {"A1": "mostly brown", "A2": "mostly brown"})
    assert done.returncode == 0, done.stderr
    found = line(summary(out), group="mostly brown")
    # Changes: +10, +20 and, with one square empty, 42 brown of 50 hares = 84%, so +4.
    assert [float(found[f"change_{kind}"]) for kind in ("min", "median", "max")] == pytest.approx([4, 10, 20])
    assert [float(found[f"hares_today_{kind}"]) for kind in ("min", "median", "max")] == [200, 200, 200]
    assert [float(found[f"hares_2100_{kind}"]) for kind in ("min", "median", "max")] == [50, 200, 200]
    assert [float(found[f"empty_squares_2100_{kind}"]) for kind in ("min", "median", "max")] == [0, 0, 1]
    assert found["repeats"] == "3"


def two_repeats():
    return same_in_every_future({("none", SETUP, run, square, year): (100, 10.0)
                                 for run in (1, 2) for square in ("A1", "A2") for year in (2026, 2100)})


def test_it_stops_if_the_futures_differ_today(tmp_path):
    rows = two_repeats()
    rows[("severe", SETUP, 2, "A2", 2026)] = (100, 11.0)
    done, out = run_script(tmp_path, rows, {"A1": "mixed area", "A2": "mixed area"})
    assert done.returncode != 0
    assert "today" in done.stderr
    assert not (out / "snow-loss.csv").exists()


@pytest.mark.parametrize("missing", [("severe", SETUP, 2, "A2", 2100), ("moderate", SETUP, 1, "A1", 2026)])
def test_it_stops_if_a_run_is_missing_a_square_or_year(tmp_path, missing):
    rows = two_repeats()
    del rows[missing]
    done, out = run_script(tmp_path, rows, {"A1": "mixed area", "A2": "mixed area"})
    assert done.returncode != 0
    assert "missing" in done.stderr
    assert not (out / "snow-loss.csv").exists()
