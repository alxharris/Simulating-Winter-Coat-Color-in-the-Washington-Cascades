"""Runs analysis/cost_and_movement.py the way a person would, on tiny made-up tables, and checks the tables it saves.

Expected values are worked out by hand in each test."""

import csv
import gzip
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT / "analysis" / "cost_and_movement.py"
FUTURES = ["none", "moderate", "severe"]
OFF, ON = "cost-4-movement-off", "cost-4-movement-on"
TABLE_HEADER = ["snow_future", "square", "year", "run", "settings", "brown_share", "hares"]
STARTING_HEADER = ["square", "row", "column", "brown_share", "brown_variant_frequency", "group"]


def write_table(path, rows):
    """rows: {(future, setup, run, square, year): (hares, brown share)}. Brown share is blank with no hares."""
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.DictWriter(file, TABLE_HEADER)
        writer.writeheader()
        for (future, setup, run, square, year), (hares, share) in rows.items():
            writer.writerow({"snow_future": future, "square": square, "year": year, "run": run,
                             "settings": setup, "hares": hares, "brown_share": "" if hares == 0 else share})
    return path


def write_starting_map(path, squares):
    """squares: {square: (column, brown variant frequency)}, all in row 1. Brown share is the frequency squared."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(STARTING_HEADER)
        for square, (column, frequency) in squares.items():
            share = 100 * frequency ** 2
            group = "mostly brown" if share > 80 else "mostly white" if share < 20 else "mixed area"
            writer.writerow([square, 1, column, share, frequency, group])
    return path


def same_in_every_future(rows):
    """Copy rows written for 'none' to the other futures, as the shared past and a future with no effect."""
    return {(future, *key[1:]): value for key, value in rows.items() for future in FUTURES}


def run_script(tmp_path, rows, squares):
    out = tmp_path / "out"
    command = [sys.executable, str(SCRIPT),
               "--table", str(write_table(tmp_path / "table.csv.gz", rows)),
               "--starting-map", str(write_starting_map(tmp_path / "start.csv", squares)),
               "--out", str(out)]
    done = subprocess.run(command, capture_output=True, text=True)
    return done, out


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def line(rows, view, group, future="none", setup=OFF):
    [row] = [r for r in rows if r["snow_future"] == future and r["view"] == view
             and r["group"] == group and r["settings"] == setup]
    return row


# Five squares in a row, west to east: only A1 is mostly brown in 1950.
FIVE = {"A1": (1, 0.95), "A2": (2, 0.5), "A3": (3, 0.2), "A4": (4, 0.2), "A5": (5, 0.2)}


def test_change_is_grouped_by_steps_from_the_squares_mostly_brown_in_1950(tmp_path):
    values = {"A1": ((100, 90.0), (100, 90.0)), "A2": ((100, 10.0), (100, 30.0)),
              "A3": ((300, 0.0), (100, 20.0)), "A4": ((100, 0.0), (100, 0.0)), "A5": ((100, 0.0), (100, 10.0))}
    rows = {}
    for square, (today, later) in values.items():
        rows[("none", OFF, 1, square, 2026)] = today
        rows[("none", OFF, 1, square, 2100)] = later
    done, out = run_script(tmp_path, same_in_every_future(rows), FIVE)
    assert done.returncode == 0, done.stderr
    found = read(out / "cost-and-movement.csv")
    view = "steps from brown in 1950"
    # A1 is 0 steps away: 90% to 90%.
    assert float(line(found, view, "0")["change_median"]) == pytest.approx(0)
    # A2 and A3 are 1 and 2 steps away. Today 10 brown of 400 = 2.5%; in 2100 (30 + 20) of 200 = 25%: +22.5 points.
    assert float(line(found, view, "1 to 2")["change_median"]) == pytest.approx(22.5)
    assert float(line(found, view, "1 to 2")["squares_median"]) == 2
    # A4 and A5 are 3 and 4 steps away: 0% to 5%.
    assert float(line(found, view, "3 to 5")["change_median"]) == pytest.approx(5)


def test_the_check_measures_steps_from_the_squares_mostly_brown_today_in_each_run(tmp_path):
    # Run 1: only A3 is above 80% today. Run 2: no square is.
    today = {1: [0.0, 10.0, 90.0, 0.0, 0.0], 2: [0.0, 10.0, 50.0, 0.0, 0.0]}
    later = [0.0, 20.0, 90.0, 20.0, 0.0]
    rows = {}
    for run in (1, 2):
        for square, share_today, share_later in zip(FIVE, today[run], later):
            rows[("none", OFF, run, square, 2026)] = (100, share_today)
            rows[("none", OFF, run, square, 2100)] = (100, share_later)
    done, out = run_script(tmp_path, same_in_every_future(rows), FIVE)
    assert done.returncode == 0, done.stderr
    runs = [r for r in read(out / "cost-and-movement-runs.csv")
            if r["snow_future"] == "none" and r["view"] == "steps from brown today"]
    by = {(r["run"], r["group"]): r for r in runs}
    # Run 1: A3 is 0 steps away, A2 and A4 one, A1 and A5 two. Today 10 of 400 = 2.5%, in 2100 40 of 400 = 10%.
    assert float(by[("1", "0")]["change"]) == pytest.approx(0)
    assert float(by[("1", "1 to 2")]["change"]) == pytest.approx(7.5)
    assert float(by[("1", "1 to 2")]["squares"]) == 4
    # Run 2 has nothing to measure from: all five squares together, 12% to 26%.
    assert float(by[("2", "no mostly brown square")]["change"]) == pytest.approx(14)
    assert ("2", "0") not in by


def test_movement_on_is_compared_with_off_by_medians_with_the_widest_range_the_repeats_allow(tmp_path):
    # Seeds differ between setups, so repeats cannot be paired: each one moves A3 by its own amount.
    in_2100 = {(OFF, 1): 2.0, (OFF, 2): 6.0, (ON, 1): 10.0, (ON, 2): 20.0}
    rows = {}
    for (setup, run), share in in_2100.items():
        for square in FIVE:
            rows[("none", setup, run, square, 2026)] = (100, 0.0)
            rows[("none", setup, run, square, 2100)] = (100, share if square == "A3" else 0.0)
    done, out = run_script(tmp_path, same_in_every_future(rows), FIVE)
    assert done.returncode == 0, done.stderr
    found = read(out / "cost-and-movement-on-minus-off.csv")
    [row] = [r for r in found if r["snow_future"] == "none" and r["view"] == "steps from brown in 1950"
             and r["group"] == "1 to 2" and r["cost"] == "4"]
    # A2 and A3 are 1 and 2 steps from A1. Off: +1 and +3 points over the two squares; on: +5 and +10.
    # Medians 2 and 7.5: on minus off is +5.5. Lowest on minus highest off: 5 - 3 = +2; highest minus lowest: 10 - 1 = +9.
    assert float(row["on_minus_off_median"]) == pytest.approx(5.5)
    assert float(row["on_minus_off_min"]) == pytest.approx(2)
    assert float(row["on_minus_off_max"]) == pytest.approx(9)


def test_change_is_summarized_by_starting_brown_variant_frequency(tmp_path):
    # Starting frequencies: A1 0.95, A2 0.5, A3 to A5 0.2. A bin includes its lower edge.
    later = {"A1": 100.0, "A2": 40.0, "A3": 30.0, "A4": 0.0, "A5": 0.0}
    rows = {}
    for square, share in later.items():
        rows[("none", OFF, 1, square, 2026)] = (100, 0.0)
        rows[("none", OFF, 1, square, 2100)] = (100, share)
    done, out = run_script(tmp_path, same_in_every_future(rows), FIVE)
    assert done.returncode == 0, done.stderr
    found = read(out / "cost-and-movement.csv")
    view = "starting brown variant frequency"
    assert float(line(found, view, "below 0.3")["change_median"]) == pytest.approx(10)  # 30 brown of 300
    assert float(line(found, view, "below 0.3")["squares_median"]) == 3
    assert float(line(found, view, "0.5 to 0.7")["change_median"]) == pytest.approx(40)
    assert float(line(found, view, "0.9 and above")["change_median"]) == pytest.approx(100)


def test_brown_share_of_all_squares_is_saved_for_every_year_to_show_how_fast_it_changes(tmp_path):
    rows = {}
    for run, first in ((1, 50.0), (2, 100.0)):
        for square in FIVE:
            rows[("none", OFF, run, square, 1950)] = (100 if square == "A1" else 300, first if square == "A1" else 0.0)
            rows[("none", OFF, run, square, 2026)] = (100, 0.0)
            rows[("none", OFF, run, square, 2100)] = (0, None) if square == "A5" else (100, 0.0)
    done, out = run_script(tmp_path, same_in_every_future(rows), FIVE)
    assert done.returncode == 0, done.stderr
    found = read(out / "cost-and-movement-years.csv")
    [row] = [r for r in found if r["snow_future"] == "none" and r["settings"] == OFF and r["year"] == "1950"]
    # 1950: 50 or 100 brown hares of 1,300: 3.85% and 7.69%.
    assert float(row["brown_share_min"]) == pytest.approx(3.846, abs=0.001)
    assert float(row["brown_share_max"]) == pytest.approx(7.692, abs=0.001)
    assert float(row["brown_share_median"]) == pytest.approx(5.769, abs=0.001)
    [row] = [r for r in found if r["snow_future"] == "severe" and r["settings"] == OFF and r["year"] == "2100"]
    assert float(row["hares_median"]) == 400


def test_it_stops_if_a_run_is_missing_a_square(tmp_path):
    rows = same_in_every_future({("none", setup, 1, square, year): (100, 10.0)
                                 for setup in (OFF, ON) for square in FIVE for year in (2026, 2100)})
    del rows[("severe", ON, 1, "A4", 2100)]
    done, out = run_script(tmp_path, rows, FIVE)
    assert done.returncode != 0
    assert "missing" in done.stderr
    assert not (out / "cost-and-movement.csv").exists()
