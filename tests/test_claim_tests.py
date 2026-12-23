"""Runs analysis/claim_tests.py the way a person would, on tiny made-up runs, and checks the tables it saves.

Expected values are worked out by hand in each test."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT / "analysis" / "claim_tests.py"
FUTURES = ["none", "moderate", "severe"]
SETUPS = [f"cost-{cost}-movement-{movement}" for cost in (1, 4, 7) for movement in ("off", "on")]
BANDS = ["0", "1 to 2", "3 to 5", "6 to 10", "11 to 15", "16 and more"]
PLACES = [("starting group", group) for group in ("all squares", "mostly brown", "mixed area", "mostly white")]
PLACES += [(view, band) for view in ("steps from brown in 1950", "steps from brown today") for band in BANDS]
OFF, ON = "cost-4-movement-off", "cost-4-movement-on"


def run_script(tmp_path, changes, repeats=3, leave_out=()):
    """changes: {(future, setup, view, group): [change in each repeat]}. Everything else is 0 in every repeat."""
    table, out = tmp_path / "runs.csv", tmp_path / "out"
    with table.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["snow_future", "settings", "run", "view", "group", "change"])
        for future in FUTURES:
            for setup in SETUPS:
                for view, group in PLACES:
                    values = changes.get((future, setup, view, group), [0.0] * repeats)
                    for run, change in enumerate(values, start=1):
                        if (future, setup, run, group) not in leave_out:
                            writer.writerow([future, setup, run, view, group, change])
    done = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(table), "--out", str(out),
                           "--shuffles", "20000", "--resamples", "2000"], capture_output=True, text=True)
    return done, out


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def line(rows, **wanted):
    [row] = [r for r in rows if all(r[name] == value for name, value in wanted.items())]
    return row


def number(row, name):
    return float(row[name])


def test_movement_on_is_compared_with_off_without_pairing_the_repeats(tmp_path):
    place = ("steps from brown in 1950", "1 to 2")
    # Paired by repeat, on minus off would be +12, +10 and +8. Unpaired, only the medians count: 12 - 2 = +10.
    done, out = run_script(tmp_path, {("severe", OFF, *place): [1.0, 2.0, 3.0], ("severe", ON, *place): [13.0, 12.0, 11.0]})
    assert done.returncode == 0, done.stderr
    row = line(read(out / "claim-tests.csv"), comparison="movement", test="on minus off", snow_future="severe",
               cost="4", view=place[0], group=place[1])
    assert number(row, "median_difference") == pytest.approx(10)
    assert number(row, "cliffs_delta") == pytest.approx(1)  # every on run is above every off run
    # Of the 20 ways to split six runs three and three, only this one and its mirror are this extreme: 2 / 20.
    assert number(row, "p_value") == pytest.approx(0.1)
    # The widest resamples: lowest on minus highest off, 11 - 3, and highest on minus lowest off, 13 - 1.
    assert 8 <= number(row, "interval_low") < 10 < number(row, "interval_high") <= 12


def test_movement_is_tested_for_adding_more_near_the_brown_area_than_far_from_it(tmp_path):
    view = "steps from brown in 1950"
    changes = {("none", OFF, view, "1 to 2"): [1.0, 2.0, 3.0], ("none", ON, view, "1 to 2"): [7.0, 8.0, 9.0],
               ("none", OFF, view, "11 to 15"): [0.0, 0.0, 0.0], ("none", ON, view, "11 to 15"): [20.0, 20.0, 20.0]}
    done, out = run_script(tmp_path, changes)
    assert done.returncode == 0, done.stderr
    rows = [r for r in read(out / "claim-tests.csv") if r["test"] == "near minus far" and r["snow_future"] == "none"
            and r["cost"] == "4" and r["view"] == view]
    # Movement adds 6 points at 1 to 2 steps and 20 at 11 to 15: 14 less near than far. It adds 0 at 3 to 5.
    assert number(line(rows, group="1 to 2 minus 11 to 15"), "median_difference") == pytest.approx(-14)
    assert number(line(rows, group="1 to 2 minus 3 to 5"), "median_difference") == pytest.approx(6)


def test_starting_groups_are_tested_together_and_in_pairs(tmp_path):
    changes = {("severe", OFF, "starting group", "mostly brown"): [5.0, 6.0, 7.0],
               ("severe", OFF, "starting group", "mixed area"): [1.0, 2.0, 3.0],
               ("severe", OFF, "starting group", "mostly white"): [2.0, 4.0, 40.0]}
    done, out = run_script(tmp_path, changes)
    assert done.returncode == 0, done.stderr
    rows = [r for r in read(out / "claim-tests.csv") if r["comparison"] == "starting group"
            and r["snow_future"] == "severe" and r["cost"] == "4" and r["movement"] == "off"]
    assert len(rows) == 4
    assert line(rows, test="all three groups")["median_difference"] == ""
    pair = line(rows, first="mixed area", second="mostly white")
    assert number(pair, "median_difference") == pytest.approx(2)  # medians 4 and 2
    # Of 9 pairs of runs, white is above in 7 (2 beats 1; 4 and 40 beat all three), ties once and is below once.
    assert number(pair, "cliffs_delta") == pytest.approx((7 - 1) / 9, abs=1e-4)
    # Ranks 1, 2.5, 2.5, 4, 5, 6: of the 20 splits, white's rank sum of 13.5 or more, or 7.5 or less, comes up in 6.
    assert number(pair, "p_value") == pytest.approx(6 / 20)


def test_an_order_across_costs_is_tested_and_a_step_back_shows_in_the_pairs(tmp_path):
    rising = {1: [1.0, 2.0, 3.0], 4: [4.0, 5.0, 6.0], 7: [7.0, 8.0, 9.0]}
    falling_back = {1: [1.0, 2.0, 3.0], 4: [7.0, 8.0, 9.0], 7: [4.0, 5.0, 6.0]}
    changes = {(future, f"cost-{cost}-movement-off", "starting group", "all squares"): values
               for future, costs in (("severe", rising), ("none", falling_back)) for cost, values in costs.items()}
    done, out = run_script(tmp_path, changes)
    assert done.returncode == 0, done.stderr
    rows = [r for r in read(out / "claim-tests.csv") if r["comparison"] == "mismatch cost" and r["movement"] == "off"]
    # Nine runs in perfect order: this one and its mirror, of 9! / (3! 3! 3!) = 1,680 ways.
    trend = line(rows, snow_future="severe", test="trend")
    assert number(trend, "p_value") == pytest.approx(2 / 1680, abs=0.001)
    assert number(trend, "median_difference") == pytest.approx(6)
    assert number(line(rows, snow_future="none", first="4%", second="7%"), "median_difference") == pytest.approx(-3)
    assert number(line(rows, snow_future="none", first="4%", second="7%"), "cliffs_delta") == pytest.approx(-1)


def test_more_snow_loss_is_tested_for_more_change(tmp_path):
    changes = {(future, OFF, "starting group", "all squares"): values for future, values in
               (("none", [1.0, 1.0, 1.0]), ("moderate", [4.0, 4.0, 4.0]), ("severe", [9.0, 9.0, 9.0]))}
    done, out = run_script(tmp_path, changes)
    assert done.returncode == 0, done.stderr
    rows = [r for r in read(out / "claim-tests.csv") if r["comparison"] == "snow future"
            and r["cost"] == "4" and r["movement"] == "off"]
    assert number(line(rows, test="trend"), "median_difference") == pytest.approx(8)
    assert number(line(rows, test="pair", first="moderate loss", second="severe loss"), "median_difference") == 5


def test_p_values_are_corrected_for_every_test_in_the_table(tmp_path):
    # One clear difference among many tests with none.
    low, high = [float(n) for n in range(10)], [float(n) for n in range(20, 30)]
    changes = {("none", ON, "steps from brown in 1950", "0"): high, ("none", OFF, "steps from brown in 1950", "0"): low}
    done, out = run_script(tmp_path, changes, repeats=10)
    assert done.returncode == 0, done.stderr
    rows = read(out / "claim-tests.csv")
    raw = sorted(number(r, "p_value") for r in rows)
    clear = line(rows, comparison="movement", test="on minus off", snow_future="none", cost="4",
                 view="steps from brown in 1950", group="0")
    # Ten against ten with no overlap: this split and its mirror, of 184,756.
    assert number(clear, "p_value") == raw[0] == pytest.approx(2 / 184756, rel=0.01)
    assert number(clear, "p_holm") == pytest.approx(len(rows) * 2 / 184756, rel=0.01)
    assert all(number(r, "p_holm") == 1 for r in rows if number(r, "p_value") == 1)


def test_the_summary_says_what_the_tests_cannot_show(tmp_path):
    done, out = run_script(tmp_path, {})
    assert done.returncode == 0, done.stderr
    text = (out / "claim-tests.md").read_text()
    assert "not what real hares will do" in text
    assert "depend on the number of repeats" in text
    assert "intervals cover chance between repeats only" in text
    assert "percent change" not in text.lower()


def test_it_stops_if_a_setup_is_missing_a_repeat(tmp_path):
    done, out = run_script(tmp_path, {}, leave_out={("severe", ON, 2, "mixed area")})
    assert done.returncode != 0
    assert "missing repeats" in done.stderr
    assert not (out / "claim-tests.csv").exists()
