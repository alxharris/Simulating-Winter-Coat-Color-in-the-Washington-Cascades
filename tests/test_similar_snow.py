"""Runs analysis/similar_snow.py the way a person would, on tiny made-up tables, and checks the table it saves.

Expected values are worked out by hand in each test."""

import csv
import gzip
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT / "analysis" / "similar_snow.py"
FUTURES = ["none", "moderate", "severe"]
SETUP = "cost-4-movement-off"
TABLE_HEADER = ["snow_future", "square", "year", "run", "settings", "snowy_winter_weeks",
                "brown_share", "hares", "brown_variant_frequency"]


def write_table(path, rows, snow):
    """rows: {(future, setup, run, square, year): (hares, brown share, brown variant frequency)}.
    snow: {square: weeks today} or {(future, square, year): weeks}. Shares are blank with no hares."""
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.DictWriter(file, TABLE_HEADER)
        writer.writeheader()
        for (future, setup, run, square, year), (hares, share, frequency) in rows.items():
            weeks = snow[(future, square, year)] if (future, square, year) in snow else snow[square]
            writer.writerow({"snow_future": future, "square": square, "year": year, "run": run, "settings": setup,
                             "snowy_winter_weeks": weeks, "hares": hares,
                             "brown_share": "" if hares == 0 else share,
                             "brown_variant_frequency": "" if hares == 0 else frequency})
    return path


def write_map(path, groups):
    """groups: {square: group}. The starting brown share is set to suit the group."""
    shares = {"mostly brown": 90.0, "mixed area": 50.0, "mostly white": 10.0}
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["square", "brown_share", "brown_variant_frequency", "group"])
        writer.writerows([square, shares[group], round((shares[group] / 100) ** 0.5, 5), group]
                         for square, group in groups.items())
    return path


def same_in_every_future(rows):
    return {(future, *key[1:]): value for key, value in rows.items() for future in FUTURES}


def run_script(tmp_path, rows, snow, groups, check_groups=None):
    out = tmp_path / "out"
    command = [sys.executable, str(SCRIPT),
               "--table", str(write_table(tmp_path / "table.csv.gz", rows, snow)),
               "--starting-map", str(write_map(tmp_path / "start.csv", groups)),
               "--check-map", str(write_map(tmp_path / "check.csv", check_groups or groups)),
               "--out", str(out)]
    done = subprocess.run(command, capture_output=True, text=True)
    return done, out


def saved(out, name="similar-snow.csv"):
    with (out / name).open(newline="") as file:
        return list(csv.DictReader(file))


def comparison(rows, first="mostly brown", second="mostly white", future="none", setup=SETUP,
               today="2 to 4", in_2100="2 to 4"):
    [row] = [r for r in rows if (r["snow_future"], r["settings"], r["first_group"], r["second_group"],
                                 r["snow_today"], r["snow_2100"]) == (future, setup, first, second, today, in_2100)]
    return row


def three(row, measure):
    return [float(row[f"{measure}_{kind}"]) for kind in ("min", "median", "max")]


def test_squares_with_similar_snow_are_compared_by_starting_group_in_both_measures(tmp_path):
    rows = {}
    for run, white_2100 in ((1, 20.0), (2, 40.0)):
        rows |= {
            ("none", SETUP, run, "B1", 2026): (100, 80.0, 0.9), ("none", SETUP, run, "B1", 2100): (100, 90.0, 0.95),
            ("none", SETUP, run, "B2", 2026): (300, 60.0, 0.8), ("none", SETUP, run, "B2", 2100): (100, 100.0, 1.0),
            ("none", SETUP, run, "W1", 2026): (100, 10.0, 0.3), ("none", SETUP, run, "W1", 2100): (100, white_2100, 0.45),
            ("none", SETUP, run, "W2", 2026): (100, 0.0, 0.0), ("none", SETUP, run, "W2", 2100): (0, None, None),
        }
    groups = {"B1": "mostly brown", "B2": "mostly brown", "W1": "mostly white", "W2": "mostly white"}
    done, out = run_script(tmp_path, same_in_every_future(rows), {square: 3.0 for square in groups}, groups)
    assert done.returncode == 0, done.stderr
    found = comparison(saved(out))
    # Mostly brown: 260 brown of 400 hares today = 65%, 190 of 200 in 2100 = 95%: +30 points in both repeats.
    assert three(found, "change_first") == pytest.approx([30, 30, 30])
    # Mostly white: 10 of 200 = 5% today; 2100 is 20 of 100 = 20% (+15) in repeat 1, 40% (+35) in repeat 2.
    assert three(found, "change_second") == pytest.approx([15, 25, 35])
    assert three(found, "change_difference") == pytest.approx([-5, 5, 15])
    # Brown variant frequency, every hare counted once, in points: brown 82.5 to 97.5 (+15), white 15 to 45 (+30).
    assert three(found, "frequency_change_first") == pytest.approx([15, 15, 15])
    assert three(found, "frequency_change_difference") == pytest.approx([-15, -15, -15])
    assert (found["squares_first"], found["squares_second"], found["repeats"]) == ("2", "2", "2")


def flat(squares, runs=(1,)):
    """Every square holds 100 hares, half of them brown, in every run, year and future."""
    return same_in_every_future({("none", SETUP, run, square, year): (100, 50.0, 0.7)
                                 for run in runs for square in squares for year in (2026, 2100)})


def test_snow_is_shown_for_each_side_and_squares_with_different_snow_are_kept_apart(tmp_path):
    groups = {"B1": "mostly brown", "B2": "mostly brown", "W1": "mostly white", "W3": "mostly white"}
    today = {"B1": 3.0, "B2": 3.5, "W1": 2.5, "W3": 5.0}
    severe_2100 = {"B1": 0.0, "B2": 0.5, "W1": 2.2, "W3": 0.0}
    snow = {(future, square, 2026): weeks for future in FUTURES for square, weeks in today.items()}
    snow |= {(future, square, 2100): weeks for future in ("none", "moderate") for square, weeks in today.items()}
    snow |= {("severe", square, 2100): weeks for square, weeks in severe_2100.items()}
    done, out = run_script(tmp_path, flat(groups), snow, groups)
    assert done.returncode == 0, done.stderr
    found = comparison(saved(out))
    # W3 has 5 weeks today, so it is left out: B1 and B2 (3.25 weeks on average) against W1 (2.5 weeks).
    assert (found["squares_first"], found["squares_second"]) == ("2", "1")
    assert [float(found[name]) for name in ("snow_today_first", "snow_today_second",
                                            "snow_2100_first", "snow_2100_second")] == pytest.approx([3.25, 2.5, 3.25, 2.5])
    # Under severe loss B1 and B2 fall to 0 to 2 weeks by 2100 but W1 keeps 2.2, so they are not compared.
    severe = [r for r in saved(out) if r["snow_future"] == "severe" and r["first_group"] == "mostly brown"]
    assert severe == []


def test_a_comparison_with_fewer_than_10_squares_on_either_side_is_inconclusive(tmp_path):
    groups = {f"B{n}": "mostly brown" for n in range(10)}
    groups |= {f"W{n}": "mostly white" for n in range(10)}
    groups |= {f"M{n}": "mixed area" for n in range(9)}
    done, out = run_script(tmp_path, flat(groups), {square: 3.0 for square in groups}, groups)
    assert done.returncode == 0, done.stderr
    assert comparison(saved(out))["verdict"] == "compared"
    mixed = comparison(saved(out), first="mixed area")
    assert (mixed["squares_first"], mixed["squares_second"]) == ("9", "10")
    assert mixed["verdict"] == "inconclusive: fewer than 10 squares"


def test_a_comparison_whose_sides_still_differ_in_snow_says_so(tmp_path):
    groups = {f"B{n}": "mostly brown" for n in range(10)} | {f"W{n}": "mostly white" for n in range(10)}
    groups |= {f"C{n}": "mostly brown" for n in range(10)} | {f"X{n}": "mostly white" for n in range(10)}
    today = {square: 3.0 for square in groups if square[0] in "BW"}
    today |= {square: 6.1 for square in groups if square[0] == "C"} | {square: 7.9 for square in groups if square[0] == "X"}
    snow = {(future, square, year): weeks for future in FUTURES for square, weeks in today.items() for year in (2026, 2100)}
    # Under severe loss B and W both fall into 0 to 2 weeks, but 1.8 weeks apart.
    snow |= {("severe", square, 2100): 0.1 if square[0] == "B" else 1.9 for square in groups if square[0] in "BW"}
    done, out = run_script(tmp_path, flat(groups), snow, groups)
    assert done.returncode == 0, done.stderr
    assert comparison(saved(out))["verdict"] == "compared"
    assert comparison(saved(out), future="severe", in_2100="0 to 2")["verdict"] == "snow differs by more than 0.5 weeks"
    # C and X share the 6 to 8 week group today, but 1.8 weeks apart.
    assert comparison(saved(out), today="6 to 8", in_2100="6 to 8")["verdict"] == "snow differs by more than 0.5 weeks"


def test_the_comparison_is_made_again_with_the_other_starting_levels(tmp_path):
    groups = {f"B{n}": "mostly brown" for n in range(10)} | {f"W{n}": "mostly white" for n in range(10)}
    groups |= {f"M{n}": "mixed area" for n in range(10)}
    # The other starting map moves the mixed squares to mostly white, as 45 squares move with the 19 records.
    check_groups = groups | {f"M{n}": "mostly white" for n in range(10)}
    done, out = run_script(tmp_path, flat(groups), {square: 3.0 for square in groups}, groups, check_groups)
    assert done.returncode == 0, done.stderr
    main = comparison(saved(out))
    other = comparison(saved(out, "similar-snow-with-19.csv"))
    assert (main["squares_first"], main["squares_second"]) == ("10", "10")
    assert (other["squares_first"], other["squares_second"]) == ("10", "20")
    assert not [r for r in saved(out, "similar-snow-with-19.csv") if r["first_group"] == "mixed area"]


def test_it_stops_if_a_run_is_missing_a_square(tmp_path):
    groups = {"B1": "mostly brown", "W1": "mostly white"}
    rows = flat(groups, runs=(1, 2))
    del rows[("severe", SETUP, 2, "W1", 2100)]
    done, out = run_script(tmp_path, rows, {square: 3.0 for square in groups}, groups)
    assert done.returncode != 0
    assert "missing" in done.stderr
    assert not (out / "similar-snow.csv").exists()


def test_each_side_shows_its_starting_frequency_brown_share_today_and_hares(tmp_path):
    groups = {"B1": "mostly brown", "B2": "mostly brown", "W1": "mostly white"}
    rows = flat(groups)
    rows |= {(future, SETUP, 1, "B2", 2100): (0, None, None) for future in FUTURES}
    done, out = run_script(tmp_path, rows, {square: 3.0 for square in groups}, groups)
    assert done.returncode == 0, done.stderr
    found = comparison(saved(out))
    # write_map gives mostly brown 90% brown in 1950, so a frequency of 94.87%; mostly white 10%, so 31.62%.
    assert float(found["starting_frequency_first"]) == pytest.approx(94.868, abs=0.001)
    assert float(found["starting_frequency_second"]) == pytest.approx(31.623, abs=0.001)
    assert float(found["brown_share_today_first_median"]) == pytest.approx(50)
    assert float(found["hares_today_first_median"]) == 200
    assert float(found["hares_2100_first_median"]) == 100
    assert float(found["hares_2100_second_median"]) == 100
