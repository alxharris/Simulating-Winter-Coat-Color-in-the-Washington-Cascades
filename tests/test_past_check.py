"""Runs records/past_check.py the way a person would, on tiny made-up tables, and checks the files it saves.

The error is the average squared difference between the predicted chance of brown and the hare's
color (1 brown, 0 white), as in ticket 15. Expected values below are worked out by hand."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT / "records" / "past_check.py"
GUESS = "no change since 1950"

RECORDS_HEADER = ["map", "source", "source_id", "date", "color", "latitude", "longitude",
                  "in_simulation_area", "square", "uncertainty_m", "location_flag",
                  "source_gives_estimate", "detail"]
RUNS_HEADER = ["square", "year", "run", "settings", "mismatch_cost", "movement", "hares", "brown_share"]


def hare(source_id, color, square, date="2023-01-10", latitude=48.0, longitude=-120.0,
         source="GBIF photos", uncertainty="", area="yes", map_name="now"):
    return {"map": map_name, "source": source, "source_id": source_id, "date": date, "color": color,
            "latitude": latitude, "longitude": longitude, "in_simulation_area": area, "square": square,
            "uncertainty_m": uncertainty, "location_flag": "", "source_gives_estimate": "", "detail": ""}


def write(path, header, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, header)
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_check(tmp_path, records, runs, starting, resamples=200):
    """runs: {(setup, run, square, year): brown share}. starting: {square: brown share}."""
    run_rows = [{"square": square, "year": year, "run": run, "settings": setup,
                 "mismatch_cost": setup.split("-")[1], "movement": setup.split("-")[-1],
                 "hares": 500 if share is not None else 0, "brown_share": "" if share is None else share}
                for (setup, run, square, year), share in runs.items()]
    out = tmp_path / "out"
    command = [sys.executable, str(SCRIPT),
               "--records", str(write(tmp_path / "records.csv", RECORDS_HEADER, records)),
               "--runs", str(write(tmp_path / "runs.csv", RUNS_HEADER, run_rows)),
               "--starting-map", str(write(tmp_path / "start.csv", ["square", "brown_share"],
                                           [{"square": s, "brown_share": v} for s, v in starting.items()])),
               "--out", str(out), "--resamples", str(resamples)]
    done = subprocess.run(command, capture_output=True, text=True)
    return done, out


def scores(out):
    with (out / "past-check.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def score(rows, predictor, records="main", year="year seen"):
    [row] = [r for r in rows if r["predictor"] == predictor and r["records"] == records and r["year"] == year]
    return row


def test_model_and_guess_are_scored_with_the_average_squared_difference(tmp_path):
    records = [hare("1", "brown", "A1", date="2023-01-10")]
    runs = {("cost-1-movement-off", 1, "A1", 2023): 100.0, ("cost-1-movement-off", 1, "A1", 2026): 100.0}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0})
    assert done.returncode == 0, done.stderr
    rows = scores(out)
    assert float(score(rows, "cost-1-movement-off")["error"]) == pytest.approx(0.0)
    assert float(score(rows, "no change since 1950")["error"]) == pytest.approx(0.25)


def test_a_december_hare_is_scored_against_the_winter_ending_next_year_or_against_2026(tmp_path):
    records = [hare("1", "brown", "A1", date="3 December 2014", source="Mills et al. 2018")]
    runs = {("cost-4-movement-on", 1, "A1", 2014): 0.0, ("cost-4-movement-on", 1, "A1", 2015): 100.0,
            ("cost-4-movement-on", 1, "A1", 2026): 25.0}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0})
    assert done.returncode == 0, done.stderr
    rows = scores(out)
    assert float(score(rows, "cost-4-movement-on")["error"]) == pytest.approx(0.0)
    assert float(score(rows, "cost-4-movement-on", year="2026")["error"]) == pytest.approx(0.5625)
    assert float(score(rows, GUESS, year="2026")["error"]) == pytest.approx(0.25)


def test_only_clear_recent_hares_in_the_area_with_a_close_location_are_scored(tmp_path):
    records = [
        hare("kept", "white", "A1"),
        hare("tracks", "no hare", "A1"),
        hare("patchy", "mixed", "A1"),
        hare("far", "white", "", uncertainty="26711.0"),
        hare("6 km", "brown", "A1", uncertainty="6000"),
        hare("old", "brown", "A1", date="1999-01-10"),
        hare("outside", "brown", "", area="no"),
        hare("then", "brown", "A1", date="1950-01-10", map_name="then"),
    ]
    runs = {("cost-1-movement-off", 1, "A1", year): 20.0 for year in (1999, 2023, 2026)}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0})
    assert done.returncode == 0, done.stderr
    assert float(score(scores(out), "cost-1-movement-off")["error"]) == pytest.approx(0.04)
    with (out / "past-check-records.csv").open(newline="") as file:
        listed = {row["source_id"]: row for row in csv.DictReader(file)}
    assert set(listed) == {"kept", "tracks", "patchy", "far", "6 km", "old"}
    assert [i for i, row in listed.items() if row["scored"] == "yes"] == ["kept"]
    assert all(listed[i]["why_not"] for i in listed if i != "kept")


def test_each_score_gives_the_median_lowest_and_highest_of_the_repeats(tmp_path):
    records = [hare("1", "brown", "A1")]
    runs = {("cost-7-movement-off", run, "A1", year): share
            for run, share in ((1, 100.0), (2, 0.0), (3, 50.0)) for year in (2023, 2026)}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0})
    assert done.returncode == 0, done.stderr
    row = score(scores(out), "cost-7-movement-off")
    assert [float(row[k]) for k in ("error", "error_lowest", "error_highest")] == pytest.approx([0.25, 0, 1])
    assert row["repeats"] == "3"


def test_scores_are_given_without_jones_with_jones_and_without_the_mills_trapping_hares(tmp_path):
    records = [
        hare("photo", "white", "A1"),
        hare("jones", "brown", "O13", date="2010-01-20", source="Jones et al. 2018"),
        hare("trapped", "brown", "O13", date="4 December 2014", source="Mills et al. 2018"),
        hare("other mills", "brown", "A1", date="March 3, 2014", source="Mills et al. 2018"),
    ]
    runs = {("cost-1-movement-off", 1, square, year): 50.0
            for square in ("A1", "O13") for year in (2010, 2014, 2015, 2023, 2026)}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0, "O13": 50.0})
    assert done.returncode == 0, done.stderr
    rows = scores(out)
    hares = {name: score(rows, GUESS, records=name)["hares"]
             for name in ("main", "with Jones", "without Mills 2014-15 trapping")}
    assert hares == {"main": "3", "with Jones": "4", "without Mills 2014-15 trapping": "2"}


def test_resampling_whole_places_treats_hares_within_10_km_as_one_place(tmp_path):
    records = [
        hare("near 1", "brown", "A1", latitude=48.00),
        hare("near 2", "brown", "A1", latitude=48.05),  # 5.6 km away: the same place
        hare("far", "brown", "B1", latitude=47.00),
    ]
    runs = {("cost-1-movement-off", 1, "A1", year): 100.0 for year in (2023, 2026)}
    runs |= {("cost-1-movement-off", 1, "B1", year): 0.0 for year in (2023, 2026)}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0, "B1": 50.0}, resamples=2000)
    assert done.returncode == 0, done.stderr
    row = score(scores(out), "cost-1-movement-off")
    assert row["places"] == "2"
    assert [float(row["places_low"]), float(row["places_high"])] == pytest.approx([0, 1])


def test_the_difference_from_the_guess_has_its_own_range_and_share_of_resamples_won(tmp_path):
    records = [hare("1", "brown", "A1")]
    runs = {("cost-1-movement-off", 1, "A1", year): 100.0 for year in (2023, 2026)}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0})
    assert done.returncode == 0, done.stderr
    row = score(scores(out), "cost-1-movement-off")
    assert [float(row[k]) for k in ("difference", "difference_low", "difference_high")] == \
        pytest.approx([-0.25, -0.25, -0.25])
    assert float(row["beats_guess_in"]) == pytest.approx(1.0)


def test_doubtful_dates_and_missing_location_estimates_are_noted_and_unsimulated_winters_left_out(tmp_path):
    records = [
        hare("march", "white", "A1", date="2023-03-26", uncertainty="80"),
        hare("new year", "white", "A1", date="2023-01-01", uncertainty="80"),
        hare("no estimate", "white", "A1", date="2023-01-10"),
        hare("december 2026", "white", "A1", date="2026-12-05", uncertainty="80"),
    ]
    runs = {("cost-1-movement-off", 1, "A1", year): 20.0 for year in (2023, 2026)}
    done, out = run_check(tmp_path, records, runs, {"A1": 50.0})
    assert done.returncode == 0, done.stderr
    with (out / "past-check-records.csv").open(newline="") as file:
        listed = {row["source_id"]: row for row in csv.DictReader(file)}
    assert "March" in listed["march"]["notes"]
    assert "1 January" in listed["new year"]["notes"]
    assert "no location estimate" in listed["no estimate"]["notes"]
    assert listed["december 2026"]["scored"] == "no" and "2027" in listed["december 2026"]["why_not"]
