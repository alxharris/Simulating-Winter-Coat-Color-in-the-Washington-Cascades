"""Runs records/past_check_metrics.py the way a person would, on tiny made-up tables, and checks the files it saves.

Expected values below are worked out by hand."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT / "records" / "past_check_metrics.py"
GUESS = "no change since 1950"
SETUP = "cost-1-movement-off"
RECORDS_HEADER = ["source", "source_id", "color", "square", "winter", "scored", "place",
                  "starting_brown_share", SETUP]
SCORES_HEADER = ["records", "year", "predictor", "error"]
RUNS_HEADER = ["square", "year", "run", "settings", "brown_share"]


def hare(color, place, model, guess=50, source="GBIF photos", square="", winter=2023, scored="yes"):
    return {"source": source, "source_id": "1", "color": color, "square": square, "winter": winter,
            "scored": scored, "place": place, "starting_brown_share": guess, SETUP: model}


def write(path, header, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, header)
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_metrics(tmp_path, records, resamples=500, repeats=None):
    """The saved scores, as {(records, predictor): row}, and the report-ready text.

    repeats: each repeat's brown shares, one per record. By default, one repeat equal to the saved medians."""
    for number, record in enumerate(records):
        record["square"] = record["square"] or f"A{number}"
    runs = [{"square": record["square"], "year": record["winter"], "run": run, "settings": SETUP, "brown_share": share}
            for run, shares in enumerate(repeats or [[r[SETUP] for r in records]], start=1)
            for record, share in zip(records, shares)]
    errors = [{"records": "main", "year": "year seen", "predictor": GUESS, "error": 0.168},
              {"records": "main", "year": "year seen", "predictor": SETUP, "error": 0.461}]
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, str(SCRIPT),
                           "--records", str(write(tmp_path / "records.csv", RECORDS_HEADER, records)),
                           "--scores", str(write(tmp_path / "scores.csv", SCORES_HEADER, errors)),
                           "--runs", str(write(tmp_path / "runs.csv", RUNS_HEADER, runs)),
                           "--out", str(out), "--resamples", str(resamples)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    with (out / "past-check-metrics.csv").open(newline="") as file:
        rows = {(row["records"], row["predictor"]): row for row in csv.DictReader(file)}
    return rows, (out / "past-check-metrics.md").read_text()


def test_roc_auc_is_the_share_of_brown_white_pairs_ranked_right_with_ties_as_half(tmp_path):
    # brown 80 and 30, white 30 and 10: three pairs right, one tie, so 3.5 of 4
    records = [hare("brown", 1, 80), hare("brown", 2, 30), hare("white", 3, 30), hare("white", 4, 10),
               hare("brown", 5, 0, scored="no")]
    rows, _ = run_metrics(tmp_path, records)
    assert float(rows["main", SETUP]["roc_auc"]) == pytest.approx(0.875)
    assert float(rows["main", GUESS]["roc_auc"]) == pytest.approx(0.5)  # 50% for every hare ranks nothing


def test_f1_calls_a_hare_brown_at_50_percent_or_more_and_counts_hares_near_the_cutoff(tmp_path):
    # called brown: 50 (right) and 55 (wrong). Missed: 45. So F1 = 2 / (2 + 1 + 1)
    records = [hare("brown", 1, 50), hare("brown", 2, 45), hare("white", 3, 55), hare("white", 4, 39)]
    rows, _ = run_metrics(tmp_path, records)
    row = rows["main", SETUP]
    assert float(row["f1"]) == pytest.approx(0.5)
    assert [row[k] for k in ("brown_called_brown", "white_called_brown", "brown_called_white")] == ["1", "1", "1"]
    assert row["near_cutoff"] == "3"


def test_a_place_is_drawn_whole_so_hares_that_share_one_never_vary_on_their_own(tmp_path):
    # One place: every resample is the same four hares, however many are drawn
    records = [hare("brown", 1, 80), hare("brown", 1, 30), hare("white", 1, 60), hare("white", 1, 10)]
    rows, _ = run_metrics(tmp_path, records)
    row = rows["main", SETUP]
    assert [float(row[k]) for k in ("roc_auc_low", "roc_auc_high")] == pytest.approx([0.75, 0.75])
    assert [float(row[k]) for k in ("f1_low", "f1_high")] == pytest.approx([0.5, 0.5])
    # Two places, one right and one wrong: drawing one of them twice gives 0 or 1
    records = [hare("brown", 1, 80), hare("white", 1, 10), hare("brown", 2, 10), hare("white", 2, 80)]
    row = run_metrics(tmp_path, records)[0]["main", SETUP]
    assert [float(row[k]) for k in ("roc_auc_low", "roc_auc_high")] == pytest.approx([0, 1])


def test_resamples_with_one_color_only_have_no_roc_auc_and_are_counted(tmp_path):
    records = [hare("brown", 1, 80), hare("white", 2, 10)]
    rows, _ = run_metrics(tmp_path, records, resamples=4000)
    row = rows["main", SETUP]
    assert float(row["roc_auc_usable"]) == pytest.approx(0.5, abs=0.05)  # half draw one place twice
    assert float(row["f1_usable"]) == pytest.approx(0.75, abs=0.05)  # white twice has no brown to find or call


def test_the_p_value_moves_whole_places_between_places_of_the_same_size(tmp_path):
    # Three single hares can trade colors; the pair has no partner of its size, so it stays.
    # The brown single hare is ranked highest, so 1 of the 3 arrangements does this well.
    records = [hare("brown", 1, 60), hare("white", 1, 40),
               hare("brown", 2, 90), hare("white", 3, 20), hare("white", 4, 10)]
    rows, _ = run_metrics(tmp_path, records)
    row = rows["main", SETUP]
    assert row["arrangements"] == "3"
    assert float(row["roc_auc_p"]) == pytest.approx(1 / 3, abs=1e-4)
    assert float(row["f1_p"]) == pytest.approx(1 / 3, abs=1e-4)
    assert float(row["smallest_p"]) == pytest.approx(1 / 3, abs=1e-4)
    assert float(rows["main", GUESS]["roc_auc_p"]) == pytest.approx(1)  # every arrangement ties
    assert [row[k] for k in ("hares_that_can_move", "brown_hares_that_can_move")] == ["3", "1"]


def test_each_repeat_is_also_scored_alone_because_the_median_share_hides_their_spread(tmp_path):
    records = [hare("brown", 1, 60), hare("white", 2, 40)]
    rows, _ = run_metrics(tmp_path, records, repeats=[[60, 40], [70, 20], [10, 45]])
    row = rows["main", SETUP]
    assert [float(row[f"roc_auc_repeats_{k}"]) for k in ("median", "lowest", "highest")] == [1, 0, 1]
    assert [float(row[f"f1_repeats_{k}"]) for k in ("median", "lowest", "highest")] == [1, 0, 1]
    assert row["repeats"] == "3"


def test_three_sets_are_scored_and_every_number_carries_the_limit(tmp_path):
    records = [hare("brown", 1, 90), hare("white", 2, 10),
               hare("brown", 3, 5, source="Mills et al. 2018", square="O13", winter=2015),
               hare("white", 4, 5, source="Jones et al. 2018", square="N13", winter=2010)]
    rows, text = run_metrics(tmp_path, records)
    sizes = {name: rows[name, SETUP]["hares"] for name, _ in rows}
    assert sizes == {"main": "3", "with Jones": "4", "without Mills 2014-15 trapping": "2"}
    assert all("Descriptive" in row["limit"] and f"{row['hares']} hares in {row['places']} places" in row["limit"]
               for row in rows.values())
    table = [line for line in text.splitlines() if line.startswith("| ") and "movement" in line]
    assert table and all("hares in" in line and "places" in line for line in table)


def test_the_text_says_what_error_means_and_that_the_model_does_not_beat_the_guess(tmp_path):
    _, text = run_metrics(tmp_path, [hare("brown", 1, 90), hare("white", 2, 10)])
    assert "lower is better" in text.lower()
    assert "0.25" in text and "0.46" in text and "0.17" in text
    assert "does not beat" in text


def test_f1_comes_with_the_score_for_calling_every_hare_brown(tmp_path):
    # 1 brown of 3: calling all brown finds it but is wrong twice, so 2 / (2 + 2)
    rows, _ = run_metrics(tmp_path, [hare("brown", 1, 90), hare("white", 2, 10), hare("white", 3, 20)])
    assert float(rows["main", SETUP]["f1_all_brown"]) == pytest.approx(0.5)


def test_the_text_follows_the_numbers_when_the_model_does_better(tmp_path):
    better = [hare("brown", 1, 90), hare("white", 2, 10)]  # the guess says 50% for both
    worse = [hare("brown", 1, 10, guess=90), hare("white", 2, 90, guess=10)]
    assert "beats the no-change guess on ROC-AUC" in run_metrics(tmp_path, better)[1]
    assert "does not beat the no-change guess on ROC-AUC" in run_metrics(tmp_path, worse)[1]
