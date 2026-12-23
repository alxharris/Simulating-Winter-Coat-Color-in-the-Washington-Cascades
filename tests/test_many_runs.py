"""Runs a set of setups and repeats the way a person would, and checks the joined table."""

import csv
import gzip
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter

import pytest

from test_results_table import PROJECT, results_table, tiny_world

TINY_SET = """
repeats = 3
seed = 7
start_year = 1950
end_year = 1955
hares_per_square = 50
minimum_brown_variant_frequency = 0
movement_rate = 10

[[setups]]
name = "no cost"
mismatch_cost = 0
movement = false

[[setups]]
name = "cost"
mismatch_cost = 4
movement = true

[[squares]]
name = "A1"
row = 1
column = 1
starting_hares = 50
starting_brown_share = 25
snowy_winter_weeks = 4
"""


def command(folder, settings_text=TINY_SET, *options, table="table.csv.gz"):
    settings = folder / "set.toml"
    settings.write_text(settings_text)
    return [sys.executable, "run.py", str(settings), "--output", str(folder / table), *options]


def run_set(folder, settings_text=TINY_SET, *options, **environment):
    return subprocess.run(
        command(folder, settings_text, *options),
        cwd=PROJECT, capture_output=True, text=True, env=os.environ | environment,
    )


def joined_table(folder):
    with gzip.open(folder / "table.csv.gz", "rt", newline="") as file:
        return list(csv.DictReader(file))


def finished_set(folder, settings_text=TINY_SET, *options):
    finished = run_set(folder, settings_text, *options)
    assert finished.returncode == 0, finished.stderr
    return joined_table(folder)


def test_one_command_joins_every_setup_and_repeat_into_one_table(tmp_path):
    rows = finished_set(tmp_path)

    years = Counter((row["settings"], row["mismatch_cost"], row["movement"], row["run"])
                    for row in rows)
    assert years == {
        (*setup, run): 6
        for setup in [("no cost", "0", "off"), ("cost", "4", "on")] for run in "123"
    }


def kept_runs(folder):
    """Every finished run that is kept, with the time it was saved."""
    return {path.name: path.stat().st_mtime_ns for path in (folder / "table-runs").glob("*.csv.gz")}


def test_each_run_has_its_own_seed_and_can_be_repeated_from_it(tmp_path):
    rows = finished_set(tmp_path)

    seeds = {(row["settings"], row["run"]): row["seed"] for row in rows}
    assert len(set(seeds.values())) == 6

    alone = results_table(tmp_path, tiny_world(
        run=2, seed=seeds["no cost", "2"], snowy_winter_weeks=4).replace('"tiny"', '"no cost"'))
    assert alone == [row for row in rows if (row["settings"], row["run"]) == ("no cost", "2")]


def test_the_number_at_once_does_not_change_the_results(tmp_path):
    (tmp_path / "one").mkdir()
    (tmp_path / "many").mkdir()
    assert (finished_set(tmp_path / "one", TINY_SET, "--at-once", "1")
            == finished_set(tmp_path / "many", TINY_SET, "--at-once", "6"))


def test_restarting_keeps_finished_runs_and_completes_the_rest(tmp_path):
    complete = finished_set(tmp_path)
    before = kept_runs(tmp_path)
    lost = sorted(before)[:2]
    for name in lost:
        (tmp_path / "table-runs" / name).unlink()

    finished = run_set(tmp_path)

    assert "4 of 6 runs are already finished" in finished.stdout
    assert joined_table(tmp_path) == complete
    after = kept_runs(tmp_path)
    assert after.keys() == before.keys()
    assert {name for name in before if after[name] != before[name]} == set(lost)


def test_more_repeats_can_be_added_without_redoing_the_first_ones(tmp_path):
    first = finished_set(tmp_path)
    before = kept_runs(tmp_path)

    rows = finished_set(tmp_path, TINY_SET.replace("repeats = 3", "repeats = 5"))

    assert len(kept_runs(tmp_path)) == 10
    assert before.items() <= kept_runs(tmp_path).items()
    assert [row for row in rows if int(row["run"]) <= 3] == first


@pytest.mark.parametrize("old, new, column, saved", [
    ("mismatch_cost = 4", "mismatch_cost = 7", "mismatch_cost", {"0", "7"}),
    ("snowy_winter_weeks = 4", "snowy_winter_weeks = 5", "snowy_winter_weeks", {"5"}),
])
def test_runs_made_with_other_settings_are_never_joined(tmp_path, old, new, column, saved):
    finished_set(tmp_path)
    rows = finished_set(tmp_path, TINY_SET.replace(old, new))

    assert {row[column] for row in rows} == saved
    assert len(rows) == 6 * 6


LONG_SET = TINY_SET.replace("end_year = 1955", "end_year = 2100").replace(
    "hares_per_square = 50", "hares_per_square = 3000")


def slim_processes():
    """The seeds of every SLiM process that is running this project's model."""
    listed = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
    return {line.split(" -s ")[1].split()[0] for line in listed.splitlines()
            if "hares.slim" in line and " -s " in line}


def wait_until(condition):
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline, "waited a minute for nothing"
        time.sleep(0.02)


@pytest.mark.parametrize("stop", [signal.SIGKILL, signal.SIGINT])
def test_a_stopped_set_continues_where_it_left_off(tmp_path, stop):
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    whole.mkdir()
    stopped.mkdir()
    complete = finished_set(whole, LONG_SET)
    seeds = {row["seed"] for row in complete}

    process = subprocess.Popen(command(stopped, LONG_SET, "--at-once", "2"), cwd=PROJECT,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_until(lambda: kept_runs(stopped))
    process.send_signal(stop)
    process.wait()
    wait_until(lambda: not seeds & slim_processes())  # none is left running unseen
    kept = kept_runs(stopped)
    assert 0 < len(kept) < 6
    assert not (stopped / "table.csv.gz").exists()

    assert finished_set(stopped, LONG_SET) == complete
    assert kept.items() <= kept_runs(stopped).items()


def test_two_commands_cannot_work_on_the_same_set_at_once(tmp_path):
    process = subprocess.Popen(command(tmp_path, LONG_SET), cwd=PROJECT, stdout=subprocess.PIPE, text=True)
    process.stdout.readline()  # it has started

    second = run_set(tmp_path, LONG_SET)

    assert second.returncode != 0
    assert "Another command is already working on" in second.stderr
    process.communicate()
    assert process.returncode == 0
    assert len(joined_table(tmp_path)) == 6 * 151


def test_one_failed_run_is_reported_and_the_others_are_kept(tmp_path):
    seeds = {(row["settings"], row["run"]): row["seed"] for row in finished_set(tmp_path)}
    folder = tmp_path / "broken"
    folder.mkdir()
    # A stand-in for SLiM that crashes for one seed and otherwise runs the real one.
    slim = folder / "slim"
    real = subprocess.run([sys.executable, "-c", "import run; print(run.find_slim())"],
                          cwd=PROJECT, capture_output=True, text=True).stdout.strip()
    slim.write_text(f'#!/bin/sh\n[ "$2" = {seeds["cost", "2"]} ] && exit 1\nexec "{real}" "$@"\n')
    slim.chmod(0o755)

    broken = run_set(folder, PATH=f"{folder}:{os.environ['PATH']}")

    assert broken.returncode != 0
    assert "Failed: cost, run 2" in broken.stderr
    assert not (folder / "table.csv.gz").exists()
    assert len(kept_runs(folder)) == 5
    assert finished_set(folder) == joined_table(tmp_path)


@pytest.mark.parametrize("correct, mistake, named_in_message", [
    ("repeats = 3", "", "repeats"),
    ("repeats = 3", "repeats = 0", "repeats"),
    ("repeats = 3", 'repeats = 3\nname = "x"', "name"),
    ("mismatch_cost = 4", "", "mismatch_cost"),
    ("mismatch_cost = 4", "mismatch_cost = 4\nseed = 5", "seed"),
    ('name = "cost"', 'name = "no cost"', "no cost"),
    ('name = "cost"', "", "name"),
])
def test_a_mistake_in_a_set_is_named_and_runs_nothing(tmp_path, correct, mistake, named_in_message):
    assert TINY_SET.count(correct) == 1
    finished = run_set(tmp_path, TINY_SET.replace(correct, mistake))

    assert finished.returncode != 0
    assert named_in_message in finished.stderr
    assert "Traceback" not in finished.stderr
    assert [path.name for path in tmp_path.iterdir()] == ["set.toml"]


def test_killing_the_command_also_stops_its_slim_processes(tmp_path):
    # Without help, these runs would go on for minutes.
    endless = LONG_SET.replace("end_year = 2100", "end_year = 60000")
    before = slim_processes()
    process = subprocess.Popen(command(tmp_path, endless, "--at-once", "2"), cwd=PROJECT,
                               stdout=subprocess.DEVNULL)
    wait_until(lambda: len(slim_processes() - before) == 2)
    started = slim_processes() - before

    process.kill()
    process.wait()

    time.sleep(3)
    assert not started & slim_processes()


def test_the_example_set_for_the_readme_runs(tmp_path):
    example = (PROJECT / "settings" / "example-set.toml").read_text()

    rows = finished_set(tmp_path, example)

    assert len({(row["settings"], row["run"]) for row in rows}) == 12
    assert len(rows) == 12 * 3 * 51
    # The story the README tells: without movement, the white square never gains the variant.
    assert all(row["brown_variant_frequency"] == "0.0" for row in rows
               if row["square"] == "A1" and row["movement"] == "off")
    assert any(float(row["brown_share"]) > 0 for row in rows
               if row["square"] == "A1" and row["movement"] == "on")


@pytest.mark.parametrize("damage", [
    lambda whole: whole[:len(whole) // 2],
    lambda whole: whole[:-100],
    lambda whole: whole[:-60] + bytes([whole[-60] ^ 255]) + whole[-59:],
    lambda whole: whole + b"extra",
    lambda whole: b"",
    lambda whole: gzip.compress(gzip.decompress(whole).rsplit(b"\n", 2)[0] + b"\n"),
], ids=["half", "end cut off", "one wrong byte", "extra bytes", "empty", "one row short"])
def test_a_damaged_run_is_done_again(tmp_path, damage):
    complete = finished_set(tmp_path)
    run = tmp_path / "table-runs" / sorted(kept_runs(tmp_path))[0]
    run.write_bytes(damage(run.read_bytes()))

    finished = run_set(tmp_path)

    assert "5 of 6 runs are already finished" in finished.stdout
    assert joined_table(tmp_path) == complete


def test_a_stopped_set_leaves_no_table_from_older_settings(tmp_path):
    finished_set(tmp_path)

    process = subprocess.Popen(
        command(tmp_path, LONG_SET, "--at-once", "1"), cwd=PROJECT, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, text=True, start_new_session=True)
    wait_until(lambda: len(kept_runs(tmp_path)) == 7)
    os.killpg(process.pid, signal.SIGINT)  # what Ctrl-C does in a terminal
    _, message = process.communicate()

    assert not (tmp_path / "table.csv.gz").exists()
    assert "Finished runs are kept" in message
    assert "Traceback" not in message
    assert "ValueError" not in message


def test_changing_the_model_during_a_set_does_not_change_its_later_runs(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(PROJECT / "run.py", project)
    shutil.copytree(PROJECT / "simulation", project / "simulation")
    complete = finished_set(tmp_path, LONG_SET)
    copy = tmp_path / "copy"
    copy.mkdir()

    process = subprocess.Popen(command(copy, LONG_SET, "--at-once", "1"), cwd=project,
                               stdout=subprocess.DEVNULL)
    wait_until(lambda: kept_runs(copy))
    (project / "simulation" / "hares.slim").write_text("not a model")
    process.wait()

    assert process.returncode == 0
    assert joined_table(copy) == complete
