"""The three futures' results tables, joined into one that says which future each row is (ticket 19)."""

import csv
import gzip
import sys

import pytest

from test_results_table import PROJECT

sys.path.insert(0, str(PROJECT / "simulation"))
from join_snow_futures import join_snow_futures  # noqa: E402


def saved_table(path, rows):
    with gzip.open(path, "wt", newline="") as file:
        file.write("square,year,hares\n" + "".join(f"{row}\n" for row in rows))
    return path


def test_every_row_keeps_its_values_and_names_its_future(tmp_path):
    tables = {
        "none": saved_table(tmp_path / "none.csv.gz", ["A1,1950,500", "A1,1951,480"]),
        "severe": saved_table(tmp_path / "severe.csv.gz", ["A1,1950,500"]),
    }

    rows = join_snow_futures(tables, tmp_path / "all.csv.gz")

    with gzip.open(tmp_path / "all.csv.gz", "rt", newline="") as file:
        assert list(csv.reader(file)) == [
            ["snow_future", "square", "year", "hares"],
            ["none", "A1", "1950", "500"],
            ["none", "A1", "1951", "480"],
            ["severe", "A1", "1950", "500"],
        ]
    assert rows == 3


def test_tables_with_different_columns_are_not_joined(tmp_path):
    other = tmp_path / "severe.csv.gz"
    with gzip.open(other, "wt") as file:
        file.write("square,hares\nA1,500\n")
    tables = {"none": saved_table(tmp_path / "none.csv.gz", ["A1,1950,500"]), "severe": other}

    with pytest.raises(SystemExit, match="columns"):
        join_snow_futures(tables, tmp_path / "all.csv.gz")
    assert not (tmp_path / "all.csv.gz").exists()
