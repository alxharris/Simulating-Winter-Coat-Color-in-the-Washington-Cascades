"""The three snow futures, run the way a person would, checked in the results table (ticket 18).

Each future continues today's snow to 2100. A square's winter shrinks by the same share as its
whole snow season, which loses about 40 (moderate) or 69 (severe) days by late century.
"""

import sys

import pytest

from test_many_runs import finished_set

sys.path.insert(0, str(__import__("test_results_table").PROJECT / "simulation"))
from snow_futures import FUTURES, future_snow_changes  # noqa: E402

TODAY = 2026

# Two squares whose snow changed once in the past, then follows a future.
SET = """
repeats = 2
seed = 18
start_year = 2020
end_year = {end_year}
hares_per_square = 50
minimum_brown_variant_frequency = 0
movement_rate = 10

[[setups]]
name = "cost-4-movement-on"
mismatch_cost = 4
movement = true

[[squares]]
name = "A1"
row = 1
column = 1
starting_hares = 50
starting_brown_share = 40
snowy_winter_weeks = 12
snow_changes = [[2024, 10]{a1}]

[[squares]]
name = "A2"
row = 1
column = 2
starting_hares = 50
starting_brown_share = 60
snowy_winter_weeks = 6
snow_changes = [[2024, 5]{a2}]
"""


def future_set(future, end_year, a1_season=100, a2_season=50):
    """The tiny set under one future. Today's snow is 10 and 5 weeks."""
    def later(weeks, season):
        changes = future_snow_changes(weeks, season, future)
        return "".join(f", [{winter}, {weeks}]" for winter, weeks in changes)
    return SET.format(end_year=end_year, a1=later(10, a1_season), a2=later(5, a2_season))


def snow_by_year(rows, square):
    return {int(row["year"]): float(row["snowy_winter_weeks"])
            for row in rows if row["square"] == square and row["run"] == "1"}


def test_the_three_futures_are_identical_until_today_and_differ_after(tmp_path):
    tables = {}
    for future in FUTURES:
        folder = tmp_path / future
        folder.mkdir()
        tables[future] = finished_set(folder, future_set(future, end_year=2032))

    def until_today(rows):
        return [row for row in rows if int(row["year"]) <= TODAY]

    assert until_today(tables["none"]) == until_today(tables["moderate"]) == until_today(tables["severe"])
    assert len(until_today(tables["none"])) == 2 * 2 * (TODAY - 2020 + 1)
    for future in ("moderate", "severe"):
        later = snow_by_year(tables[future], "A1")
        assert all(later[year] < 10 for year in range(2027, 2033))
    assert set(snow_by_year(tables["none"], "A1").values()) == {12, 10}


# Worked by hand. A1: 10 weeks today and a 100-day season. A2: 5 weeks and a 50-day season.
# Severe loses 69 days by winter 2085, 69/59 more each winter from 2027.
#   A1 2027: 10 x (1 - 1.169/100) = 9.883     A1 2085 on: 10 x (1 - 69/100) = 3.1
#   A2 2027: 5 x (1 - 1.169/50) = 4.883       A2 2068: 5 x (1 - 49.12/50) = 0.088
#   A2 from 2069 (69 x 43/59 = 50.3 days lost, more than its season): 0
# Moderate loses 40 days by 2085: A1 6.0, A2 1.0, from 2085 to 2100.
@pytest.mark.parametrize("future, square, expected", [
    ("severe", "A1", {2026: 10, 2027: 9.883, 2056: 6.492, 2085: 3.1, 2100: 3.1}),
    ("severe", "A2", {2026: 5, 2027: 4.883, 2068: 0.088, 2069: 0, 2100: 0}),
    ("moderate", "A1", {2026: 10, 2085: 6.0, 2100: 6.0}),
    ("moderate", "A2", {2026: 5, 2085: 1.0, 2100: 1.0}),
    ("none", "A2", {2026: 5, 2085: 5, 2100: 5}),
])
def test_winter_snow_shrinks_with_the_whole_season_and_never_below_zero(tmp_path, future, square, expected):
    snow = snow_by_year(finished_set(tmp_path, future_set(future, end_year=2100)), square)
    for year, weeks in expected.items():
        assert snow[year] == pytest.approx(weeks, abs=0.001), year
    later = [snow[year] for year in range(TODAY, 2101)]
    assert all(after <= before for before, after in zip(later, later[1:]))
    assert min(later) >= 0
    # Gradual: no winter loses more than a severe year's share of the whole season (69/59 days)
    assert all(before - after <= later[0] * (69 / 59) / {"A1": 100, "A2": 50}[square] + 0.001
               for before, after in zip(later, later[1:]))
