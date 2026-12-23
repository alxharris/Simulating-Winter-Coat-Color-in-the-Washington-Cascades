"""Runs the project the way a person would and checks the results table.

When the settings are wrong there is no table, so those tests check the message.
"""

import csv
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

import pytest

PROJECT = Path(__file__).resolve().parent.parent

TINY_WORLD = """
name = "tiny"
run = 1
seed = 42
start_year = 1950
end_year = 1955
hares_per_square = 50
mismatch_cost = 0
minimum_brown_variant_frequency = 0
movement = false
movement_rate = 10

[[squares]]
name = "A1"
row = 1
column = 1
starting_hares = 50
starting_brown_share = 25
snowy_winter_weeks = 8
"""


def tiny_world(**changes):
    """The tiny world with some of its settings changed. It starts full unless told otherwise."""
    if "hares_per_square" in changes:
        changes.setdefault("starting_hares", changes["hares_per_square"])
    world = TINY_WORLD
    for name, value in changes.items():
        world, found = re.subn(rf"(?m)^{name} = .*$", f"{name} = {value}", world)
        assert found == 1, f"{name} is not in the tiny world"
    return world


def grid(squares, **changes):
    """A tiny world with several squares, given as {name: {setting: value}}.

    Rows are letters from north to south and columns are numbers from west to east.
    """
    world, square = tiny_world(**changes).split("[[squares]]")
    for name, settings in squares.items():
        settings = {"name": f'"{name}"', "row": "ABCDEFGH".index(name[0]) + 1,
                    "column": int(name[1:])} | settings
        text = square
        for setting, value in settings.items():
            text, found = re.subn(rf"(?m)^{setting} = .*$", f"{setting} = {value}", text)
            assert found == 1, f"{setting} is not a setting of a square"
        world += "[[squares]]" + text
    return world


def run_command(folder, settings_text):
    settings = folder / "settings.toml"
    table = folder / "table.csv"
    settings.write_text(settings_text)
    finished = subprocess.run(
        [sys.executable, "run.py", str(settings), "--output", str(table)],
        cwd=PROJECT, capture_output=True, text=True,
    )
    return finished, table


def results_table(folder, settings_text=TINY_WORLD):
    finished, table = run_command(folder, settings_text)
    assert finished.returncode == 0, finished.stderr
    with table.open(newline="") as file:
        return list(csv.DictReader(file))


def test_one_command_saves_a_row_for_every_year_of_one_square(tmp_path):
    rows = results_table(tmp_path)

    assert [row["year"] for row in rows] == ["1950", "1951", "1952", "1953", "1954", "1955"]
    for row in rows:
        assert row["square"] == "A1"
        assert row["run"] == "1"
        assert row["seed"] == "42"
        assert row["settings"] == "tiny"
        assert 0 < int(row["hares"]) <= 50
        assert 0 <= float(row["brown_share"]) <= 100
        assert 0 <= float(row["brown_variant_frequency"]) <= 1


def by_square(rows):
    """The rows of each square, in order of year."""
    squares = {}
    for row in rows:
        squares.setdefault(row["square"], []).append(row)
    return squares


def test_many_squares_each_keep_their_own_settings(tmp_path):
    rows = results_table(tmp_path, grid({
        "A1": {"starting_hares": 10, "starting_brown_share": 0, "snowy_winter_weeks": 16},
        "A2": {"starting_hares": 20, "starting_brown_share": 100, "snowy_winter_weeks": 0},
        "C1": {"starting_hares": 30, "starting_brown_share": 0, "snowy_winter_weeks": 0},
    }, mismatch_cost=4))

    assert len(rows) == 3 * 6
    squares = by_square(rows)
    # Births for all-white squares are worked by hand below; all-brown on bare
    # ground is matched all winter, so it needs no adjustment.
    for name, row, column, hares, brown_share, weeks, adjustment in [
        ("A1", "1", "1", "10", 0, "16", 1.0),
        ("A2", "1", "2", "20", 100, "0", 1.0),
        ("C1", "3", "1", "30", 0, "0", 2.31),
    ]:
        assert [year["year"] for year in squares[name]] == [str(y) for y in range(1950, 1956)]
        assert squares[name][0]["hares"] == hares
        for year in squares[name]:
            assert (year["row"], year["column"]) == (row, column)
            assert year["starting_hares"] == hares
            assert float(year["starting_brown_share"]) == brown_share
            assert year["snowy_winter_weeks"] == weeks
            assert float(year["birth_adjustment"]) == pytest.approx(adjustment, abs=0.02)
            if year["hares"] != "0":
                assert float(year["brown_share"]) == brown_share


BLOCK = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"]


def movement_in_a_block(folder, movement_rate):
    """Young weaned, left and arrived in each square of a 3 by 3 block, over five repeats."""
    totals = {name: {"young_weaned": 0, "young_left": 0, "young_arrived": 0} for name in BLOCK}
    for seed in range(1, 6):
        for row in results_table(folder, grid(
            {name: {} for name in BLOCK},
            seed=seed, hares_per_square=1000, movement="true", movement_rate=movement_rate,
        )):
            if row["year"] != "1950":
                for column in totals[row["square"]]:
                    totals[row["square"]][column] += int(row[column])
    return totals


@pytest.mark.parametrize("movement_rate", [10, 5])
def test_the_chosen_share_of_young_leaves_every_square(tmp_path, movement_rate):
    # Corners have two neighbors, sides three and the middle four, but all send out the same share.
    for counts in movement_in_a_block(tmp_path, movement_rate).values():
        left = 100 * counts["young_left"] / counts["young_weaned"]
        assert left == pytest.approx(movement_rate, rel=0.07)


def test_movers_choose_equally_among_the_squares_that_share_an_edge(tmp_path):
    # Worked by hand. If every square weans 100 young and sends out 10:
    #   a corner gets a third of the movers from 2 sides:                  2 x 10/3 = 6.7
    #   a side gets half from 2 corners and a quarter from the middle: 2 x 5 + 2.5 = 12.5
    #   the middle gets a third from 4 sides:                             4 x 10/3 = 13.3
    totals = movement_in_a_block(tmp_path, 10)
    per_square = mean(counts["young_weaned"] for counts in totals.values())

    for names, expected in [(["A1", "A3", "C1", "C3"], 6.7), (["A2", "B1", "B3", "C2"], 12.5), (["B2"], 13.3)]:
        for name in names:
            arrived = 100 * totals[name]["young_arrived"] / per_square
            assert arrived == pytest.approx(expected, rel=0.1)


def test_every_young_hare_that_leaves_arrives_in_another_square(tmp_path):
    rows = results_table(tmp_path, grid(
        {"A1": {}, "A2": {}, "A4": {}, "B2": {}, "B4": {}}, hares_per_square=200, movement="true"))

    for year in range(1951, 1956):
        this_year = [row for row in rows if row["year"] == str(year)]
        left = sum(int(row["young_left"]) for row in this_year)
        assert left > 0
        assert sum(int(row["young_arrived"]) for row in this_year) == left


def test_each_young_hare_moves_once_and_adults_never_move(tmp_path):
    # At a rate of 100%, every young hare changes places. Brown parents have brown young
    # and white parents white ones, so color shows where each hare was born.
    for seed in range(1, 6):
        squares = by_square(results_table(tmp_path, grid(
            {"A1": {"starting_brown_share": 100}, "A2": {"starting_brown_share": 0}},
            seed=seed, hares_per_square=500, starting_hares=200, end_year=1951,
            movement="true", movement_rate=100,
        )))
        brown, white = squares["A1"][1], squares["A2"][1]
        for square, other in [(brown, white), (white, brown)]:
            assert square["young_left"] == square["young_weaned"] == other["young_arrived"]
            assert int(square["young_survivors"]) > 0

        brown_hares = float(brown["brown_share"]) / 100 * int(brown["hares"])
        assert brown_hares == pytest.approx(int(brown["hares"]) - int(brown["young_survivors"]))
        brown_hares = float(white["brown_share"]) / 100 * int(white["hares"])
        assert brown_hares == pytest.approx(int(white["young_survivors"]))


def test_older_adults_never_move_either(tmp_path):
    # A1 starts with nearly all the hares, so after one year its hares are adults and
    # A2's are young. A year later, about 34% of each should still be where they were.
    before = {"A1": 0, "A2": 0}
    adults_after = {"A1": 0, "A2": 0}
    for seed in range(1, 6):
        for name, rows in by_square(results_table(tmp_path, grid(
            {"A1": {"starting_hares": 4000}, "A2": {"starting_hares": 4}},
            seed=seed, hares_per_square=100000, end_year=1952, movement="true", movement_rate=100,
        ))).items():
            before[name] += int(rows[1]["hares"])
            adults_after[name] += int(rows[2]["hares"]) - int(rows[2]["young_survivors"])

    for name in before:
        assert 100 * adults_after[name] / before[name] == pytest.approx(34, abs=2)


def test_the_order_squares_are_listed_in_does_not_change_their_neighbors(tmp_path):
    # Every square but C3 has a neighbor, so at 100% only C3 keeps its young.
    for row in results_table(tmp_path, grid(
        {"B2": {}, "A1": {}, "C3": {}, "A2": {}, "B1": {}},
        hares_per_square=200, movement="true", movement_rate=100,
    )):
        if row["year"] != "1950":
            assert int(row["young_weaned"]) > 0
            assert row["young_left"] == ("0" if row["square"] == "C3" else row["young_weaned"])


def test_no_hare_crosses_two_squares_in_one_year(tmp_path):
    for seed in range(1, 11):
        squares = by_square(results_table(tmp_path, grid(
            {"A1": {"starting_brown_share": 100}, "A2": {"starting_brown_share": 0},
             "A3": {"starting_brown_share": 0}},
            seed=seed, hares_per_square=200, movement="true", movement_rate=100,
        )))
        assert float(squares["A2"][1]["brown_variant_frequency"]) > 0
        assert float(squares["A3"][1]["brown_variant_frequency"]) == 0
        assert float(squares["A3"][-1]["brown_variant_frequency"]) > 0


def test_young_stay_where_they_are_if_no_square_shares_an_edge(tmp_path):
    # B2 and B4 touch A3 only at a corner, and A5 is across a gap.
    for row in results_table(tmp_path, grid(
        {"A3": {}, "A5": {}, "B2": {}, "B4": {}, "D4": {}}, movement="true", movement_rate=100)):
        if row["year"] != "1950":
            assert int(row["young_weaned"]) > 0
            assert (row["young_left"], row["young_arrived"]) == ("0", "0")


def test_young_are_counted_as_weaned_where_they_were_born(tmp_path):
    # A1 has 1000 females and A2 has one. Each weans 5.16 young, worked out further down.
    weaned = {"A1": [], "A2": []}
    for seed in range(1, 21):
        squares = by_square(results_table(tmp_path, grid(
            {"A1": {"starting_hares": 2000}, "A2": {"starting_hares": 2}},
            seed=seed, hares_per_square=5000, end_year=1951, movement="true", movement_rate=50,
        )))
        for name, rows in squares.items():
            weaned[name].append(int(rows[1]["young_weaned"]))

    assert mean(weaned["A1"]) == pytest.approx(5160, rel=0.02)
    assert mean(weaned["A2"]) == pytest.approx(5.16, abs=2)


def test_movers_face_the_winter_of_the_square_they_move_to(tmp_path):
    # All hares are white and one mismatched week is deadly, so a whole year on bare
    # ground kills every hare and a year on snow kills none beyond the usual deaths.
    arrived = survived = 0
    for seed in range(1, 6):
        squares = by_square(results_table(tmp_path, grid(
            {"A1": {"snowy_winter_weeks": 0}, "A2": {"snowy_winter_weeks": 16}},
            seed=seed, hares_per_square=20000, starting_hares=500, starting_brown_share=0,
            end_year=1951, mismatch_cost=100, movement="true", movement_rate=100,
        )))
        bare, snowy = squares["A1"][1], squares["A2"][1]
        assert int(bare["young_arrived"]) > 0
        assert bare["hares"] == "0"
        arrived += int(snowy["young_arrived"])
        survived += int(snowy["young_survivors"])

    assert 100 * survived / arrived == pytest.approx(31, abs=1)


def white_next_to_brown(folder, movement):
    """Ten repeats of an all-white square next to an all-brown one, for 20 years."""
    return [
        by_square(results_table(folder, grid(
            {"A1": {"starting_brown_share": 0}, "A2": {"starting_brown_share": 100}},
            seed=seed, hares_per_square=100, end_year=1970,
            minimum_brown_variant_frequency=0, movement=movement,
        )))
        for seed in range(1, 11)
    ]


def test_with_movement_the_brown_variant_appears_in_a_white_square_next_to_a_brown_one(tmp_path):
    for squares in white_next_to_brown(tmp_path, "true"):
        assert float(squares["A1"][0]["brown_variant_frequency"]) == 0
        assert float(squares["A1"][-1]["brown_variant_frequency"]) > 0


def test_without_movement_the_brown_variant_never_appears_there(tmp_path):
    for squares in white_next_to_brown(tmp_path, "false"):
        for row in squares["A1"]:
            assert float(row["brown_variant_frequency"]) == 0
            assert float(row["brown_share"]) == 0
        for row in squares["A1"][1:] + squares["A2"][1:]:
            assert (row["young_left"], row["young_arrived"]) == ("0", "0")


def test_an_empty_square_is_settled_only_with_movement(tmp_path):
    # At this cost few white hares live through a bare winter, so A1 soon dies out.
    # A2 has snow all winter and keeps sending young.
    def years_settled_again(movement):
        times = []
        for seed in range(1, 11):
            squares = by_square(results_table(tmp_path, grid(
                {"A1": {"starting_hares": 2, "snowy_winter_weeks": 0},
                 "A2": {"starting_hares": 200, "snowy_winter_weeks": 16}},
                seed=seed, hares_per_square=200, starting_brown_share=0, end_year=1980,
                mismatch_cost=20, movement=movement,
            )))
            hares = [int(row["hares"]) for row in squares["A1"]]
            assert len(hares) == 31
            assert 0 in hares
            assert int(squares["A2"][-1]["hares"]) > 0
            times.append(sum(
                before == 0 and after > 0 for before, after in zip(hares, hares[1:])))
        return times

    assert min(years_settled_again("true")) > 0
    assert max(years_settled_again("false")) == 0


def test_movement_never_takes_a_square_over_its_hare_limit(tmp_path):
    for seed in range(1, 11):
        for rows in by_square(results_table(tmp_path, grid(
            {name: {} for name in BLOCK}, seed=seed, hares_per_square=50, end_year=1970,
            movement="true", movement_rate=50,
        ))).values():
            assert max(int(row["hares"]) for row in rows) == 50


def test_the_hare_limit_does_not_favor_young_that_stayed_or_arrived(tmp_path):
    # Worked by hand for two full squares of 1000, with 30% movement and no mismatch cost.
    # 500 females wean 2580 young, and 31% or 800 survive beside 340 adults, so adults are
    # 340 / 1140 = 30%. In the brown square, the 30% of young that arrived are white.
    # Removing the 140 over the limit at random should leave both shares as they were.
    adults = young = white = 0
    for seed in range(1, 6):
        row = by_square(results_table(tmp_path, grid(
            {"A1": {"starting_brown_share": 100}, "A2": {"starting_brown_share": 0}},
            seed=seed, hares_per_square=1000, end_year=1951, movement="true", movement_rate=30,
        )))["A1"][1]
        assert row["hares"] == "1000"
        adults += 1000 - int(row["young_survivors"])
        young += int(row["young_survivors"])
        white += round(1000 * (1 - float(row["brown_share"]) / 100))

    assert 100 * adults / (adults + young) == pytest.approx(30, abs=2)
    assert 100 * white / young == pytest.approx(30, abs=3)


def test_movement_settings_are_saved_and_do_not_change_births(tmp_path):
    births = {}
    for movement, saved in [("true", "on"), ("false", "off")]:
        rows = results_table(tmp_path, grid(
            {"A1": {"snowy_winter_weeks": 2}, "A2": {}},
            mismatch_cost=4, movement=movement, movement_rate=5))
        for row in rows:
            assert (row["movement"], row["movement_rate"]) == (saved, "5")
        births[movement] = [(row["birth_adjustment"], row["young_born_per_female"]) for row in rows]

    assert births["true"] == births["false"]


def test_squares_with_the_same_settings_drift_apart(tmp_path):
    squares = by_square(results_table(tmp_path, grid(
        {"A1": {}, "A2": {}, "B1": {}}, hares_per_square=200, movement="false")))

    histories = {
        tuple((year["hares"], year["brown_variant_frequency"]) for year in rows[1:])
        for rows in squares.values()
    }
    assert len(histories) == 3


@pytest.mark.parametrize("world", [
    TINY_WORLD, grid({name: {} for name in BLOCK}, movement="true"),
], ids=["one square", "movement between squares"])
def test_same_settings_and_seed_give_identical_tables(tmp_path, world):
    _, first = run_command(tmp_path, world)
    first_bytes = first.read_bytes()
    _, second = run_command(tmp_path, world)

    assert second.read_bytes() == first_bytes


def test_a_different_seed_gives_different_hares(tmp_path):
    first = results_table(tmp_path)
    second = results_table(tmp_path, TINY_WORLD.replace("seed = 42", "seed = 43"))

    assert [row["brown_share"] for row in first] != [row["brown_share"] for row in second]


def test_first_year_matches_the_starting_brown_share(tmp_path):
    # 25% brown means half of all gene copies are brown: 0.5 x 0.5 = 0.25.
    first_year = results_table(tmp_path, tiny_world(hares_per_square=5000))[0]

    assert float(first_year["brown_variant_frequency"]) == 0.5
    assert abs(float(first_year["brown_share"]) - 25) < 3


def test_an_all_brown_square_stays_all_brown(tmp_path):
    world = TINY_WORLD.replace("starting_brown_share = 25", "starting_brown_share = 100")

    for row in results_table(tmp_path, world):
        assert float(row["brown_share"]) == 100
        assert float(row["brown_variant_frequency"]) == 1


def test_each_row_records_the_settings_it_came_from(tmp_path):
    for row in results_table(tmp_path, tiny_world(
        mismatch_cost=4, minimum_brown_variant_frequency=0.0124,
    )):
        assert row["hares_per_square"] == "50"
        assert row["mismatch_cost"] == "4"
        assert row["minimum_brown_variant_frequency"] == "0.0124"
        assert row["starting_hares"] == "50"
        assert row["starting_brown_share"] == "25"
        assert row["snowy_winter_weeks"] == "8"


def repeats(folder, **settings):
    """Five repeats of a large square with plenty of room to grow."""
    return [
        results_table(folder, tiny_world(
            seed=seed, hares_per_square=100000, starting_hares=5000, **settings))
        for seed in range(1, 6)
    ]


def survival(tables):
    """Percent of adults and of weaned young that live from each count to the next."""
    adults = young = adults_alive = young_alive = 0
    for rows in tables:
        for before, after in zip(rows, rows[1:]):
            adults += int(before["hares"])
            young += int(after["young_weaned"])
            adults_alive += int(after["hares"]) - int(after["young_survivors"])
            young_alive += int(after["young_survivors"])
    return 100 * adults_alive / adults, 100 * young_alive / young


def test_a_third_of_hares_survive_a_year_without_a_mismatch_cost(tmp_path):
    # Montana rates (ADR-0004), in a square that never fills up.
    adults, young = survival(repeats(tmp_path, mismatch_cost=0))

    assert adults == pytest.approx(34, abs=1)
    assert young == pytest.approx(31, abs=1)


def test_growth_stops_at_the_hare_limit(tmp_path):
    for seed in range(1, 11):
        hares = [int(row["hares"]) for row in results_table(tmp_path, tiny_world(
            seed=seed, hares_per_square=200, starting_hares=100, end_year=1980,
        ))]
        assert max(hares) == 200  # it fills up, and never goes over


@pytest.mark.parametrize("mismatch_cost, snowy_winter_weeks, starting_brown_share", [
    (0, 8, 25), (1, 0, 25), (4, 0, 0), (4, 16, 60), (7, 4, 25), (7, 16, 90),
])
def test_a_square_well_below_its_limit_grows_14_percent(
    tmp_path, mismatch_cost, snowy_winter_weeks, starting_brown_share,
):
    growth = []
    for seed in range(1, 21):
        start, later = results_table(tmp_path, tiny_world(
            seed=seed, hares_per_square=100000, starting_hares=2000, end_year=1951,
            mismatch_cost=mismatch_cost, snowy_winter_weeks=snowy_winter_weeks,
            starting_brown_share=starting_brown_share,
        ))
        growth.append(int(later["hares"]) / int(start["hares"]))

    assert mean(growth) == pytest.approx(1.14, abs=0.03)


def test_growth_of_14_percent_continues_year_after_year(tmp_path):
    # Worked by hand: 1.14 x 1.14 x 1.14 x 1.14 x 1.14 = 1.93 after five years.
    growth = []
    for seed in range(1, 21):
        rows = results_table(tmp_path, tiny_world(
            seed=seed, hares_per_square=100000, starting_hares=2000, mismatch_cost=0,
        ))
        growth.append(int(rows[-1]["hares"]) / int(rows[0]["hares"]))

    assert mean(growth) == pytest.approx(1.93, abs=0.06)


def test_three_hares_also_grow_14_percent(tmp_path):
    # An odd number cannot be half female, so the last hare must be either sex equally
    # often. Chance is large in tiny squares, so this needs many repeats.
    growth = []
    for seed in range(1, 301):
        rows = results_table(tmp_path, tiny_world(
            seed=seed, hares_per_square=1000, starting_hares=3, end_year=1951,
        ))
        growth.append(int(rows[1]["hares"]) / 3)

    assert mean(growth) == pytest.approx(1.14, abs=0.12)


# Worked by hand for an all-white square. With no mismatch cost, 14% growth needs
# 1.14 = 0.34 + 0.31 x young / 2, so 5.16 young weaned per female. Only 56% of
# newborns live to weaning, so 5.16 / 0.56 = 9.2 are born. If 52% survive the
# winter (4% for 16 weeks), it is 1.14 / 0.52 = 0.34 + 0.31 x young / 2, which
# gives 21.3 born, or 2.3 times as many. More than 20.7 is marked unrealistic.
@pytest.mark.parametrize("mismatch_cost, snowy_winter_weeks, adjustment, born, realistic", [
    (0, 0, 1.0, 9.2, "yes"),
    (4, 16, 1.0, 9.2, "yes"),
    (7, 8, 2.12, 19.5, "yes"),
    (4, 0, 2.31, 21.3, "no"),
    (7, 0, 4.13, 38.0, "no"),
])
def test_the_birth_adjustment_is_saved_and_unrealistic_births_stand_out(
    tmp_path, mismatch_cost, snowy_winter_weeks, adjustment, born, realistic,
):
    rows = results_table(tmp_path, tiny_world(
        starting_brown_share=0, mismatch_cost=mismatch_cost, snowy_winter_weeks=snowy_winter_weeks,
    ))

    for row in rows:  # the same every year, because births never change during a run
        assert float(row["birth_adjustment"]) == pytest.approx(adjustment, abs=0.02)
        assert float(row["young_born_per_female"]) == pytest.approx(born, abs=0.2)
        assert row["births_realistic"] == realistic


def test_females_raise_the_number_of_young_that_was_saved(tmp_path):
    # Half of the 5000 hares are female, and 56% of newborns live to weaning.
    tables = repeats(tmp_path, end_year=1951, mismatch_cost=4, snowy_winter_weeks=4)

    weaned_per_female = mean(int(rows[1]["young_weaned"]) for rows in tables) / 2500
    saved = float(tables[0][1]["young_born_per_female"])
    assert weaned_per_female / 0.56 == pytest.approx(saved, rel=0.02)


@pytest.mark.parametrize("mismatch_cost", [30, 99])
def test_a_square_can_shrink_and_die_out_without_stopping_the_run(tmp_path, mismatch_cost):
    # At these costs almost no hare survives a bare winter, however many are born.
    for seed in range(1, 11):
        rows = results_table(tmp_path, tiny_world(
            seed=seed, hares_per_square=500, end_year=1970, starting_brown_share=0,
            mismatch_cost=mismatch_cost, snowy_winter_weeks=0,
        ))
        hares = [int(row["hares"]) for row in rows]
        assert len(hares) == 21
        assert hares == sorted(hares, reverse=True)
        assert hares[-1] == 0
        assert rows[-1]["brown_share"] == ""
        assert rows[0]["births_realistic"] == "no"


# Worked by hand: a hare mismatched for every week of a 16-week winter survives
# with chance 0.99^16 = 85%, 0.96^16 = 52% or 0.93^16 = 31%. With 8 mismatched
# weeks at 4% it is 0.96^8 = 72%. Weeks can be uneven or fractional:
# 0.96^12 = 61% against 0.96^4 = 85%, and 0.93^13.5 = 38% against 0.93^2.5 = 83%.
# That comes on top of the 34% of adults and 31% of young who survive a year anyway.
# These worlds are large so that chance hardly moves the result.
@pytest.mark.parametrize("mismatch_cost, snowy_winter_weeks, white_survival, brown_survival", [
    (0, 0, 100, 100),
    (1, 0, 85, 100),
    (4, 0, 52, 100),
    (7, 0, 31, 100),
    (1, 16, 100, 85),
    (4, 16, 100, 52),
    (7, 16, 100, 31),
    (4, 8, 72, 72),
    (4, 4, 61, 85),
    (7, 2.5, 38, 83),
])
def test_both_colors_pay_the_same_cost_for_each_mismatched_week(
    tmp_path, mismatch_cost, snowy_winter_weeks, white_survival, brown_survival,
):
    for starting_brown_share, winter in [(0, white_survival), (100, brown_survival)]:
        adults, young = survival(repeats(
            tmp_path, end_year=1951, starting_brown_share=starting_brown_share,
            mismatch_cost=mismatch_cost, snowy_winter_weeks=snowy_winter_weeks,
        ))
        assert adults == pytest.approx(0.34 * winter, abs=1)
        assert young == pytest.approx(0.31 * winter, abs=1)


# Worked by hand: when half of all gene copies are brown, 25% of hares have two
# brown copies, 50% have one and 25% have none. Only the first group is brown.
# At 4% for 16 weeks, mismatched hares survive 52% of the time, so out of 100:
#   bare ground: 25 brown + 75 x 0.52 white = 64 alive, 39% of them brown
#   snow:        25 x 0.52 brown + 75 white = 88 alive, 15% of them brown
@pytest.mark.parametrize("snowy_winter_weeks, hares_alive, brown_share", [(0, 64, 39), (16, 88, 15)])
def test_a_hare_with_one_brown_copy_is_white(tmp_path, snowy_winter_weeks, hares_alive, brown_share):
    tables = repeats(
        tmp_path, end_year=1951, mismatch_cost=4, snowy_winter_weeks=snowy_winter_weeks)

    adults, young = survival(tables)
    assert adults == pytest.approx(0.34 * hares_alive, abs=1)
    assert young == pytest.approx(0.31 * hares_alive, abs=1)
    assert mean(float(rows[1]["brown_share"]) for rows in tables) == pytest.approx(brown_share, abs=2)


def test_young_get_one_copy_from_each_parent(tmp_path):
    # Worked by hand: if every brown hare dies in the first winter, the 75% left are
    # one third without the variant and two thirds with one copy, so a third of gene
    # copies are brown. One in nine of their young is brown and dies: 89% get through
    # the second winter. All adults are white by then, so they lose nobody to mismatch.
    tables = repeats(tmp_path, end_year=1952, mismatch_cost=100, snowy_winter_weeks=16)

    first_adults, first_young = survival([rows[:2] for rows in tables])
    assert first_adults == pytest.approx(0.34 * 75, abs=1)
    assert first_young == pytest.approx(0.31 * 75, abs=1)
    second_adults, second_young = survival([rows[1:] for rows in tables])
    assert second_adults == pytest.approx(34, abs=1)
    assert second_young == pytest.approx(0.31 * 89, abs=1)


def changes_in_brown_share(folder, **settings):
    """Change in brown share, in percentage points, over 20 years in each of 20 repeats."""
    changes = []
    for seed in range(1, 21):
        rows = results_table(folder, tiny_world(
            seed=seed, hares_per_square=500, end_year=1970, **settings,
        ))
        changes.append(float(rows[-1]["brown_share"]) - float(rows[0]["brown_share"]))
    return changes


def test_brown_share_has_no_steady_trend_without_a_mismatch_cost(tmp_path):
    changes = changes_in_brown_share(tmp_path, mismatch_cost=0, snowy_winter_weeks=0)

    # Chance moves single repeats either way, but they should nearly cancel out.
    assert min(changes) < 0 < max(changes)
    assert abs(mean(changes)) < 5


@pytest.mark.parametrize("mismatch_cost", [1, 4, 7])
def test_brown_share_rises_on_bare_ground_and_falls_on_snow(tmp_path, mismatch_cost):
    bare = changes_in_brown_share(tmp_path, mismatch_cost=mismatch_cost, snowy_winter_weeks=0)
    snow = changes_in_brown_share(tmp_path, mismatch_cost=mismatch_cost, snowy_winter_weeks=16)

    assert mean(bare) > 10
    assert mean(snow) < -10


def test_a_square_that_dies_out_has_no_brown_share(tmp_path):
    last_year = results_table(tmp_path, tiny_world(
        mismatch_cost=100, snowy_winter_weeks=8))[-1]

    assert last_year["year"] == "1955"
    assert last_year["hares"] == "0"
    assert last_year["brown_share"] == ""
    assert last_year["brown_variant_frequency"] == ""


def test_a_lone_survivor_has_no_young(tmp_path):
    # A square with room for two hares is soon down to one or none.
    lone_years = 0
    for seed in range(1, 11):
        rows = results_table(tmp_path, tiny_world(
            seed=seed, hares_per_square=2, end_year=1980, starting_brown_share=0,
            mismatch_cost=7, snowy_winter_weeks=0,
        ))
        assert len(rows) == 31
        assert rows[-1]["hares"] == "0"
        for before, after in zip(rows, rows[1:]):
            if before["hares"] == "1":
                lone_years += 1
                assert after["young_weaned"] == "0"
    assert lone_years > 0


def test_no_brown_hares_appear_without_the_brown_variant(tmp_path):
    for row in results_table(tmp_path, tiny_world(
        hares_per_square=500, end_year=2000, mismatch_cost=1, snowy_winter_weeks=0,
        starting_brown_share=0, minimum_brown_variant_frequency=0,
    )):
        assert float(row["brown_share"]) == 0
        assert float(row["brown_variant_frequency"]) == 0


@pytest.mark.parametrize("hares_per_square", [50, 500, 5000])
def test_brown_variant_frequency_never_starts_below_the_minimum(tmp_path, hares_per_square):
    first_year = results_table(tmp_path, tiny_world(
        hares_per_square=hares_per_square, starting_brown_share=0,
        minimum_brown_variant_frequency=0.0124,
    ))[0]

    # The nearest whole number of copies that is not below the minimum.
    frequency = float(first_year["brown_variant_frequency"])
    assert 0.0124 <= frequency < 0.0124 + 1 / (2 * hares_per_square)


def test_the_minimum_does_not_change_a_square_that_starts_above_it(tmp_path):
    first_year = results_table(tmp_path, tiny_world(minimum_brown_variant_frequency=0.0124))[0]

    assert float(first_year["brown_variant_frequency"]) == 0.5


@pytest.mark.parametrize("correct, mistake, named_in_message", [
    ("hares_per_square = 50", "hares_per_squre = 50", "hares_per_squre"),
    ("seed = 42", "", "seed"),
    ("hares_per_square = 50", "hares_per_square = 1", "hares_per_square"),
    ("hares_per_square = 50", "hares_per_square = 10000000", "hares_per_square"),
    ("starting_hares = 50", "starting_hares = 51", "starting_hares"),
    ("end_year = 1955", "end_year = 1940", "end_year"),
    ("starting_brown_share = 25", "starting_brown_share = 125", "starting_brown_share"),
    ("mismatch_cost = 0", "mismatch_cost = -4", "mismatch_cost"),
    ("minimum_brown_variant_frequency = 0", "minimum_brown_variant_frequency = 1.24",
     "minimum_brown_variant_frequency"),
    ("snowy_winter_weeks = 8", "snowy_winter_weeks = 17", "snowy_winter_weeks"),
    ("[[squares]]", "[[square]]", "square"),
    ("movement = false", 'movement = "on"', "movement"),
    ("movement_rate = 10", "movement_rate = 110", "movement_rate"),
    ("movement_rate = 10", "movement_rate = true", "movement_rate"),
    ("row = 1", "row = 0", "row"),
    ("row = 1", "row = 2", "A1"),  # A1 is row 1, column 1
])
def test_a_settings_mistake_is_named_and_saves_nothing(tmp_path, correct, mistake, named_in_message):
    finished, table = run_command(tmp_path, TINY_WORLD.replace(correct, mistake))

    assert finished.returncode != 0
    assert named_in_message in finished.stderr
    assert "Traceback" not in finished.stderr
    assert not table.exists()


@pytest.mark.parametrize("second_square, named_in_message", [
    ({"name": '"A1"'}, "two squares are named A1"),
    ({"column": 1}, "A1 and A2 are both at row 1, column 1"),
    ({"row": 2}, "A2 should be named B2"),
])
def test_squares_that_clash_are_named_and_save_nothing(tmp_path, second_square, named_in_message):
    finished, table = run_command(tmp_path, grid({"A1": {}, "A2": second_square}))

    assert finished.returncode != 0
    assert named_in_message in finished.stderr
    assert "Traceback" not in finished.stderr
    assert not table.exists()


def test_a_world_without_squares_is_refused(tmp_path):
    world = TINY_WORLD.split("[[squares]]")[0] + "squares = []"
    finished, table = run_command(tmp_path, world)

    assert finished.returncode != 0
    assert "at least one square" in finished.stderr
    assert not table.exists()


# Ticket 15b: brown hares on snow can pay their own weekly cost.

BEFORE_BROWN_COST = PROJECT / "tests" / "before-brown-cost"


def test_without_a_brown_cost_hares_are_identical_to_before_it_existed(tmp_path):
    # table.csv was saved from settings.toml by run.py before brown_mismatch_cost was added.
    rows = results_table(tmp_path, (BEFORE_BROWN_COST / "settings.toml").read_text())
    with (BEFORE_BROWN_COST / "table.csv").open(newline="") as file:
        before = list(csv.DictReader(file))

    assert len(rows) == len(before)
    for row, old in zip(rows, before):
        assert {name: row[name] for name in old} == old
        assert row["brown_mismatch_cost"] == row["mismatch_cost"] == "4"


def with_brown_cost(world, brown_mismatch_cost):
    """A world in which brown hares on snow pay their own weekly cost."""
    return world.replace("[[squares]]", f"brown_mismatch_cost = {brown_mismatch_cost}\n\n[[squares]]", 1)


def test_the_cost_for_each_color_is_recorded(tmp_path):
    for row in results_table(tmp_path, tiny_world(mismatch_cost=4)):
        assert (row["mismatch_cost"], row["brown_mismatch_cost"]) == ("4", "4")
    for row in results_table(tmp_path, with_brown_cost(tiny_world(mismatch_cost=4), 1)):
        assert (row["mismatch_cost"], row["brown_mismatch_cost"]) == ("4", "1")


def winter_survival_with_brown_cost(folder, brown_mismatch_cost, **settings):
    """Survival of adults and young over one winter, in five repeats of a large square."""
    return survival([
        results_table(folder, with_brown_cost(tiny_world(
            seed=seed, hares_per_square=100000, starting_hares=5000, end_year=1951, **settings,
        ), brown_mismatch_cost))
        for seed in range(1, 6)
    ])


# Worked by hand, at a 4% cost for white hares and 16 weeks of snow:
#   brown at 4%: 0.96 ^ 16 = 52% survive the winter
#   brown at 2%: 0.98 ^ 16 = 72%
#   brown at 0%: 100%
@pytest.mark.parametrize("brown_mismatch_cost, brown_survival", [(4, 52), (2, 72), (0, 100)])
def test_a_lower_cost_on_snow_lets_more_brown_hares_survive_a_snowy_winter(
    tmp_path, brown_mismatch_cost, brown_survival,
):
    adults, young = winter_survival_with_brown_cost(
        tmp_path, brown_mismatch_cost,
        mismatch_cost=4, starting_brown_share=100, snowy_winter_weeks=16)

    assert adults == pytest.approx(0.34 * brown_survival, abs=1)
    assert young == pytest.approx(0.31 * brown_survival, abs=1)


def test_white_hares_on_bare_ground_still_pay_the_full_cost(tmp_path):
    # 0.96 ^ 16 = 52%, whatever brown hares pay.
    adults, young = winter_survival_with_brown_cost(
        tmp_path, 0, mismatch_cost=4, starting_brown_share=0, snowy_winter_weeks=0)

    assert adults == pytest.approx(0.34 * 52, abs=1)
    assert young == pytest.approx(0.31 * 52, abs=1)


def test_births_follow_the_cost_brown_hares_pay(tmp_path):
    # All brown on snow: at 0% they are never mismatched, so births need no adjustment.
    # At 4%, winter survival is 0.96 ^ 16 = 0.52, and births go up as in an all-white square.
    for brown_mismatch_cost, adjustment in [(0, 1.0), (4, 2.31)]:
        rows = results_table(tmp_path, with_brown_cost(tiny_world(
            mismatch_cost=4, starting_brown_share=100, snowy_winter_weeks=16), brown_mismatch_cost))
        assert float(rows[0]["birth_adjustment"]) == pytest.approx(adjustment, abs=0.02)


@pytest.mark.parametrize("brown_mismatch_cost", ["-1", "101", '"4"', "true"])
def test_a_wrong_brown_cost_is_named_and_saves_nothing(tmp_path, brown_mismatch_cost):
    finished, table = run_command(tmp_path, with_brown_cost(TINY_WORLD, brown_mismatch_cost))

    assert finished.returncode != 0
    assert "brown_mismatch_cost" in finished.stderr
    assert "Traceback" not in finished.stderr
    assert not table.exists()


# Ticket 16: snow can change between winters, while births keep the starting snow.

def with_snow_changes(world, snow_changes):
    """A world whose last square's snow changes, given as [winter, snowy weeks] pairs."""
    return world + f"snow_changes = {snow_changes}\n"


def test_snow_can_change_between_winters_while_births_keep_the_starting_snow(tmp_path):
    world = tiny_world(mismatch_cost=4, snowy_winter_weeks=0, hares_per_square=5000, end_year=1960)
    rows = results_table(tmp_path, with_snow_changes(world, "[[1956, 16]]"))
    share = {int(row["year"]): float(row["brown_share"]) for row in rows}

    # Each row shows the snow of the winter that ended that year. Winter 1956 is the first snowy one.
    assert [row["snowy_winter_weeks"] for row in rows] == ["0"] * 6 + ["16"] * 5
    assert share[1955] > share[1950] + 10  # bare ground favors brown hares
    assert share[1960] < share[1955] - 10  # then snow favors white hares
    # Births are set once, from the starting snow.
    unchanged = results_table(tmp_path, world)
    assert {row["birth_adjustment"] for row in rows} == {unchanged[0]["birth_adjustment"]}
    assert {row["young_born_per_female"] for row in rows} == {unchanged[0]["young_born_per_female"]}


def test_a_run_continued_with_more_snow_changes_is_identical_until_the_shorter_one_ends(tmp_path):
    # Like a snow future: the same seed, and the same snow until 1960, then different snow.
    world = grid({"A1": {"snowy_winter_weeks": 4}, "A2": {"snowy_winter_weeks": 12}},
                 mismatch_cost=4, movement="true", hares_per_square=200)
    shorter = results_table(tmp_path, with_snow_changes(world, "[[1953, 8]]").replace(
        "end_year = 1955", "end_year = 1960"))
    longer = results_table(tmp_path, with_snow_changes(world, "[[1953, 8], [1961, 0]]").replace(
        "end_year = 1955", "end_year = 1970"))

    assert {int(row["year"]) for row in shorter} == set(range(1950, 1961))
    assert {int(row["year"]) for row in longer} == set(range(1950, 1971))
    assert longer[:len(shorter)] == shorter


@pytest.mark.parametrize("snow_changes, named_in_message", [
    ("[[1950, 8]]", "after start_year"),           # births and the first year use snowy_winter_weeks
    ("[[1953, 8], [1952, 4]]", "in order"),
    ("[[1953, 8], [1953, 4]]", "in order"),
    ("[[1953, 17]]", "snow_changes"),
    ("[[1953]]", "snow_changes"),
    ("[[1953.5, 8]]", "snow_changes"),
    ('[[1953, "8"]]', "snow_changes"),
    ("[1953, 8]", "snow_changes"),
])
def test_a_snow_change_mistake_is_named_and_saves_nothing(tmp_path, snow_changes, named_in_message):
    finished, table = run_command(tmp_path, with_snow_changes(TINY_WORLD, snow_changes))

    assert finished.returncode != 0
    assert named_in_message in finished.stderr
    assert "Traceback" not in finished.stderr
    assert not table.exists()
