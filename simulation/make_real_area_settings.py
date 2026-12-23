"""Write the settings of the real area, from 1950 to today and on to 2100.

    python simulation/make_real_area_settings.py

Reads results/squares.csv, results/starting-map.csv, results/snowy-weeks.csv and
results/snow-season-today.csv (snow/make_snow_futures.py), and saves
settings/real-area-to-today.toml and one set to 2100 for each snow future,
settings/snow-future-<future>.toml. Run them with:

    caffeinate -i python run.py settings/real-area-to-today.toml --at-once 6
    caffeinate -i python run.py settings/snow-future-severe.toml --at-once 6

Every square starts full, with 500 hares, and brown hares
pay the same cost as white ones. Snow changes at the
start of each snow period. Births use the first period's snow.

Seeds come from the set's seed, the setup's name and the repeat number (run.py,
seed_of_run). The snow futures keep the same three and add snow after today,
so each of their runs gets the same seed and is identical to this one until today.
"""

import csv
from pathlib import Path

from snow_futures import FUTURES, LAST_WINTER, TODAY, future_snow_changes

PROJECT = Path(__file__).resolve().parent.parent
SETTINGS = PROJECT / "settings"
OUTPUT = SETTINGS / "real-area-to-today.toml"

SEED = 16
REPEATS = 20
START_YEAR = 1950
HARES = 500
COSTS = [1, 4, 7]
MINIMUM_BROWN_VARIANT_FREQUENCY = 0.0124  # measured in Montana (spec); never reached on this map
MOVEMENT_RATE = 10


def read_table(name):
    """The rows of a table in results/, as dictionaries."""
    with (PROJECT / "results" / name).open(newline="") as file:
        return list(csv.DictReader(file))


def snow_by_square():
    """For each square, its snowy weeks in each period, as (first winter, weeks), in order."""
    periods = {}
    for row in read_table("snowy-weeks.csv"):
        periods.setdefault(row["square"], []).append((int(row["first_winter"]), row["snowy_winter_weeks"]))
    for square, found in periods.items():
        found.sort()
        if found[0][0] != START_YEAR + 1:
            raise SystemExit(f"{square}: the first period should start with winter {START_YEAR + 1}")
    return periods


def settings_text(future=None):
    """The set to today, or with a snow future, the same set continued to 2100.

    A future keeps everything up to today and only adds snow changes after it, so its runs
    have the same seeds and are identical to the runs to today until today.
    """
    brown = {row["square"]: row["brown_share"] for row in read_table("starting-map.csv")}
    snow = snow_by_square()
    season = {}
    if future is not None:
        season = {row["square"]: float(row["season_snow_days_today"])
                  for row in read_table("snow-season-today.csv")}
    if future is None:
        title = "# The real area from 1950 to today: 3 mismatch costs x movement off and on, 20 repeats."
    else:
        title = (f"# The real area from 1950 to {LAST_WINTER}, snow future '{future}' "
                 f"({FUTURES[future]} snow days lost by late century): 3 mismatch costs x movement "
                 f"off and on, 20 repeats.")
    lines = [
        title,
        "# Written by simulation/make_real_area_settings.py; edit that file instead.",
        "",
        f"repeats = {REPEATS}",
        f"seed = {SEED}                 # the same in all four real-area files, so runs match up to today",
        f"start_year = {START_YEAR}",
        f"end_year = {TODAY if future is None else LAST_WINTER}",
        f"hares_per_square = {HARES}",
        f"minimum_brown_variant_frequency = {MINIMUM_BROWN_VARIANT_FREQUENCY}",
        f"movement_rate = {MOVEMENT_RATE}",
    ]
    for cost in COSTS:
        for movement in ("off", "on"):
            lines += ["", "[[setups]]", f'name = "cost-{cost}-movement-{movement}"',
                      f"mismatch_cost = {cost}", f"movement = {'true' if movement == 'on' else 'false'}"]
    for square in read_table("squares.csv"):
        name = square["square"]
        (_, starting_weeks), *later = snow[name]
        past = [(winter, weeks) for winter, weeks in later if winter <= TODAY]
        if future is not None:
            today_weeks = float(past[-1][1] if past else starting_weeks)
            past += future_snow_changes(today_weeks, season[name], future)
        changes = ", ".join(f"[{winter}, {weeks}]" for winter, weeks in past)
        lines += ["", "[[squares]]", f'name = "{name}"', f"row = {square['row']}",
                  f"column = {square['column']}", f"starting_hares = {HARES}",
                  f"starting_brown_share = {brown[name]}", f"snowy_winter_weeks = {starting_weeks}",
                  f"snow_changes = [{changes}]"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(settings_text())
    print(f"Saved {OUTPUT}")
    for future in FUTURES:
        path = SETTINGS / f"snow-future-{future}.toml"
        path.write_text(settings_text(future))
        print(f"Saved {path}")
