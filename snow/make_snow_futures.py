"""Measure each square's whole snow season today, for the three snow futures.

Run from the project root, after snow/make_snowy_weeks.py:
  python snow/make_snow_futures.py

It saves two files in results/:
  snow-season-today.csv   one row per square: today's winter and whole-season snow, and when
                          each future leaves it with no snowy weeks
  snow-futures.png        snowy winter weeks from 1950 to 2100 in five squares

Today is the six snow years that end in 2021 to 2026, the same years as the last period of
snowy-weeks.csv. A snow year runs from September to August, as in the Mills map, so it holds
the whole season. Snow days are counted the same way as winter weeks: the share of ground
covered, added up over the days. The futures shrink each winter by the same share as this
whole season (simulation/snow_futures.py).

Why Copernicus and not the Mills snow days: the winter weeks are Copernicus, so the share
lost must come from the same snow, or a winter could lose more than its season holds. In 187
squares today's Copernicus winter alone has more snow days than the Mills whole year. The
Mills map also ends in 2015, and Copernicus is used as it is.
"""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # save the figure without opening a window
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "simulation"))
from make_snowy_weeks import (  # noqa: E402
    SNOW, SQUARES, WEEKS_TABLE, WINTER_WEEKS, read_snow, read_squares, save, snow_days, to_squares,
)
from snow_futures import FUTURES, LAST_WINTER, TODAY, future_snow_changes  # noqa: E402

SEASON_TABLE = PROJECT / "results" / "snow-season-today.csv"
FIGURE = PROJECT / "results" / "snow-futures.png"
TODAY_YEARS = (2021, TODAY)
SNOW_YEAR_STARTS = 9  # September, as in the Mills map
WINTER_DAYS = 121  # December to March, which the 16 winter weeks stand for

# One square from each kind of place, west to east.
FIGURE_SQUARES = {
    "A3": "Lowland near Bellingham",
    "F8": "West Cascades",
    "O13": "Mixed area, with Mills hares",
    "L25": "East slope",
    "U27": "Dry Columbia Basin",
}
INK, QUIET, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"none": "#257de0", "moderate": "#f47230", "severe": "#00b894"}  # validated slots 1-3
LABELS = {"none": "No further loss", "moderate": "Moderate (40 days)", "severe": "Severe (69 days)"}


def weeks_by_period():
    """For each square, its (first winter, snowy weeks) in each period, in order."""
    periods = {}
    with WEEKS_TABLE.open(newline="") as file:
        for row in csv.DictReader(file):
            periods.setdefault(row["square"], []).append(
                (int(row["first_winter"]), float(row["snowy_winter_weeks"])))
    for found in periods.values():
        found.sort()
    return periods


def snow_of_each_winter(periods, season, future):
    """Snowy weeks in every winter from 1951 to 2100, as the simulation would get them."""
    changes = dict(periods) | dict(future_snow_changes(periods[-1][1], season, future))
    weeks, snow = None, {}
    for winter in range(periods[0][0], LAST_WINTER + 1):
        weeks = changes.get(winter, weeks)
        snow[winter] = weeks
    return snow


def first_winter_without_snow(periods, season, future):
    """The first winter a future leaves the square with no snowy weeks, or blank if none does."""
    later = future_snow_changes(periods[-1][1], season, future)
    return next((winter for winter, weeks in later if weeks == 0), "")


def draw(periods, seasons):
    """Snowy weeks over time in FIGURE_SQUARES: the past in black, then one line per future."""
    figure, panels = plt.subplots(1, len(FIGURE_SQUARES), figsize=(15, 3.8), sharey=True,
                                  layout="constrained")
    figure.get_layout_engine().set(wspace=0.06)  # keep 2100 clear of the next panel's 1950
    for panel, (name, place) in zip(panels, FIGURE_SQUARES.items()):
        for future in reversed(list(FUTURES)):  # no further loss drawn last, on top
            snow = snow_of_each_winter(periods[name], seasons[name], future)
            winters = [w for w in snow if w >= TODAY]
            panel.step(winters, [snow[w] for w in winters], where="post",
                       color=COLORS[future], linewidth=2, label=LABELS[future])
        past = snow_of_each_winter(periods[name], seasons[name], "none")
        winters = [w for w in past if w <= TODAY]
        panel.step(winters, [past[w] for w in winters], where="post", color=INK, linewidth=2,
                   label="Past (Copernicus)")
        panel.axvline(TODAY, color=QUIET, linewidth=1, linestyle=(0, (2, 2)))
        panel.set_title(f"{name}: {place}\nseason today {seasons[name]:.0f} snow days",
                        loc="left", color=INK, fontsize=10)
        panel.set(xlim=(1950, LAST_WINTER), ylim=(0, 16.5), xticks=[1950, 2000, 2026, 2100])
        panel.set_yticks([0, 4, 8, 12, 16])
        panel.grid(axis="y", color=GRID, linewidth=0.8)
        panel.set_axisbelow(True)
        panel.tick_params(colors=QUIET, length=0, pad=6)
        panel.spines[:].set_visible(False)
    panels[0].set_ylabel("Snowy weeks of the 16-week winter", color=QUIET)
    panels[0].annotate("today", (TODAY, 16.2), (3, 0), textcoords="offset points",
                       color=QUIET, fontsize=9, va="center")
    handles, labels = panels[0].get_legend_handles_labels()
    order = [3, 2, 1, 0]  # past, then none, moderate, severe
    figure.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center",
                  ncols=4, frameon=False, labelcolor=INK)
    figure.suptitle("Each square's winter shrinks by the same share as its whole snow season. "
                    "A short season can lose all its snow.", x=0.01, ha="left", color=INK)
    figure.savefig(FIGURE, dpi=200)
    plt.close(figure)


def main():
    """Work out each square's snow season today and its snowy weeks under the three futures."""
    for needed, script in ((SNOW, "snow/download_snow.py"), (SQUARES, "snow/make_squares.py"),
                           (WEEKS_TABLE, "snow/make_snowy_weeks.py")):
        if not needed.exists():
            sys.exit(f"Missing {needed}. Run python {script} first.")
    squares = read_squares()
    snow = read_snow()
    cover = to_squares(snow, squares)
    season, _ = snow_days(cover, snow["valid_time"].to_index(), *TODAY_YEARS, range(1, 13),
                          starts_in=SNOW_YEAR_STARTS)
    periods = weeks_by_period()
    seasons = {s["square"]: round(float(days), 1) for s, days in zip(squares, season)}

    rows = []
    for square in squares:
        name = square["square"]
        first, weeks = periods[name][-1]
        assert first == TODAY_YEARS[0], f"{name}: the last period should start in {TODAY_YEARS[0]}"
        winter_days = weeks / WINTER_WEEKS * WINTER_DAYS
        assert winter_days <= seasons[name] + 0.5, f"{name}: winter has more snow than its season"
        rows.append({
            "square": name, "snowy_winter_weeks_today": weeks, "season_snow_days_today": seasons[name],
            "mills_snow_days_2000_2015": round(square["snow_days"], 1),
            **{f"no_snow_from_winter_{future}": first_winter_without_snow(periods[name], seasons[name], future)
               for future in ("moderate", "severe")},
        })
    save(SEASON_TABLE, rows)
    draw(periods, seasons)

    days = np.array(list(seasons.values()))
    print(f"Whole snow season today: {days.min():.0f} to {days.max():.0f} snow days, "
          f"median {np.median(days):.0f}")
    for future, lost in FUTURES.items():
        if lost:
            gone = sum(1 for row in rows if row[f"no_snow_from_winter_{future}"])
            print(f"{future}: {gone} squares have a season under {lost} days and lose all their snow")
    print(f"Saved {SEASON_TABLE} and {FIGURE}")


if __name__ == "__main__":
    main()
