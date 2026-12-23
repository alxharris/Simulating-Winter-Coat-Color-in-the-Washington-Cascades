"""Compare squares with similar snow.

Run from the project root, after the snow-future runs are joined:
  python analysis/similar_snow.py
It saves in results/:
  similar-snow.csv          one row per comparison: snow future, setup, snow group and the two starting groups
  similar-snow-with-19.csv  the same, grouped by the starting levels with the 19 records dated 1914-15
  similar-snow.md           the comparisons as readable tables, with the re-check beside the main result
  similar-snow.png          the figure: movement off

Squares are grouped by snowy winter weeks today and in 2100, two weeks to a group, so both sides
of a comparison have similar snow in both years. Within a snow group, squares are compared by
their starting group (by brown share in the 1950 starting map). Changes run from today to 2100,
in percentage points, counting every hare on a side once: brown share, and brown variant
frequency (the share of copies of the gene that are the brown variant). The difference is the
first side's change minus the second's, worked out in each repeat.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"
sys.path.insert(0, str(PROJECT / "analysis"))
from snow_loss import (END, FUTURE_NAMES, FUTURES, GROUPS, RUN, TODAY, cell, check, read_years,  # noqa: E402
                       setup_label, setups_in_order)

COLUMNS = [*RUN, "year", "square", "snowy_winter_weeks", "hares", "brown_share", "brown_variant_frequency"]
PAIRS = [("mostly brown", "mostly white"), ("mixed area", "mostly white"), ("mostly brown", "mixed area")]
WIDTH = 2  # weeks in a snow group
SIMILAR = 0.5  # largest gap in average snowy weeks between the two sides, today or in 2100; our choice
FEWEST = 10  # squares a side needs; our choice, not from a source
KEYS = ["snow_future", "settings", "snow_today", "snow_2100", "first_group", "second_group"]
# Each side's values that are the same in every run, and those that differ between repeats.
FIXED = ["squares", "weeks_today", "weeks_2100", "starting_frequency"]
MEASURES = ["brown_share_today", "frequency_today", "hares_today", "hares_2100", "change", "frequency_change"]
GROUP_ORDER = [group for group in GROUPS if group != "all squares"]
SHORT = {"mostly brown": "brown", "mixed area": "mixed", "mostly white": "white"}


def snow_group(weeks):
    """'0 to 2', '2 to 4', ..., '14 to 16'. A full winter of 16 weeks goes in the last group."""
    low = np.floor(np.minimum(weeks, 16 - 1e-9) / WIDTH).astype(int) * WIDTH
    return [f"{start} to {start + WIDTH}" for start in low]


def snow_of_squares(rows):
    """Each square's snowy winter weeks today and in 2100, and their groups, under each snow future."""
    snow = rows.drop_duplicates(["snow_future", "square", "year"]).pivot(
        index=["snow_future", "square"], columns="year", values="snowy_winter_weeks")
    snow = snow.rename(columns={TODAY: "weeks_today", END: "weeks_2100"}).reset_index()
    snow.columns.name = None
    snow["snow_today"] = snow_group(snow["weeks_today"])
    snow["snow_2100"] = snow_group(snow["weeks_2100"])
    return snow


def starting_frequency(starting):
    """Brown variant frequency in the 1950 starting map, in percent.

    A map with brown share only is converted as the starting map was made: brown share is the
    frequency squared, because a hare needs two copies to be brown."""
    if "brown_variant_frequency" in starting:
        return 100 * starting["brown_variant_frequency"]
    return 100 * np.sqrt(starting["brown_share"] / 100)


def sides(rows, starting, snow):
    """One row per run, snow group and starting group."""
    starting = starting.assign(starting_frequency=starting_frequency(starting))
    rows = rows.merge(starting[["square", "group", "starting_frequency"]], on="square", validate="many_to_one")
    rows = rows.merge(snow, on=["snow_future", "square"], validate="many_to_one")
    rows = rows.assign(brown=rows["brown_share"].fillna(0) * rows["hares"] / 100,
                       copies=rows["brown_variant_frequency"].fillna(0) * rows["hares"])
    grouped = rows.groupby([*RUN, "snow_today", "snow_2100", "group", "year"])
    totals = grouped[["hares", "brown", "copies"]].sum()
    years = pd.DataFrame({
        "squares": grouped.size(),
        "hares": totals["hares"],
        "brown_share": 100 * totals["brown"] / totals["hares"],
        "frequency": 100 * totals["copies"] / totals["hares"],
    }).join(grouped[["weeks_today", "weeks_2100", "starting_frequency"]].mean())
    years = years.replace([np.inf, -np.inf], np.nan).unstack("year")
    found = pd.DataFrame({name: years[(name, TODAY)] for name in FIXED})
    found["brown_share_today"] = years[("brown_share", TODAY)]
    found["frequency_today"] = years[("frequency", TODAY)]
    found["hares_today"] = years[("hares", TODAY)]
    found["hares_2100"] = years[("hares", END)]
    found["change"] = years[("brown_share", END)] - years[("brown_share", TODAY)]
    found["frequency_change"] = years[("frequency", END)] - years[("frequency", TODAY)]
    return found.reset_index()


def compare(found):
    """Each pair of starting groups within a run and snow group, first side minus second."""
    keys = [*RUN, "snow_today", "snow_2100"]
    pairs = []
    for first, second in PAIRS:
        both = found[found["group"] == first].merge(found[found["group"] == second], on=keys,
                                                   suffixes=("_first", "_second"))
        both = both.drop(columns=["group_first", "group_second"]).assign(first_group=first, second_group=second)
        both["change_difference"] = both["change_first"] - both["change_second"]
        both["frequency_change_difference"] = both["frequency_change_first"] - both["frequency_change_second"]
        pairs.append(both)
    return pd.concat(pairs, ignore_index=True)


def verdicts(found):
    few = found[["squares_first", "squares_second"]].min(axis=1) < FEWEST
    gap = np.maximum((found["snow_today_first"] - found["snow_today_second"]).abs(),
                     (found["snow_2100_first"] - found["snow_2100_second"]).abs())
    return np.select([few, gap > SIMILAR + 1e-9],
                     [f"inconclusive: fewer than {FEWEST} squares", f"snow differs by more than {SIMILAR} weeks"],
                     "compared")


def spread(pairs):
    """One row per comparison: each side's fixed values, then median, lowest and highest of the repeats."""
    grouped = pairs.groupby(KEYS)
    fixed = grouped[[f"{name}_{side}" for name in FIXED for side in ("first", "second")]].first()
    fixed = fixed.rename(columns=lambda name: name.replace("weeks_", "snow_"))
    fixed.insert(2, "repeats", grouped["run"].nunique())
    measures = [f"{name}_{side}" for name in MEASURES for side in ("first", "second")]
    varying = grouped[[*measures, "change_difference", "frequency_change_difference"]].agg(["median", "min", "max"])
    varying.columns = [f"{name}_{kind}" for name, kind in varying.columns]
    found = fixed.join(varying).reset_index()
    found.insert(len(KEYS), "verdict", verdicts(found))
    return found


def comparisons(rows, starting, snow):
    return spread(compare(sides(rows, starting, snow)))


def lowest_weeks(groups):
    return groups.str.split(" ").str[0].astype(int)


def in_order(found):
    """Setups, then futures, then pairs, then comparisons from least to most snow."""
    setups = setups_in_order(found["settings"].unique())
    order = pd.DataFrame({
        "setup": found["settings"].map(setups.index),
        "future": found["snow_future"].map(FUTURES.index),
        "pair": found["first_group"].map(GROUP_ORDER.index) * 3 + found["second_group"].map(GROUP_ORDER.index),
        "today": lowest_weeks(found["snow_today"]),
        "in_2100": lowest_weeks(found["snow_2100"]),
    })
    return found.loc[order.sort_values(list(order.columns)).index]


def pair_cell(row, measure, digits=0):
    return f"{row[f'{measure}_first']:.{digits}f} / {row[f'{measure}_second']:.{digits}f}"


def median_pair(row, measure, sign=True):
    plus = "+" if sign else ""
    return f"{row[f'{measure}_first_median']:{plus}.1f} / {row[f'{measure}_second_median']:{plus}.1f}"


def table(found):
    """One markdown table of comparisons between squares with similar snow."""
    lines = ["| Snow group, today → 2100 | Sides | Squares | Snow today; 2100 (weeks) | Brown variant 1950 (%) "
             "| Brown share today (%) | Change in brown share | Change in brown variant | "
             "Difference, brown share | Difference, brown variant | Verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, row in found.iterrows():
        snow = f"{pair_cell(row, 'snow_today', 1)}; {pair_cell(row, 'snow_2100', 1)}"
        verdict = row["verdict"] if row["verdict"] == "compared" else f"**{row['verdict']}**"
        lines.append(" | ".join([
            f"| {row['snow_today']} → {row['snow_2100']}",
            f"{SHORT[row['first_group']]} / {SHORT[row['second_group']]}",
            pair_cell(row, "squares"), snow, pair_cell(row, "starting_frequency"),
            median_pair(row, "brown_share_today", sign=False),
            median_pair(row, "change"), median_pair(row, "frequency_change"),
            cell(row, "change_difference"), cell(row, "frequency_change_difference"), verdict]) + " |")
    return lines


def markdown(found, other):
    """Text of similar-snow.md: the main comparison, with the re-check beside it."""
    found, other = in_order(found), in_order(other)
    setups = setups_in_order(found["settings"].unique())
    lines = [
        "# Squares with similar snow, compared by starting level",
        "",
        "The 2100 results are **\"what if\" scenarios**, not forecasts: the model does not beat the "
        "guess that nothing has changed since 1950.",
        "",
        "**How to read the tables**",
        "",
        f"- Squares are grouped by snowy winter weeks today ({TODAY}) and in {END} under the same snow future, "
        f"{WIDTH} weeks to a group. Within a group, squares are compared by their starting group in the 1950 "
        "map: mostly brown above 80% brown, mixed area 20 to 80%, mostly white below 20%.",
        "- **The 1950 groups are not the levels the model has today.** Brown share today is shown for each side.",
        f"- Changes run from today to {END}, in percentage points, counting every hare on a side once. "
        "Brown variant is the brown variant frequency: the share of gene copies that are the brown variant.",
        "- Cells with two values give the first side, then the second. Changes give the median of the repeats. "
        "Each difference is the first side's change minus the second's in the same repeat: median, with the "
        "lowest and highest repeat in brackets.",
        f"- **Inconclusive**: fewer than {FEWEST} squares on a side (our cutoff, "
        f"not from a source). **Snow differs**: the sides' average snow is more than {SIMILAR} weeks "
        "apart today or in 2100 (our choice).",
        "- A blank (nan) change means every hare on that side died by 2100.",
        "- Read the 7% rows with care: some squares there need more young per female than is realistic.",
    ]
    for movement in ("off", "on"):
        lines += ["", f"## Movement {movement}"]
        if movement == "on":
            lines += ["", "Neighboring squares affect each other when hares move, so these comparisons are "
                      "less clean. Only comparisons that are not inconclusive are listed."]
        for setup in [name for name in setups if name.endswith(f"-{movement}")]:
            for future in FUTURES:
                part = found[(found["settings"] == setup) & (found["snow_future"] == future)]
                if movement == "on":
                    part = part[~part["verdict"].str.startswith("inconclusive")]
                lines += ["", f"### {setup_label(setup)}, {FUTURE_NAMES[future]}", "", *table(part)]
    lines += ["", "## Check: starting levels with the 19 records dated 1914-15",
              "",
              "The runs start from the map without these records. Here the same runs are grouped by "
              "the starting levels with them, from `results/starting-map-without-19.csv`; 63 squares change "
              "group. Movement off, comparisons that are not inconclusive in either grouping.",
              "",
              "| Setup | Snow future | Snow group | Sides | Squares: main; check | Difference, brown share: main "
              "| Check | Difference, brown variant: main | Check | Verdict in the check |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    checks = other.set_index(KEYS)
    main = found[found["settings"].str.endswith("-off") & ~found["verdict"].str.startswith("inconclusive")]
    for _, row in main.iterrows():
        key = tuple(row[KEYS])
        if key not in checks.index or checks.loc[key, "verdict"].startswith("inconclusive"):
            continue
        check_row = checks.loc[key]
        lines.append(" | ".join([
            f"| {setup_label(row['settings'])}", FUTURE_NAMES[row["snow_future"]],
            f"{row['snow_today']} → {row['snow_2100']}",
            f"{SHORT[row['first_group']]} / {SHORT[row['second_group']]}",
            f"{pair_cell(row, 'squares')}; {pair_cell(check_row, 'squares')}",
            cell(row, "change_difference"), cell(check_row, "change_difference"),
            cell(row, "frequency_change_difference"), cell(check_row, "frequency_change_difference"),
            check_row["verdict"]]) + " |")
    return "\n".join(lines) + "\n"


def tick(row):
    return (f"{row['snow_today']} →\n{row['snow_2100']} wk\n{SHORT[row['first_group']]} v {SHORT[row['second_group']]}"
            f"\n{row['squares_first']:.0f} v {row['squares_second']:.0f} sq\n"
            f"today {row['brown_share_today_first_median']:.0f} v {row['brown_share_today_second_median']:.0f}%")


def draw(found, path):
    """Movement off. Rows: snow futures. Columns: mismatch costs. One dot pair per comparison."""
    found = found[found["settings"].str.endswith("-off")]
    setups = setups_in_order(found["settings"].unique())
    found = in_order(found[~found["verdict"].str.startswith("inconclusive")])
    figure, axes = plt.subplots(len(FUTURES), len(setups), figsize=(20, 14), sharey=True, squeeze=False)
    measures = [("change_difference", "o", "#7f3b08", "brown share"),
                ("frequency_change_difference", "s", "#2166ac", "brown variant frequency")]
    for row, future in enumerate(FUTURES):
        for column, setup in enumerate(setups):
            axis = axes[row, column]
            part = found[(found["snow_future"] == future) & (found["settings"] == setup)]
            x = np.arange(len(part))
            for place, (measure, marker, color, label) in enumerate(measures):
                middle = part[f"{measure}_median"].to_numpy()
                low = middle - part[f"{measure}_min"].to_numpy()
                high = part[f"{measure}_max"].to_numpy() - middle
                axis.errorbar(x + (place - 0.5) * 0.25, middle, yerr=[low, high], fmt=marker, ms=5, capsize=2,
                              color=color, label=f"Difference in change of {label}")
            for spot, (_, item) in enumerate(part.iterrows()):
                if item["verdict"] != "compared":
                    axis.annotate("snow differs", (spot, 0), textcoords="offset points", xytext=(0, 8),
                                  ha="center", fontsize=7, color="gray")
            axis.axhline(0, color="black", lw=0.6)
            axis.grid(axis="y", alpha=0.3)
            axis.set_xticks(x, [tick(item) for _, item in part.iterrows()], fontsize=7)
            axis.set_xlim(-0.6, max(len(part), 1) - 0.4)
            if row == 0:
                axis.set_title(setup_label(setup))
            if column == 0:
                axis.set_ylabel(f"{FUTURE_NAMES[future].capitalize()}\nfirst side's change minus second's (points)")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    repeats = found["repeats"].min()
    figure.suptitle(f"Squares with similar snow ({TODAY} and {END}), compared by 1950 starting group: change "
                    f"{TODAY} to {END}, movement off\nDot: median of {repeats} repeats. Bar: lowest to highest. "
                    f"Only comparisons with at least {FEWEST} squares a side. \"What if\" scenarios, not forecasts.",
                    fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    """Read the saved runs, compare squares with similar snow and save the tables and figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default=RESULTS / "snow-futures.csv.gz")
    parser.add_argument("--starting-map", default=RESULTS / "starting-map.csv")
    parser.add_argument("--check-map", default=RESULTS / "starting-map-without-19.csv")
    parser.add_argument("--out", default=RESULTS)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    starting = pd.read_csv(args.starting_map)
    rows = read_years(args.table, COLUMNS)
    check(rows, starting[["square", "group"]])
    snow = snow_of_squares(rows)
    found = comparisons(rows, starting, snow)
    found.round(4).to_csv(out / "similar-snow.csv", index=False, lineterminator="\n")
    # The runs start from the map without the 19 records dated 1914-15. The check map's
    # brown_share and group keep them in, so the same runs are grouped again by those starting levels.
    other = comparisons(rows, pd.read_csv(args.check_map), snow)
    other.round(4).to_csv(out / "similar-snow-with-19.csv", index=False, lineterminator="\n")
    (out / "similar-snow.md").write_text(markdown(found, other))
    draw(found, out / "similar-snow.png")
    print(f"Saved similar-snow.csv, similar-snow-with-19.csv, similar-snow.md and similar-snow.png in {out}")


if __name__ == "__main__":
    main()
