"""Show what cost and movement do.

Run from the project root, after the snow-future runs are joined:
  python analysis/cost_and_movement.py
It reads results/snow-futures.csv.gz in chunks and results/starting-map.csv, and saves in results/:
  cost-and-movement-runs.csv  one row per run, view and group
  cost-and-movement.csv       for each snow future, setup, view and group: median, lowest and highest of the repeats
  cost-and-movement-on-minus-off.csv
                              change with movement on minus off, for each snow future, cost, view and group
  cost-and-movement-years.csv brown share and hares of all squares in every year, for each snow future and setup:
                              median, lowest and highest of the repeats, to show how fast brown share changes
  cost-and-movement.md        the main numbers as readable tables
  cost-and-movement.png       the figure

Change in brown share is 2100 minus today (2026), in percentage points, counting every hare in the
group once, as in analysis/snow_loss.py. Squares are grouped in these views:
  starting group            mostly brown, mixed area and mostly white, by 1950 starting brown share
  steps from brown in 1950  steps between squares that share an edge (as young hares move) to the
                            nearest square mostly brown (above 80%) in the 1950 starting map
  steps from brown today    the same, to the squares mostly brown today in that run, as a check:
                            movement changes which squares these are, so on and off are measured
                            from different places
  starting brown variant frequency
                            the share of gene copies that are the brown variant in the 1950
                            starting map, in bins that include their lower edge
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"
sys.path.insert(0, str(PROJECT / "analysis"))
from snow_loss import (COLUMNS, END, FUTURE_NAMES, FUTURES, GROUPS, RUN, TODAY, cell, check,  # noqa: E402
                       per_run, setup_label, setups_in_order, spread)

MOSTLY_BROWN = 80  # brown share above which a square is mostly brown, as in the spec
FREQUENCY_EDGES = [0.3, 0.5, 0.7, 0.9]  # our choice: 86 to 161 squares a bin; none start below 0.1
STEP_BANDS = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 15), (16, None)]  # our choice: about 45 to 145 squares each
COSTS = [1, 4, 7]
COST_COLORS = {1: "#9ecae1", 4: "#3182bd", 7: "#08306b"}
SPEED_YEARS = [1950, 1960, TODAY, 2050, 2075, END]


def read_table(table):
    """The rows for today and 2100, and the hares and brown hares of all squares in every year.
    One pass over the table in chunks: it is too large to hold."""
    kept, totals = [], []
    for chunk in pd.read_csv(table, usecols=COLUMNS, chunksize=2_000_000):
        kept.append(chunk[chunk["year"].isin([TODAY, END])])
        chunk = chunk.assign(brown_hares=chunk["brown_share"].fillna(0) * chunk["hares"] / 100)
        totals.append(chunk.groupby([*RUN, "year"])[["hares", "brown_hares"]].sum())
    totals = pd.concat(totals).groupby(level=[*RUN, "year"]).sum()  # a run can span two chunks
    return pd.concat(kept, ignore_index=True), totals.reset_index()


def by_year(totals):
    """Brown share and hares of all squares in each year: median, lowest and highest of the repeats."""
    totals = totals.assign(brown_share=100 * totals["brown_hares"] / totals["hares"])
    keys = ["snow_future", "settings", "year"]
    found = totals.groupby(keys)[["brown_share", "hares", "brown_hares"]].agg(["median", "min", "max"])
    found.columns = [f"{name}_{kind}" for name, kind in found.columns]
    found.insert(0, "repeats", totals.groupby(keys)["run"].nunique())
    return found.reset_index()


def steps_from(starting, brown):
    """Fewest steps from each square to a square in `brown`, moving only between squares that share an edge."""
    place = {(row, column): square for square, row, column in
             zip(starting["square"], starting["row"], starting["column"])}
    steps = {square: 0 for square in brown}
    queue = deque((row, column) for (row, column), square in place.items() if square in steps)
    while queue:
        row, column = queue.popleft()
        for near in [(row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1)]:
            if near in place and place[near] not in steps:
                steps[place[near]] = steps[place[(row, column)]] + 1
                queue.append(near)
    return steps


def step_band(steps):
    for low, high in STEP_BANDS:
        if steps >= low and (high is None or steps <= high):
            return str(low) if low == high else f"{low} and more" if high is None else f"{low} to {high}"


def frequency_bin(frequency):
    if frequency < FREQUENCY_EDGES[0]:
        return f"below {FREQUENCY_EDGES[0]}"
    for low, high in zip(FREQUENCY_EDGES, FREQUENCY_EDGES[1:]):
        if frequency < high:
            return f"{low} to {high}"
    return f"{FREQUENCY_EDGES[-1]} and above"


def bands_from(starting, brown):
    """Each square's group by steps from the squares in `brown`."""
    if not brown:
        return pd.DataFrame({"square": starting["square"], "group": "no mostly brown square"})
    steps = steps_from(starting, brown)
    return pd.DataFrame({"square": list(steps), "group": [step_band(n) for n in steps.values()]})


def by_steps_today(rows, starting):
    """Steps from the squares mostly brown today, worked out in each run. The futures are the same today."""
    found = []
    for _, run in rows.groupby(["settings", "run"]):
        today = run[(run["year"] == TODAY) & (run["snow_future"] == "none")]
        brown = set(today.loc[today["brown_share"] > MOSTLY_BROWN, "square"])
        found.append(per_run(run, bands_from(starting, brown)))
    return pd.concat(found, ignore_index=True)


def views(rows, starting):
    """One row per run and group in each view. "All squares" is kept in the starting-group view only."""
    brown = set(starting.loc[starting["brown_share"] > MOSTLY_BROWN, "square"])
    found = [per_run(rows, starting[["square", "group"]]).assign(view="starting group"),
             per_run(rows, bands_from(starting, brown)).assign(view="steps from brown in 1950"),
             by_steps_today(rows, starting).assign(view="steps from brown today"),
             per_run(rows, starting.assign(group=starting["brown_variant_frequency"].map(frequency_bin))[
                 ["square", "group"]]).assign(view="starting brown variant frequency")]
    found = pd.concat(found, ignore_index=True)
    return found[(found["view"] == "starting group") | (found["group"] != "all squares")].reset_index(drop=True)


def summarize(runs):
    """Median, lowest and highest of the repeats, keeping the view."""
    parts = [spread(part.drop(columns="view")).assign(view=view) for view, part in runs.groupby("view", sort=False)]
    found = pd.concat(parts, ignore_index=True)
    return found[["snow_future", "settings", "view", *[c for c in found.columns if c not in
                                                       ("snow_future", "settings", "view")]]]


def setup_parts(name):
    """cost-4-movement-on -> (4, "on")"""
    _, cost, _, movement = name.split("-")
    return int(cost), movement


def on_minus_off(found):
    """Change with movement on minus off. Seeds differ between setups, so repeats cannot be paired:
    the median is the on median minus the off median, and the range runs from the lowest on minus
    the highest off to the highest on minus the lowest off."""
    found = found.assign(cost=[setup_parts(name)[0] for name in found["settings"]],
                         movement=[setup_parts(name)[1] for name in found["settings"]])
    keys = ["snow_future", "cost", "view", "group"]
    on = found[found["movement"] == "on"].set_index(keys)
    off = found[found["movement"] == "off"].set_index(keys)
    on, off = on.align(off, join="inner")
    return pd.DataFrame({
        "on_minus_off_median": on["change_median"] - off["change_median"],
        "on_minus_off_min": on["change_min"] - off["change_max"],
        "on_minus_off_max": on["change_max"] - off["change_min"],
        "change_off_median": off["change_median"],
        "change_on_median": on["change_median"],
        "repeats_off": off["repeats"],
        "repeats_on": on["repeats"],
    }).reset_index()


def band_names():
    return [step_band(low) for low, _ in STEP_BANDS]


def bin_names():
    return [frequency_bin(edge) for edge in [0.0, *FREQUENCY_EDGES]]


def order_of(view):
    return {"starting group": GROUPS, "steps from brown in 1950": band_names(),
            "steps from brown today": [*band_names(), "no mostly brown square"],
            "starting brown variant frequency": bin_names()}[view]


def difference_cell(row):
    return (f"{row['on_minus_off_median']:+.1f} ({row['on_minus_off_min']:+.1f} to {row['on_minus_off_max']:+.1f})")


def cost_section(found, setups):
    """Readable table for claim 3: change in brown share for each snow future and mismatch cost."""
    lines = ["", "## Claim 3: higher mismatch cost speeds up change", "",
             "### All squares: change in brown share, today to 2100", "",
             "| Setup | No further loss | Moderate loss | Severe loss | Severe loss alone (minus no further loss) "
             "| Hares in 2100, severe |", "|---|---|---|---|---|---|"]
    for setup in setups:
        rows = {future: found.loc[(future, setup, "starting group", "all squares")] for future in FUTURES}
        cells = [cell(rows[future], "change") for future in FUTURES]
        cells += [cell(rows["severe"], "change_vs_none"), cell(rows["severe"], "hares_2100", 0, sign=False)]
        lines.append(f"| {setup_label(setup)} | " + " | ".join(cells) + " |")
    lines += ["", "### By starting group: change in brown share, today to 2100", "",
              "| Setup | Group | No further loss | Severe loss | Severe loss alone |", "|---|---|---|---|---|"]
    for setup in setups:
        for group in GROUPS:
            if ("none", setup, "starting group", group) not in found.index:
                continue
            none, severe = (found.loc[(future, setup, "starting group", group)] for future in ("none", "severe"))
            lines.append(f"| {setup_label(setup)} | {group} | {cell(none, 'change')} | {cell(severe, 'change')} "
                         f"| {cell(severe, 'change_vs_none')} |")
    return lines


def speed_section(years, setups):
    shown = [year for year in SPEED_YEARS if year in set(years["year"])]
    years = years.set_index(["snow_future", "settings", "year"])
    lines = ["", "### How fast: brown share of all squares, severe loss", "",
             "| Setup | " + " | ".join(str(year) for year in shown) + " |", "|---|" + "---|" * len(shown)]
    for setup in setups:
        if ("severe", setup, shown[0]) not in years.index:
            continue
        cells = [cell(years.loc[("severe", setup, year)], "brown_share", sign=False) for year in shown]
        lines.append(f"| {setup_label(setup)} | " + " | ".join(cells) + " |")
    return lines


def squares(found, future, cost, view, group):
    """Squares in a band, median of the repeats, with movement off / on."""
    counts = [found.loc[(future, f"cost-{cost}-movement-{m}", view, group), "squares_median"]
              if (future, f"cost-{cost}-movement-{m}", view, group) in found.index else 0 for m in ("off", "on")]
    return f"{counts[0]:.0f} / {counts[1]:.0f} squares"


def movement_section(found, moved):
    """Readable tables for claim 4: change with movement on minus off, by starting group."""
    moved = moved.set_index(["snow_future", "cost", "view", "group"])
    lines = ["", "## Claim 4: movement helps only near browner squares", "",
             "Change with movement on minus off, today to 2100, in points. Seeds differ between setups, so "
             "repeats are not paired: the first number is the on median minus the off median, and the range runs "
             "from the lowest on minus the highest off to the highest on minus the lowest off: the widest "
             "difference the repeats allow, not a spread the repeats show. Squares are "
             "grouped by steps between squares that share an edge, the way young hares move. After the semicolon: "
             "the squares in the band (median of the repeats), with movement off / on."]
    for view, note in [("steps from brown in 1950", "the squares mostly brown (above 80%) in the 1950 starting map. "
                        "The same squares for movement on and off."),
                       ("steps from brown today", f"the squares mostly brown in {TODAY} in each run. A check: movement "
                        "changes which squares these are, so the number of squares in a band differs between setups "
                        "and runs.")]:
        lines += ["", f"### Steps from {view.split('from ')[1]}", "", f"Steps to {note}"]
        for future in FUTURES:
            lines += ["", f"**{FUTURE_NAMES[future].capitalize()}**", "",
                      "| Steps | 1% cost | 4% cost | 7% cost |", "|---|---|---|---|"]
            for group in order_of(view):
                if (future, 1, view, group) not in moved.index:
                    continue
                cells = [f"{difference_cell(moved.loc[(future, cost, view, group)])}; {squares(found, future, cost, view, group)}"
                         if (future, cost, view, group) in moved.index else "" for cost in COSTS]
                lines.append(f"| {group} | " + " | ".join(cells) + " |")
    return lines


def frequency_section(found, setups):
    """Readable tables of change by starting brown variant frequency and mismatch cost."""
    view = "starting brown variant frequency"
    lines = ["", "## Summary: change by starting brown variant frequency and mismatch cost", "",
             "Change in brown share, today to 2100, in points. Frequency is the share of gene copies that are "
             "the brown variant in the 1950 starting map; a bin includes its lower edge."]
    for future in FUTURES:
        lines += ["", f"**{FUTURE_NAMES[future].capitalize()}**", "",
                  "| Starting frequency | Squares | " + " | ".join(setup_label(s) for s in setups) + " |",
                  "|---|---|" + "---|" * len(setups)]
        for group in order_of(view):
            if (future, setups[0], view, group) not in found.index:
                continue
            row = found.loc[(future, setups[0], view, group)]
            cells = [cell(found.loc[(future, setup, view, group)], "change") for setup in setups]
            lines.append(f"| {group} | {row['squares_median']:.0f} | " + " | ".join(cells) + " |")
    return lines


def markdown(found, moved, years):
    """Join the sections into the text of cost-and-movement.md."""
    setups = setups_in_order(found["settings"].unique())
    found = found.set_index(["snow_future", "settings", "view", "group"])
    lines = [
        "# What cost and movement do",
        "",
        "The 2100 results are **\"what if\" scenarios**, not forecasts: the model does not beat the "
        "guess that nothing has changed since 1950.",
        "",
        f"Change in brown share is 2100 minus today ({TODAY}), in percentage points, counting every hare in "
        "the group once. Each cell is the median of the repeats, with the lowest and highest in brackets. "
        "Seeds differ between setups, so different costs, and movement on and off, are not paired repeats. "
        "Starting groups are by brown share in 1950: mostly brown above 80%, mixed area 20 to 80%, mostly "
        "white below 20%.",
        "",
        "Read the 7% rows with care: some squares there need more young per female than is realistic.",
    ]
    lines += cost_section(found, setups) + speed_section(years, setups)
    lines += movement_section(found, moved) + frequency_section(found, setups)
    return "\n".join(lines) + "\n"


def draw(found, moved, years, path):
    """Top: how brown share changes with cost. Bottom: what movement adds, by steps from brown; change by frequency."""
    setups = setups_in_order(found["settings"].unique())
    found = found.set_index(["snow_future", "settings", "view", "group"])
    moved = moved.set_index(["snow_future", "cost", "view", "group"])
    years = years.set_index(["snow_future", "settings"])
    figure, axes = plt.subplots(2, 3, figsize=(19, 10.5))
    repeats = int(found["repeats"].min())

    for axis, movement in zip(axes[0, :2], ("off", "on")):
        for cost in COSTS:
            if ("severe", f"cost-{cost}-movement-{movement}") not in years.index:
                continue
            series = years.loc[("severe", f"cost-{cost}-movement-{movement}")]
            axis.plot(series["year"], series["brown_share_median"], color=COST_COLORS[cost], label=f"{cost}% cost")
            axis.fill_between(series["year"], series["brown_share_min"], series["brown_share_max"],
                              color=COST_COLORS[cost], alpha=0.25, lw=0)
        axis.axvline(TODAY, color="black", lw=0.8, ls="dotted")
        axis.text(TODAY + 1, axis.get_ylim()[1] * 0.97, "today", va="top", fontsize=8)
        axis.set_title(f"Brown share of all squares, severe loss, movement {movement}")
        axis.set_xlabel("Year")
        axis.set_ylabel("Brown share (%)")
        axis.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    low = min(axis.get_ylim()[0] for axis in axes[0, :2])
    high = max(axis.get_ylim()[1] for axis in axes[0, :2])
    for axis in axes[0, :2]:
        axis.set_ylim(low, high)

    axis = axes[0, 2]
    x = np.arange(len(FUTURES))
    for place, setup in enumerate(setups):
        cost, movement = setup_parts(setup)
        values = found.loc[[(future, setup, "starting group", "all squares") for future in FUTURES]]
        middle = values["change_median"].to_numpy()
        axis.errorbar(x + (place - (len(setups) - 1) / 2) * 0.12, middle,
                      yerr=[middle - values["change_min"].to_numpy(), values["change_max"].to_numpy() - middle],
                      fmt="o" if movement == "off" else "s", mfc=COST_COLORS[cost] if movement == "off" else "white",
                      color=COST_COLORS[cost], ms=5, capsize=2, label=setup_label(setup))
    axis.set_xticks(x, [FUTURE_NAMES[future] for future in FUTURES])
    axis.axhline(0, color="black", lw=0.6)
    axis.set_title(f"Change in brown share of all squares, {TODAY} to {END}")
    axis.set_ylabel("Change (points)")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=7, ncol=2, loc="upper left")

    for axis, view in zip(axes[1, :2], ("steps from brown in 1950", "steps from brown today")):
        bands = [band for band in band_names() if any(("severe", cost, view, band) in moved.index for cost in COSTS)]
        x = np.arange(len(bands))
        for place, cost in enumerate(COSTS):
            if not all(("severe", cost, view, band) in moved.index for band in bands):
                continue
            values = moved.loc[[("severe", cost, view, band) for band in bands]]
            middle = values["on_minus_off_median"].to_numpy()
            axis.errorbar(x + (place - 1) * 0.2, middle,
                          yerr=[middle - values["on_minus_off_min"].to_numpy(),
                                values["on_minus_off_max"].to_numpy() - middle],
                          fmt="o", color=COST_COLORS[cost], ms=5, capsize=2, label=f"{cost}% cost")
        axis.axhline(0, color="black", lw=0.6)
        axis.set_xticks(x, bands)
        axis.set_xlabel(f"Steps to the nearest square mostly brown {view.split('brown ')[1]}")
        axis.set_ylabel("Movement on minus off (points)")
        check_view = " (check)" if view == "steps from brown today" else ""
        axis.set_title(f"What movement adds, severe loss: by steps from brown {view.split('brown ')[1]}{check_view}")
        axis.grid(axis="y", alpha=0.3)
    axes[1, 0].legend(fontsize=8, loc="upper right")
    low = min(axis.get_ylim()[0] for axis in axes[1, :2])
    high = max(axis.get_ylim()[1] for axis in axes[1, :2])
    for axis in axes[1, :2]:
        axis.set_ylim(low, high)

    axis = axes[1, 2]
    view = "starting brown variant frequency"
    bins = [group for group in order_of(view) if ("severe", setups[0], view, group) in found.index]
    x = np.arange(len(bins))
    for place, setup in enumerate(setups):
        cost, movement = setup_parts(setup)
        values = found.loc[[("severe", setup, view, group) for group in bins]]
        middle = values["change_median"].to_numpy()
        axis.errorbar(x + (place - (len(setups) - 1) / 2) * 0.12, middle,
                      yerr=[middle - values["change_min"].to_numpy(), values["change_max"].to_numpy() - middle],
                      fmt="o" if movement == "off" else "s", mfc=COST_COLORS[cost] if movement == "off" else "white",
                      color=COST_COLORS[cost], ms=5, capsize=2)
    axis.axhline(0, color="black", lw=0.6)
    axis.set_xticks(x, bins)
    axis.set_xlabel("Brown variant frequency in the 1950 starting map")
    axis.set_ylabel("Change (points)")
    axis.set_title(f"Change by starting frequency, severe loss, {TODAY} to {END}")
    axis.grid(axis="y", alpha=0.3)

    figure.suptitle(f"What do mismatch cost and movement do? Dot or line: median of {repeats} repeats. "
                    "Bar or band: lowest to highest (bottom left and middle: widest\n"
                    "on minus off the repeats allow, as repeats are not paired). Filled: movement off, open: on. "
                    "\"What if\" scenarios, not forecasts.", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    """Read the saved runs, summarize them and save the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default=RESULTS / "snow-futures.csv.gz")
    parser.add_argument("--starting-map", default=RESULTS / "starting-map.csv")
    parser.add_argument("--out", default=RESULTS)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    starting = pd.read_csv(args.starting_map)
    rows, totals = read_table(args.table)
    check(rows, starting[["square", "group"]])
    runs = views(rows, starting)
    runs[[*RUN, "view", *[c for c in runs.columns if c not in (*RUN, "view")]]].round(4).to_csv(
        out / "cost-and-movement-runs.csv", index=False, lineterminator="\n")
    found = summarize(runs)
    found.round(4).to_csv(out / "cost-and-movement.csv", index=False, lineterminator="\n")
    moved = on_minus_off(found)
    moved.round(4).to_csv(out / "cost-and-movement-on-minus-off.csv", index=False, lineterminator="\n")
    years = by_year(totals)
    years.round(4).to_csv(out / "cost-and-movement-years.csv", index=False, lineterminator="\n")
    (out / "cost-and-movement.md").write_text(markdown(found, moved, years))
    draw(found, moved, years, out / "cost-and-movement.png")
    print(f"Saved the cost-and-movement tables in {out}")


if __name__ == "__main__":
    main()
