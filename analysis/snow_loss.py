"""Show what snow loss does, and where.

Run from the project root, after the snow-future runs are joined:
  python analysis/snow_loss.py
It reads results/snow-futures.csv.gz in chunks and results/starting-map.csv, and saves in results/:
  snow-loss-runs.csv  one row per run and starting group
  snow-loss.csv       for each setup, snow future and group: median, lowest and highest of the repeats
  snow-loss.md        the main numbers as readable tables
  snow-loss.png       the figure

Change in brown share is the brown share in 2100 minus the brown share today (2026), in
percentage points. The main measure (`change`) counts every hare in the group once;
`change_plain` averages the squares that still have hares instead. `change_vs_none` is a run's
change minus the change in the same repeat with no further snow loss: the futures share
everything up to today, so this is the change that snow loss alone adds.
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
sys.path.insert(0, str(PROJECT / "simulation"))
from snow_futures import FUTURES as LOSSES, LAST_WINTER as END, TODAY  # noqa: E402

FUTURES = list(LOSSES)
GROUPS = ["all squares", "mostly brown", "mixed area", "mostly white"]
RUN = ["snow_future", "settings", "run"]
FUTURE_NAMES = {"none": "no further loss", "moderate": "moderate loss", "severe": "severe loss"}
FUTURE_COLORS = {"none": "#8c8c8c", "moderate": "#e69f00", "severe": "#b2182b"}
COLUMNS = [*RUN, "year", "square", "hares", "brown_share"]


def read_years(table, columns=COLUMNS):
    """The rows for today and 2100: the whole table is too large to hold."""
    kept = [chunk[chunk["year"].isin([TODAY, END])]
            for chunk in pd.read_csv(table, usecols=columns, chunksize=2_000_000)]
    return pd.concat(kept, ignore_index=True)


def check(rows, groups):
    """Stop unless every run has every square in both years once, and the futures match today."""
    futures = sorted(rows["snow_future"].unique())
    if futures != sorted(FUTURES):
        sys.exit(f"Expected the snow futures {FUTURES}, found {futures}")
    axes = [FUTURES, sorted(rows["settings"].unique()), sorted(rows["run"].unique()),
            [TODAY, END], sorted(groups["square"])]
    complete = pd.MultiIndex.from_product(axes, names=[*RUN, "year", "square"])
    found = rows.set_index([*RUN, "year", "square"]).index
    missing, repeated = complete.difference(found), found[found.duplicated()]
    if len(missing) or len(repeated) or len(found.difference(complete)):
        sys.exit(f"{len(missing)} rows missing, {len(repeated)} repeated, "
                 f"{len(found.difference(complete))} not in any run or square. First missing: {list(missing[:3])}")
    today = rows[rows["year"] == TODAY].sort_values(["settings", "run", "square"])
    shared = {future: part[["hares", "brown_share"]].reset_index(drop=True)
              for future, part in today.groupby("snow_future")}
    for future in FUTURES[1:]:
        if not shared[future].equals(shared["none"]):
            sys.exit(f"The '{future}' runs differ from 'none' today ({TODAY}), so repeats cannot be paired")


def measure(rows, keys):
    """Hares and brown share for each run, year and group."""
    rows = rows.assign(brown=rows["brown_share"].fillna(0) * rows["hares"] / 100, empty=rows["hares"] == 0)
    grouped = rows.groupby(keys)
    totals = grouped[["hares", "brown", "empty"]].sum()
    return pd.DataFrame({
        "squares": grouped.size(),
        "hares": totals["hares"],
        "brown_hares": totals["brown"],
        "empty_squares": totals["empty"],
        "brown_share": 100 * totals["brown"] / totals["hares"],
        "brown_share_plain": grouped["brown_share"].mean(),  # squares without hares are blank
    }).replace([np.inf, -np.inf], np.nan)


def per_run(rows, groups):
    """One row per run and group: today, 2100 and the change between them."""
    rows = rows.merge(groups, on="square", how="left", validate="many_to_one")
    keys = [*RUN, "group", "year"]
    years = pd.concat([measure(rows.assign(group="all squares"), keys), measure(rows, keys)]).unstack("year")
    runs = pd.DataFrame({
        "squares": years[("squares", TODAY)],
        "brown_share_today": years[("brown_share", TODAY)],
        "brown_share_2100": years[("brown_share", END)],
        "change": years[("brown_share", END)] - years[("brown_share", TODAY)],
        "change_plain": years[("brown_share_plain", END)] - years[("brown_share_plain", TODAY)],
        "hares_today": years[("hares", TODAY)],
        "hares_2100": years[("hares", END)],
        "brown_hares_today": years[("brown_hares", TODAY)],
        "brown_hares_2100": years[("brown_hares", END)],
        "empty_squares_2100": years[("empty_squares", END)],
    }).reset_index()
    # The futures share everything up to today, so a repeat is compared with the same repeat under "none".
    none = runs[runs["snow_future"] == "none"].set_index(["settings", "run", "group"])
    pairs = runs.set_index(["settings", "run", "group"])
    runs["change_vs_none"] = (pairs["change"] - none["change"].reindex(pairs.index)).to_numpy()
    runs["change_plain_vs_none"] = (pairs["change_plain"] - none["change_plain"].reindex(pairs.index)).to_numpy()
    return runs


def spread(runs):
    """Median, lowest and highest of the repeats."""
    measures = [name for name in runs.columns if name not in [*RUN, "group"]]
    found = runs.groupby(["snow_future", "settings", "group"])[measures].agg(["median", "min", "max"])
    found.columns = [f"{name}_{kind}" for name, kind in found.columns]
    found.insert(0, "repeats", runs.groupby(["snow_future", "settings", "group"])["run"].nunique())
    return found.reset_index()


def setups_in_order(names):
    """cost-1-movement-off, cost-1-movement-on, cost-4-movement-off, ..."""
    return sorted(names, key=lambda name: (int(name.split("-")[1]), name.endswith("-on")))


def setup_label(name):
    _, cost, _, movement = name.split("-")
    return f"{cost}%, movement {movement}"


def cell(row, measure, digits=1, sign=True):
    plus = "+" if sign else ""
    return (f"{row[f'{measure}_median']:{plus}.{digits}f} "
            f"({row[f'{measure}_min']:{plus}.{digits}f} to {row[f'{measure}_max']:{plus}.{digits}f})")


def groups_in(found):
    """The starting groups that have squares, in the usual order."""
    return [group for group in GROUPS if group in set(found["group"])]


def markdown(found):
    """Text of snow-loss.md: the main numbers for each snow future, setup and group."""
    groups = groups_in(found)
    found = found.set_index(["snow_future", "settings", "group"])
    setups = setups_in_order(found.index.get_level_values("settings").unique())
    lines = [
        "# What snow loss does, and where",
        "",
        "The 2100 results are **\"what if\" scenarios**, not forecasts: the model does not beat the "
        "guess that nothing has changed since 1950.",
        "",
        f"Change in brown share is 2100 minus today ({TODAY}), in percentage points, counting every hare "
        "in the group once. Each cell is the median of the repeats, with the lowest and highest in "
        "brackets. Brown hares and empty squares give the median only. Groups are by starting brown share in 1950: mostly brown above 80%, mixed area 20 to "
        "80%, mostly white below 20%.",
        "",
        "Read the 7% rows with care: some squares there need more young per female than is realistic.",
    ]
    for group in groups:
        first = found.loc[("none", setups[0], group)]
        lines += ["", f"## {group.capitalize()} ({first['squares_median']:.0f} squares)", "",
                  "### Change in brown share, today to 2100", "",
                  "| Setup | Brown share today | No further loss | Moderate loss | Severe loss |",
                  "|---|---|---|---|---|"]
        for setup in setups:
            cells = [cell(found.loc[("none", setup, group)], "brown_share_today", sign=False)]
            cells += [cell(found.loc[(future, setup, group)], "change") for future in FUTURES]
            lines.append(f"| {setup_label(setup)} | " + " | ".join(cells) + " |")
        lines += ["", "### Snow loss alone: change minus the same repeat's change with no further loss", "",
                  "| Setup | Moderate loss | Severe loss | Severe loss, plain average of squares |",
                  "|---|---|---|---|"]
        for setup in setups:
            cells = [cell(found.loc[(future, setup, group)], "change_vs_none") for future in FUTURES[1:]]
            cells.append(cell(found.loc[("severe", setup, group)], "change_plain_vs_none"))
            lines.append(f"| {setup_label(setup)} | " + " | ".join(cells) + " |")
        lines += ["", "### Hares today and in 2100: all hares, brown hares and empty squares", "",
                  "| Setup | Hares today | No further loss | Moderate loss | Severe loss |",
                  "|---|---|---|---|---|"]
        for setup in setups:
            today = found.loc[("none", setup, group)]
            cells = [f"{today['hares_today_median']:.0f}; {today['brown_hares_today_median']:.0f} brown"]
            for future in FUTURES:
                row = found.loc[(future, setup, group)]
                cells.append(f"{cell(row, 'hares_2100', 0, sign=False)}; "
                             f"{row['brown_hares_2100_median']:.0f} brown; "
                             f"{row['empty_squares_2100_median']:.0f} empty")
            lines.append(f"| {setup_label(setup)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def offset(place, count):
    """Where the dot of the place-th snow future sits, beside its setup's tick."""
    return (place - (count - 1) / 2) * 0.22


def draw(found, path):
    """Rows: change in brown share, change from snow loss alone, hares. Columns: starting groups."""
    groups = groups_in(found)
    setups = setups_in_order(found["settings"].unique())
    found = found.set_index(["snow_future", "settings", "group"])
    figure, axes = plt.subplots(3, len(groups), figsize=(19, 10), sharex=True, squeeze=False)
    rows = [("change", FUTURES, "Change in brown share,\ntoday to 2100 (points)"),
            ("change_vs_none", FUTURES[1:], "Snow loss alone: change minus\nno further loss (points)"),
            ("hares_2100", FUTURES, "Hares in 2100 (thousands). Filled: all,\nopen: brown. Lines: today")]
    x = np.arange(len(setups))
    for column, group in enumerate(groups):
        for row, (measure, futures, label) in enumerate(rows):
            axis = axes[row, column]
            scale = 1000 if measure == "hares_2100" else 1
            for place, future in enumerate(futures):
                values = found.loc[[(future, setup, group) for setup in setups]]
                middle = values[f"{measure}_median"].to_numpy() / scale
                low = middle - values[f"{measure}_min"].to_numpy() / scale
                high = values[f"{measure}_max"].to_numpy() / scale - middle
                axis.errorbar(x + offset(place, len(futures)), middle, yerr=[low, high], fmt="o", ms=4, capsize=2,
                              color=FUTURE_COLORS[future], label=FUTURE_NAMES[future])
            if measure == "hares_2100":
                today = found.loc[[("none", setup, group) for setup in setups]]
                axis.hlines(today["hares_today_median"] / scale, x - 0.4, x + 0.4, color="black", lw=1)
                axis.hlines(today["brown_hares_today_median"] / scale, x - 0.4, x + 0.4, color="black",
                            lw=1, linestyles="dotted")
                for place, future in enumerate(futures):
                    values = found.loc[[(future, setup, group) for setup in setups], "brown_hares_2100_median"]
                    axis.plot(x + offset(place, len(futures)), values / scale, "o", ms=4, mfc="white", color=FUTURE_COLORS[future])
            else:
                axis.axhline(0, color="black", lw=0.6)
            axis.grid(axis="y", alpha=0.3)
            if column == 0:
                axis.set_ylabel(label)
            if row == 0:
                squares = found.loc[("none", setups[0], group), "squares_median"]
                axis.set_title(f"{group.capitalize()} ({squares:.0f} squares)")
        axes[-1, column].set_xticks(x, [setup_label(setup).replace(", movement ", "\nmoving ") for setup in setups],
                                    fontsize=8)
        axes[-1, column].set_xlabel("Mismatch cost; hares moving between squares")
    for row in (0, 1):  # brown share on one scale; hares differ too much between groups for that
        low = min(axis.get_ylim()[0] for axis in axes[row])
        high = max(axis.get_ylim()[1] for axis in axes[row])
        for axis in axes[row]:
            axis.set_ylim(low, high)
    for axis in axes[2]:
        axis.set_ylim(bottom=0)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    repeats = found["repeats"].min()
    figure.suptitle(f"What if snow keeps shrinking? Brown share and hares, {TODAY} to {END}\n"
                    f"Dot: median of {repeats} repeats. Bar: lowest to highest. \"What if\" scenarios, not forecasts.",
                    fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    """Read the saved runs, summarize snow loss's effect and save the tables and figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default=RESULTS / "snow-futures.csv.gz")
    parser.add_argument("--starting-map", default=RESULTS / "starting-map.csv")
    parser.add_argument("--out", default=RESULTS)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = pd.read_csv(args.starting_map, usecols=["square", "group"])
    rows = read_years(args.table)
    check(rows, groups)
    runs = per_run(rows, groups)
    runs.round(4).to_csv(out / "snow-loss-runs.csv", index=False, lineterminator="\n")
    found = spread(runs)
    found.round(4).to_csv(out / "snow-loss.csv", index=False, lineterminator="\n")
    (out / "snow-loss.md").write_text(markdown(found))
    draw(found, out / "snow-loss.png")
    print(f"Saved snow-loss-runs.csv, snow-loss.csv, snow-loss.md and snow-loss.png in {out}")


if __name__ == "__main__":
    main()
