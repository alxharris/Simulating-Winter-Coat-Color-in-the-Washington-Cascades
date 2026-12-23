"""Test the simulation claims with bootstrap intervals and p-values.

Run from the project root, after analysis/cost_and_movement.py:
  python analysis/claim_tests.py
It reads results/cost-and-movement-runs.csv (one row per run, view and group; no new simulations), and saves in results/:
  claim-tests.csv  one row per test
  claim-tests.md   the main tests as readable tables

What is compared is the change in brown share from today (2026) to 2100, in percentage points, one
number per run. The comparisons are:
  starting group  mostly brown, mixed area and mostly white
  snow future     no further, moderate and severe loss
  mismatch cost   1%, 4% and 7%
  movement        on and off: all squares, by steps from brown, and near squares against far ones

Each run counts once and no repeats are paired. Seeds differ between setups (mismatch cost and
movement), so repeat 1 of one setup has nothing to do with repeat 1 of another. The starting groups,
and the snow futures up to today, do come from the same runs. Those tests leave that out.

For each pair of sides, first and second:
  median_difference  median of the second minus median of the first
  interval           95% bootstrap percentile interval: the runs of each side are drawn again, with
                     replacement, separately for each side
  cliffs_delta       how often a run of the second side is above one of the first, minus how often it
                     is below: +1 means always above, 0 no difference, -1 always below
  p_value            exact permutation test on the ranks, two-sided: the share of all the ways to split
                     the runs between the sides that give a Cliff's delta at least as far from 0
There are too many splits to count for three sides, so those tests shuffle the runs at random instead.
A trend test uses the sum of level times rank over three ordered levels (Cuzick's trend test). Its difference, interval and delta are the last level against the first. The test of all
three groups uses the Kruskal-Wallis statistic, which has no direction, so it has a p-value only.
  p_holm             Holm correction across every test in the table
"""

import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"
sys.path.insert(0, str(PROJECT / "analysis"))
from cost_and_movement import COSTS, band_names  # noqa: E402
from snow_loss import FUTURE_NAMES, FUTURES, GROUPS  # noqa: E402

SEED = 30
ALL = ("starting group", "all squares")
STEPS_1950, STEPS_TODAY = "steps from brown in 1950", "steps from brown today"
NEAR = "1 to 2"  # the squares next to the brown area; steps 0 is the brown area itself
MOVEMENTS = ["off", "on"]
GROUP_PAIRS = [("mixed area", "mostly brown"), ("mixed area", "mostly white"), ("mostly brown", "mostly white")]
LEVEL_PAIRS = [(0, 1), (1, 2), (0, 2)]  # of three ordered levels: each step, then the whole way
COLUMNS = ["comparison", "test", "snow_future", "cost", "movement", "view", "group", "first", "second",
           "repeats_first", "repeats_second", "median_first", "median_second", "median_difference",
           "interval_low", "interval_high", "cliffs_delta", "p_value", "p_holm"]


class Changes:
    """The change in brown share of each run, looked up by snow future, cost, movement, view and group."""

    def __init__(self, runs):
        self.repeats = runs["run"].nunique()
        self.found = {key: part.sort_values("run")["change"].to_numpy() for key, part in
                      runs.groupby(["snow_future", "settings", "view", "group"])}

    def __call__(self, future, cost, movement, view, group):
        key = (future, f"cost-{cost}-movement-{movement}", view, group)
        values = self.found.get(key, np.array([]))
        if len(values) != self.repeats or np.isnan(values).any():
            sys.exit(f"{key} is missing repeats: {np.count_nonzero(~np.isnan(values))} of {self.repeats}")
        return values


class Tester:
    """Runs the tests, reusing one set of shuffles for every test of the same size."""

    def __init__(self, shuffles, resamples):
        self.shuffles, self.resamples = shuffles, resamples
        self.random = np.random.default_rng(SEED)
        self.orders = {}

    def shuffled(self, values):
        if len(values) not in self.orders:
            in_order = np.tile(np.arange(len(values), dtype=np.int16), (self.shuffles, 1))
            self.orders[len(values)] = self.random.permuted(in_order, axis=1)
        return values[self.orders[len(values)]]

    def shuffled_p(self, sides, statistic):
        """For three sides: share of shuffles at least as extreme as the runs, counting the runs themselves as one shuffle."""
        ranks = ranks_of(sides)
        ranks = ranks - ranks.mean()
        levels = np.repeat(np.arange(len(sides)), [len(side) for side in sides])
        found = statistic(ranks[None, :], levels)[0]
        return (1 + np.count_nonzero(statistic(self.shuffled(ranks), levels) >= found - 1e-9)) / (self.shuffles + 1)

    def interval(self, first, second):
        def medians(side):
            return np.median(self.random.choice(side, (self.resamples, len(side))), axis=1)
        return np.percentile(medians(second) - medians(first), [2.5, 97.5])

    def compare(self, sides):
        """The last side against the first. With two sides this is the pairwise test, with more the trend test."""
        first, second = sides[0], sides[-1]
        low, high = self.interval(first, second)
        return {"repeats_first": len(first), "repeats_second": len(second),
                "median_first": np.median(first), "median_second": np.median(second),
                "median_difference": np.median(second) - np.median(first),
                "interval_low": low, "interval_high": high,
                "cliffs_delta": np.sign(second[:, None] - first[None, :]).mean(),
                "p_value": exact_p(first, second) if len(sides) == 2 else self.shuffled_p(sides, trend)}


def ranks_of(sides):
    """Rank of every run among all sides together. Ties share their average rank."""
    return pd.Series(np.concatenate(sides)).rank().to_numpy()


def exact_p(first, second):
    """Share of all splits of the runs whose rank sum is at least as far from the middle, so also Cliff's delta."""
    ranks = np.rint(2 * ranks_of([first, second])).astype(int)  # doubled, so that tied ranks are whole numbers
    ways = np.zeros((len(second) + 1, ranks.sum() + 1))  # ways[n, total]: ways to pick n runs with this rank sum
    ways[0, 0] = 1
    for rank in ranks:
        ways[1:, rank:] += ways[:-1, :-rank].copy()
    middle = ranks.sum() * len(second) / len(ranks)
    far = np.abs(np.arange(ranks.sum() + 1) - middle) >= abs(ranks[len(first):].sum() - middle) - 1e-9
    return ways[-1, far].sum() / ways[-1].sum()


def trend(ranks, levels):
    """Distance from 0 of the sum of level times rank."""
    return np.abs(ranks @ (levels - levels.mean()))


def kruskal_wallis(ranks, levels):
    """The part of the Kruskal-Wallis statistic that shuffling changes."""
    return sum(ranks[:, levels == level].sum(axis=1) ** 2 / np.count_nonzero(levels == level)
               for level in np.unique(levels))


def holm(p_values):
    """Holm's step-down correction: the smallest p-value times the number of tests, the next times one fewer..."""
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    steps = p_values[order] * (len(p_values) - np.arange(len(p_values)))
    corrected = np.empty(len(p_values))
    corrected[order] = np.minimum(np.maximum.accumulate(steps), 1)
    return corrected


def group_tests(changes, tester):
    for future in FUTURES:
        for cost in COSTS:
            for movement in MOVEMENTS:
                sides = {group: changes(future, cost, movement, "starting group", group) for group in GROUPS[1:]}
                about = {"comparison": "starting group", "snow_future": future, "cost": cost, "movement": movement}
                yield about | {"test": "all three groups", "p_value": tester.shuffled_p(list(sides.values()), kruskal_wallis)}
                for first, second in GROUP_PAIRS:
                    yield about | {"test": "pair", "first": first, "second": second,
                                   **tester.compare([sides[first], sides[second]])}


def ordered_tests(tester, about, sides):
    """A trend test across ordered levels, then each pair of levels."""
    names = list(sides)
    yield about | {"test": "trend", "first": names[0], "second": names[-1], **tester.compare(list(sides.values()))}
    for first, second in LEVEL_PAIRS:
        yield about | {"test": "pair", "first": names[first], "second": names[second],
                       **tester.compare([sides[names[first]], sides[names[second]]])}


def snow_future_tests(changes, tester):
    for cost in COSTS:
        for movement in MOVEMENTS:
            sides = {FUTURE_NAMES[future]: changes(future, cost, movement, *ALL) for future in FUTURES}
            yield from ordered_tests(tester, {"comparison": "snow future", "cost": cost, "movement": movement,
                                              "group": ALL[1]}, sides)


def cost_tests(changes, tester):
    for future in FUTURES:
        for movement in MOVEMENTS:
            sides = {f"{cost}%": changes(future, cost, movement, *ALL) for cost in COSTS}
            yield from ordered_tests(tester, {"comparison": "mismatch cost", "snow_future": future,
                                              "movement": movement, "group": ALL[1]}, sides)


def movement_tests(changes, tester):
    """Movement on against off in each place, then whether it adds more near the brown area than in each far band.
    Near minus far is worked out inside each run, then compared between on and off runs, which are not paired."""
    places = [ALL] + [(view, band) for view in (STEPS_1950, STEPS_TODAY) for band in band_names()]
    far = [(view, band) for view in (STEPS_1950, STEPS_TODAY) for band in band_names()[2:]]
    for future in FUTURES:
        for cost in COSTS:
            about = {"comparison": "movement", "snow_future": future, "cost": cost, "first": "off", "second": "on"}
            for view, group in places:
                sides = [changes(future, cost, movement, view, group) for movement in MOVEMENTS]
                yield about | {"test": "on minus off", "view": view, "group": group, **tester.compare(sides)}
            for view, group in far:
                sides = [changes(future, cost, movement, view, NEAR) - changes(future, cost, movement, view, group)
                         for movement in MOVEMENTS]
                yield about | {"test": "near minus far", "view": view, "group": f"{NEAR} minus {group}",
                               **tester.compare(sides)}


def all_tests(changes, tester):
    found = pd.DataFrame([*group_tests(changes, tester), *snow_future_tests(changes, tester),
                          *cost_tests(changes, tester), *movement_tests(changes, tester)])
    found["p_holm"] = holm(found["p_value"])
    found["cost"] = found["cost"].astype("Int64")  # blank where the costs themselves are compared
    return found[COLUMNS]


def p_text(p):
    return "below 0.001" if p < 0.001 else f"{p:.3f}"


def cell(row):
    """Median difference with its interval, Cliff's delta and the corrected p-value."""
    return (f"{row['median_difference']:+.1f} ({row['interval_low']:+.1f} to {row['interval_high']:+.1f}); "
            f"{row['cliffs_delta']:+.2f}; {p_text(row['p_holm'])}")


def setup_text(cost, movement):
    return f"{cost}%, movement {movement}"


def markdown(found, tester, repeats):
    """Text of claim-tests.md: the severe-loss tests for groups and movement, and all tests of futures and costs."""
    table = {tuple("" if pd.isna(value) else value for value in key): row for key, row in
             zip(found[COLUMNS[:9]].itertuples(index=False, name=None), found.to_dict("records"))}

    def get(comparison, test, future="", cost="", movement="", view="", group="", first="", second=""):
        return table[(comparison, test, future, cost, movement, view, group, first, second)]

    setups = [(cost, movement) for cost in COSTS for movement in MOVEMENTS]
    lines = [
        "# Tests of the simulation claims",
        "",
        "**These tests show what the model does, not what real hares will do.** The 2100 results are \"what if\" "
        "scenarios: the model does not beat the guess that nothing has changed since 1950.",
        "",
        f"**The p-values depend on the number of repeats, which we chose ({repeats} a setup).** A small p-value says "
        "a difference is larger than chance between repeats would give. It does not say the difference is large or "
        "that the model is right. With more repeats, even a tiny difference gets a small p-value, so read the size "
        "first.",
        "",
        "What is compared is the change in brown share from today (2026) to 2100, in percentage points, one number "
        "per run. No repeats are paired.",
        "",
        "**Each cell** gives the difference between the medians of the two sides with its 95% bootstrap percentile "
        "interval; then Cliff's delta (+1 or -1: the two sides do not overlap, 0: no difference); then the two-sided "
        f"permutation p-value, Holm-corrected across all {len(found)} tests. Every test is in `claim-tests.csv`.",
        "",
        "**The intervals cover chance between repeats only.** The snow, starting map, births, survival and movement "
        "rates are the same in every repeat, so the real uncertainty is much wider.",
        "",
        "Tests of two sides count every possible split, so their p-values are exact. The trend and the test of all "
        f"three groups use {tester.shuffles:,} random shuffles.",
        "",
        "## Starting groups, severe loss",
        "",
        "A plus sign means the second group gains more.",
        "",
        "| Setup | Mixed area, then mostly brown | Mixed area, then mostly white | Mostly brown, then mostly white "
        "| All three groups, p |", "|---|---|---|---|---|",
    ]
    for cost, movement in setups:
        pairs = [get("starting group", "pair", "severe", cost, movement, first=first, second=second)
                 for first, second in GROUP_PAIRS]
        together = get("starting group", "all three groups", "severe", cost, movement)
        lines.append(f"| {setup_text(cost, movement)} | " + " | ".join(cell(row) for row in pairs)
                     + f" | {p_text(together['p_holm'])} |")

    trend_note = ("The trend test looks for a steady order across the three levels. It can pass when change rises and "
                  "then falls, so read the steps first.")
    def ordered_section(title, corner, comparison, names, abouts):
        """Table of the steps between three ordered levels and their trend test. abouts: {row label: setup}."""
        steps = [f"{names[a]} to {names[b]}".capitalize() for a, b in LEVEL_PAIRS]
        section = ["", f"## {title}", "", trend_note, "", f"| {corner} | " + " | ".join(steps) + " | Trend, p |",
                   "|---|---|---|---|---|"]
        for label, about in abouts.items():
            pairs = [get(comparison, "pair", **about, group=ALL[1], first=names[a], second=names[b])
                     for a, b in LEVEL_PAIRS]
            order = get(comparison, "trend", **about, group=ALL[1], first=names[0], second=names[-1])
            section.append(f"| {label} | " + " | ".join(cell(row) for row in pairs) + f" | {p_text(order['p_holm'])} |")
        return section

    lines += ordered_section(
        "Snow futures, all squares", "Setup", "snow future", [FUTURE_NAMES[future] for future in FUTURES],
        {setup_text(cost, movement): {"cost": cost, "movement": movement} for cost, movement in setups})
    lines += ordered_section(
        "Mismatch costs, all squares", "Snow future", "mismatch cost", [f"{cost}%" for cost in COSTS],
        {f"{FUTURE_NAMES[future]}, movement {movement}": {"future": future, "movement": movement}
         for future in FUTURES for movement in MOVEMENTS})

    lines += ["", "## Movement on minus off, severe loss", "",
              f"The rows with \"minus\" ask whether movement adds more {NEAR} steps away than farther out. "
              "A plus sign means it does."]
    for view, title in [(STEPS_1950, "Steps from the 1950 brown area"),
                        (STEPS_TODAY, "Check: steps from the squares mostly brown today")]:
        lines += ["", f"| {title} | " + " | ".join(f"{cost}% cost" for cost in COSTS) + " |", "|---|---|---|---|"]
        places = [("on minus off", view, band) for band in band_names()]
        places += [("near minus far", view, f"{NEAR} minus {band}") for band in band_names()[2:]]
        for test, place, group in ([("on minus off", *ALL)] if view == STEPS_1950 else []) + places:
            tests = [get("movement", test, "severe", cost, view=place, group=group, first="off", second="on")
                     for cost in COSTS]
            lines.append(f"| {group} | " + " | ".join(cell(row) for row in tests) + " |")

    lines += ["", "## How the smallest p-value depends on repeats", "",
              "The exact two-sided p-value, before correction, when two sides do not overlap at all. The same clear "
              "difference cannot reach 0.05 with 3 repeats a side.", "",
              "| Repeats a side | Smallest possible p |", "|---|---|"]
    lines += [f"| {n} | {2 / comb(2 * n, n):.2g} |" for n in (3, 5, 10, 20)]
    return "\n".join(lines) + "\n"


def main():
    """Read the saved runs, test the claims and save the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=RESULTS / "cost-and-movement-runs.csv")
    parser.add_argument("--out", default=RESULTS)
    parser.add_argument("--shuffles", type=int, default=100_000)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    changes = Changes(pd.read_csv(args.runs))
    tester = Tester(args.shuffles, args.resamples)
    found = all_tests(changes, tester)
    saved = found.round({name: 4 for name in COLUMNS if name.startswith(("median", "interval", "cliffs"))})
    for name in ("p_value", "p_holm"):
        saved[name] = saved[name].map("{:.4g}".format)  # significant digits, so that a tiny p-value is not saved as 0
    saved.to_csv(out / "claim-tests.csv", index=False, lineterminator="\n")
    (out / "claim-tests.md").write_text(markdown(found, tester, changes.repeats))
    print(f"Saved {len(found)} tests in {out}")


if __name__ == "__main__":
    main()
