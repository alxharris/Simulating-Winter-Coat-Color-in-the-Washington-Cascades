"""Score the past check with ROC-AUC and F1. A descriptive check, not a test that settles anything.

Run from the project root, after records/past_check.py:
  python records/past_check_metrics.py
It reads results/past-check-records.csv, results/past-check.csv and the saved runs in
results/real-area-to-today.csv.gz (nothing is simulated), and saves in results/:
  past-check-metrics.csv  one row per set of records and predictor
  past-check-metrics.md   the same scores with a written summary

ROC-AUC is the chance that a random brown hare has a higher predicted brown share than a random white one
(a tie counts half; 0.5 is guessing). F1 calls a hare brown when its predicted brown share is 50% or more,
and combines how many brown calls are right with how many brown hares are found (0 to 1, higher is better).

Each hare's prediction is the median of the repeats, as saved in past-check-records.csv. The intervals and
p-values use it too. Each repeat is also scored alone, because the median hides how much the repeats differ.

Both keep a place's hares together (places are those of past_check.py):
- Intervals resample whole places. A resample with one color only has no ROC-AUC, and one with no brown hare
  and no brown call has no F1. Those are left out and counted.
- P-values move each place's colors, as a block, to another place with the same number of hares. Places of
  different sizes cannot trade without splitting one. Every arrangement is tried, so there is no chance in the
  p-value: it is the share of arrangements that score at least as well as the real one, which is included.
"""

import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np

from draw_maps import save
from past_check import (GUESS, RECORD_SETS, RESULTS, SEED, SET_TITLES, label_of, model_shares, predictions, read,
                        resample_places)

CUTOFF = 50  # percent: a hare is called brown at or above this
NEAR = 10  # points: closer to the cutoff than this, a small change in brown share could flip the call


def roc_auc(chance, brown, weights):
    """One ROC-AUC per row of weights (how many times each hare counts); blank (nan) with one color only."""
    pairs = (np.sign(chance[brown][:, None] - chance[~brown][None, :]) + 1) / 2
    browns, whites = weights[:, brown], weights[:, ~brown]
    with np.errstate(invalid="ignore"):
        return ((browns @ pairs) * whites).sum(axis=1) / (browns.sum(axis=1) * whites.sum(axis=1))


def f1(chance, brown, weights):
    """One F1 per row of weights; blank (nan) with no brown hare and no brown call."""
    called = chance >= CUTOFF
    with np.errstate(invalid="ignore"):
        return 2 * weights[:, called & brown].sum(axis=1) / (weights[:, called].sum(axis=1)
                                                           + weights[:, brown].sum(axis=1))


METRICS = {"roc_auc": roc_auc, "f1": f1}


def can_move(places):
    """Which hares are in a place that has another of the same size to trade colors with."""
    sizes = np.bincount(places)
    return np.isin(sizes[places], [size for size in set(sizes) if (sizes == size).sum() > 1])


def arrangements_of(brown, places):
    """Every distinct way to move whole places' colors between places with the same number of hares."""
    members = [np.flatnonzero(places == place) for place in np.unique(places)]
    same_size = [[m for m in members if len(m) == size] for size in sorted({len(m) for m in members})]
    found = set()
    for orders in product(*(permutations(group) for group in same_size)):
        moved = brown.copy()
        for group, order in zip(same_size, orders):
            for to, source in zip(group, order):
                moved[to] = brown[source]
        found.add(tuple(moved))
    return np.array(sorted(found))


def rounded(value):
    return "" if np.isnan(value) else round(float(value), 4)


def score(chance, repeats, brown, places, weights, arrangements):
    """Both metrics for one predictor. `repeats` is (hares x repeats)."""
    called, unweighted = chance >= CUTOFF, np.ones((1, len(brown)))
    row = {"repeats": repeats.shape[1]}
    for name, metric in METRICS.items():
        value = metric(chance, brown, unweighted)[0]
        drawn = metric(chance, brown, weights)
        usable = drawn[~np.isnan(drawn)]
        low, high = np.percentile(usable, [2.5, 97.5]) if len(usable) else (np.nan, np.nan)
        shuffled = np.array([metric(chance, colors, unweighted)[0] for colors in arrangements])
        alone = np.array([metric(repeat, brown, unweighted)[0] for repeat in repeats.T])
        row |= {name: rounded(value), f"{name}_low": rounded(low), f"{name}_high": rounded(high),
                f"{name}_usable": rounded(len(usable) / len(drawn)),
                f"{name}_p": rounded(np.nan if np.isnan(value) else np.mean(shuffled >= value - 1e-9)),
                f"{name}_repeats_median": rounded(np.median(alone)),
                f"{name}_repeats_lowest": rounded(alone.min()), f"{name}_repeats_highest": rounded(alone.max())}
    return row | {"arrangements": len(arrangements), "smallest_p": rounded(1 / len(arrangements)),
                  "hares_that_can_move": int(can_move(places).sum()),
                  "brown_hares_that_can_move": int((can_move(places) & brown).sum()),
                  "f1_all_brown": rounded(f1(np.full(len(brown), 100.0), brown, unweighted)[0]),
                  "brown_called_brown": int((called & brown).sum()),
                  "white_called_brown": int((called & ~brown).sum()),
                  "brown_called_white": int((~called & brown).sum()),
                  "near_cutoff": int((np.abs(chance - CUTOFF) < NEAR).sum())}


def limit_of(places):
    """The limit that goes next to every number. The largest place is the Mills trapping area (O13 and O14)."""
    counts = np.bincount(places)
    largest = f", {counts.max()} from one trapping area" if counts.max() > 1 else ", one hare each"
    return f"Descriptive: {len(places)} hares in {len(counts)} places{largest}"


def in_brackets(limit):
    return f"({limit[0].lower()}{limit[1:]})"


def to_2dp(value):
    return "none" if value == "" else f"{value:.2f}"


def span(values):
    low, high = to_2dp(min(values)), to_2dp(max(values))
    return low if low == high else f"{low} to {high}"


def span_count(values):
    return str(min(values)) if min(values) == max(values) else f"{min(values)} to {max(values)}"


def main_findings(guess, models):
    """What the main scores do and do not show, in plain words.

    The numbers and "beats" or "does not beat" follow the scores. The last two points and SET_CAVEATS describe
    these records, so read them again if the records change.
    """
    limit = in_brackets(guess["limit"])
    best_run = max(r["roc_auc_repeats_highest"] for r in models)
    beats = any(r["roc_auc_repeats_median"] > guess["roc_auc"] for r in models)
    lines = [
        "## What the main scores show", "",
        f"- **F1.** The model scores {span([r['f1'] for r in models])} and the no-change guess {to_2dp(guess['f1'])} "
        f"{limit}. The model calls {span_count([r['brown_called_brown'] for r in models])} of {guess['brown_hares']} "
        f"brown hares brown, and the guess {guess['brown_called_brown']}. Calling every hare brown would score "
        f"{to_2dp(guess['f1_all_brown'])}. {guess['near_cutoff']} of the guess's {guess['hares']} predictions are within "
        f"{NEAR} points of the {CUTOFF}% cutoff, so its F1 could easily change.",
        f"- **ROC-AUC.** The model {'beats' if beats else 'does not beat'} the no-change guess on ROC-AUC. A typical "
        f"repeat scores {span([r['roc_auc_repeats_median'] for r in models])}, and the guess {to_2dp(guess['roc_auc'])} "
        f"{limit}. The best single repeat scores {to_2dp(best_run)}. Taking the median brown share of the repeats first "
        f"gives {span([r['roc_auc'] for r in models])}. Where that is higher than a typical repeat, it rests on small "
        "differences between brown shares that vary from repeat to repeat.",
        f"- **P-values.** Only places with the same number of hares can trade colors, which leaves "
        f"{guess['arrangements']} arrangements, so {to_2dp(guess['smallest_p'])} is the smallest p this method can give "
        f"{limit}. The other {guess['hares'] - guess['hares_that_can_move']} hares never move, so the p-value rests on "
        f"{guess['hares_that_can_move']} hares, {guess['brown_hares_that_can_move']} of them brown. It does not "
        "compare the model with the guess."]
    if all(r[f"{name}_p"] == r["smallest_p"] for r in [guess, *models] for name in METRICS):
        lines[-1] += " Every predictor gets that smallest p, so the p-values do not tell them apart."
    return [*lines,
            "- **Ranges.** With so few places, they mostly show which places happened to be drawn. The high ends come "
            "from draws that miss the largest place.",
            "- **Not a random sample.** Most brown hares were trapped in one area, and the photos show only white "
            "ones. So the scores partly reflect how the records were collected.", ""]


SET_CAVEATS = {
    "with Jones": "The Jones hares were chosen to have similar numbers of each color, and all come from one square in "
                  "one week. They are not a brown share.",
    "without Mills 2014-15 trapping": "Only one of these hares is brown, so every score rests on it. A range of 1.00 "
                                      "to 1.00 is not certainty: any draw with that hare gives the same score.",
}


def table(chosen, name, title):
    """One metric for one set of records, with the limit on every row."""
    near = name == "f1"
    head = ["Predictor", title, "Range from places", "Repeats alone", "p", *(["Near cutoff"] if near else []), "Limit"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in chosen:
        alone = "one prediction" if r["predictor"] == GUESS else (
            f"{to_2dp(r[name + '_repeats_median'])} ({to_2dp(r[name + '_repeats_lowest'])} to "
            f"{to_2dp(r[name + '_repeats_highest'])})")
        cells = [label_of(r["predictor"]), to_2dp(r[name]), f"{to_2dp(r[name + '_low'])} to {to_2dp(r[name + '_high'])}", alone,
                 f"{to_2dp(r[name + '_p'])} ({to_2dp(r['smallest_p'])})", *([str(r["near_cutoff"])] if near else []),
                 r["limit"]]
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def markdown(rows, errors):
    """The scores as tables, with a written summary."""
    guess, *models = [r for r in rows if r["records"] == "main"]
    limit = guess["limit"]
    guess_error = errors["main", GUESS]
    model_errors = [errors["main", r["predictor"]] for r in models]
    beats = min(model_errors) < guess_error
    lines = [
        "# ROC-AUC and F1 for the past check", "",
        f"**{limit}.** These scores describe a few hares that were not sampled at random. They do not test whether "
        "the model is right.", "",
        "## What `error` means in `past-check.csv`", "",
        "Error is the average squared difference between the predicted chance of brown and the hare's color "
        "(1 brown, 0 white). Lower is better, and saying 50% for every hare gives 0.25. On the main hares the model's "
        f"error is {span(model_errors)}. It {'beats' if beats else 'does not beat'} the no-change guess (nothing has "
        f"changed since 1950), which scores {to_2dp(guess_error)} {in_brackets(limit)}. With an earlier "
        "starting map that included 19 doubtful records, the guess scored 0.16.", "",
        *main_findings(guess, models),
        "## How to read the tables", "",
        "- **ROC-AUC**: the chance that a random brown hare has a higher predicted brown share than a random white "
        "one. 0.5 is no better than chance and 1 is perfect. It uses only the order of the predictions, not their "
        "size.",
        f"- **F1**: brown is the positive class, and a hare is called brown at {CUTOFF}% or more. 1 is perfect.",
        "- The score, its range and its p-value use each hare's median brown share over the repeats.",
        "- **Range from places**: 95% range when whole places are resampled.",
        "- **Repeats alone**: median (lowest to highest) when each repeat is scored by itself, as `error` is.",
        "- **p**: share of the arrangements of whole places' colors that score at least as well as the real one. The "
        "smallest possible p is in brackets.",
        f"- **Near cutoff**: hares predicted within {NEAR} points of {CUTOFF}%, whose call could easily flip.", ""]
    for set_name in RECORD_SETS:
        chosen = [r for r in rows if r["records"] == set_name]
        first = chosen[0]
        lines += [f"## {SET_TITLES[set_name]}", ""]
        lines += [SET_CAVEATS[set_name], ""] if set_name in SET_CAVEATS else []
        lines += table(chosen, "roc_auc", "ROC-AUC") + table(chosen, "f1", "F1")
        lines += [f"Calling every hare brown gives an F1 of {to_2dp(first['f1_all_brown'])} {in_brackets(first['limit'])}. "
                  f"{1 - first['roc_auc_usable']:.0%} of resamples had no ROC-AUC, because "
                  f"their hares were all one color, and {1 - first['f1_usable']:.0%} had no F1, because no hare was "
                  "brown or called brown. They were left out.", ""]
    return "\n".join(lines)


def main():
    """Score the saved past check with both metrics and save the table and text."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, default=RESULTS / "past-check-records.csv")
    parser.add_argument("--scores", type=Path, default=RESULTS / "past-check.csv")
    parser.add_argument("--runs", type=Path, default=RESULTS / "real-area-to-today.csv.gz")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()

    listed = read(args.records)
    setups = [column for column in listed[0] if column.startswith("cost-")]
    records = [{**r, "winter": int(r["winter"])} for r in listed if r["scored"] == "yes"]
    errors = {(r["records"], r["predictor"]): float(r["error"]) for r in read(args.scores) if r["year"] == "year seen"}
    shares = model_shares(args.runs, {(r["square"], r["winter"]) for r in records})

    rows = []
    for set_name, keep in RECORD_SETS.items():
        chosen = [r for r in records if keep(r)]
        brown = np.array([r["color"] == "brown" for r in chosen])
        places = np.unique([int(r["place"]) for r in chosen], return_inverse=True)[1]  # numbered from 0, no gaps
        weights = resample_places(places, args.resamples, np.random.default_rng(SEED))
        arrangements = arrangements_of(brown, places)
        for name in [GUESS, *setups]:
            chance = np.array([float(r["starting_brown_share" if name == GUESS else name]) for r in chosen])
            repeats = chance[:, None] if name == GUESS else 100 * predictions(
                shares, name, [(r["square"], r["winter"]) for r in chosen])
            rows.append({"records": set_name, "year": "year seen", "predictor": name, "hares": len(chosen),
                         "brown_hares": int(brown.sum()), "places": int(places.max()) + 1,
                         **score(chance, repeats, brown, places, weights, arrangements), "limit": limit_of(places)})

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "past-check-metrics.csv", rows, list(rows[0]))
    (args.out / "past-check-metrics.md").write_text(markdown(rows, errors), encoding="utf-8")
    print(f"Saved past-check-metrics.csv and past-check-metrics.md in {args.out}")


if __name__ == "__main__":
    main()
