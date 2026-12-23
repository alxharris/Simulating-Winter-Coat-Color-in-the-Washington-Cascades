"""Run the hare simulation from a settings file and save a results table.

    python run.py settings/one-square.toml
    python run.py settings/example-set.toml

The table is saved as results/<settings file name>.csv unless --output is given.

A settings file with [[setups]] describes a set: every setup is run several times, with
several runs at once. Each finished run is kept, so the same command continues after a stop.
Their joined table is compressed and ends in .csv.gz.
"""

import argparse
import csv
import fcntl
import gzip
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from pathlib import Path
from string import ascii_uppercase

PROJECT = Path(__file__).resolve().parent
# Read once, so that editing the file while a set is running cannot change its later runs.
MODEL = (PROJECT / "simulation" / "hares.slim").read_text()

# Counted by SLiM since the last count, and blank in the first year.
YOUNG_COLUMNS = ["young_weaned", "young_left", "young_arrived", "young_survivors"]

COLUMNS = [
    "square", "row", "column", "year", "run", "seed", "settings",
    "hares_per_square", "mismatch_cost", "brown_mismatch_cost", "minimum_brown_variant_frequency",
    "movement", "movement_rate",
    "starting_hares", "starting_brown_share", "snowy_winter_weeks",
    "birth_adjustment", "young_born_per_female", "births_realistic",
    "brown_share", "hares", "brown_variant_frequency",
    *YOUNG_COLUMNS,
]

WINTER_WEEKS = 16

# Yearly rates for every square, from dense, mature forest in Montana.
ADULT_SURVIVAL = 0.34  # before any mismatch cost
YOUNG_SURVIVAL = 0.31  # the same, counted from weaning
YEARLY_GROWTH = 1.14  # 14% more hares each year, well below the hare limit

# Published births count newborn young, so weaned young are converted before comparing.
SURVIVAL_TO_WEANING = 0.56  # Zimova 2016, Table 2
# Our own cutoff: three litters of the largest average size, 6.9 (Oli 2023, p. 2).
MOST_REALISTIC_YOUNG_BORN = 20.7
# If nearly every hare dies each winter, no number of births gives 14% growth.
# Stop here so the run can finish; the square then shrinks.
MOST_YOUNG_BORN = 100

# Every setting, with the type it must have and the smallest and largest value allowed.
WORLD_SETTINGS = {
    "name": (str, None, None),
    "run": (int, 1, None),
    "seed": (int, 0, 2**63 - 1),
    "start_year": (int, None, None),
    "end_year": (int, None, None),
    "hares_per_square": (int, 2, 1_000_000),  # the hare limit; births need two parents
    "mismatch_cost": ((int, float), 0, 100),  # percent lower survival per mismatched week
    # The same for brown hares on snow. Optional, for testing a lower cost: left out,
    # it is mismatch_cost, so both colors pay the same, as in the main runs.
    "brown_mismatch_cost": ((int, float), 0, 100),
    "minimum_brown_variant_frequency": ((int, float), 0, 1),  # 0 turns it off
    "movement": (bool, None, None),
    "movement_rate": ((int, float), 0, 100),  # percent of young that settle in a neighboring square
    "squares": (list, None, None),
}
SQUARE_SETTINGS = {
    "name": (str, None, None),
    "row": (int, 1, 26),  # counted from the north, with one letter for each row
    "column": (int, 1, 1000),  # counted from the west
    "starting_hares": (int, 2, None),
    "starting_brown_share": ((int, float), 0, 100),  # percent
    "snowy_winter_weeks": ((int, float), 0, WINTER_WEEKS),
}
# Optional for each square: [winter, snowy weeks] pairs, in order. From that winter on, the
# square has that many snowy weeks. Births and the first year keep snowy_winter_weeks.
# A winter is named after the year it ends in, so winter 1961 is December 1960 to March 1961.
SNOW_CHANGES = "snow_changes"
# Only in the settings of a set. Each setup also has a name and any world settings of its own.
SET_SETTINGS = {
    "repeats": (int, 1, 10_000),
    "seed": WORLD_SETTINGS["seed"],
    "setups": (list, None, None),
}

# SLiM's memory follows the most hares alive at once, just after births. Measured at 520 to
# 620 bytes per hare in grids of 616 squares, and rounded up.
BYTES_PER_HARE = 700


def read_settings(path):
    """Read a settings file, stopping with a clear message if it cannot be read."""
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        sys.exit(f"Could not read {path}: {error}")


def settings_of_each_run(found, path):
    """Turn the settings of a set into the settings of every run, in order."""
    shared = {name: value for name, value in found.items() if name not in SET_SETTINGS}
    check_settings({name: found[name] for name in SET_SETTINGS if name in found}, SET_SETTINGS, path)
    if not found["setups"]:
        sys.exit(f"{path}: setups must list at least one setup")
    for name in ("name", "run"):
        if name in shared:
            sys.exit(f"{path}: {name} cannot be set for a whole set of runs")

    runs = []
    names = set()
    for setup in found["setups"]:
        where = f"{path}, setup {setup.get('name', 'without a name')}"
        for name in ("run", "seed", "squares"):
            if name in setup:
                sys.exit(f"{where}: {name} cannot be set for one setup")
        check_world(with_brown_cost(shared | setup | {"run": 1, "seed": found["seed"]}), where)
        if setup["name"] in names:
            sys.exit(f"{path}: two setups are named {setup['name']}")
        names.add(setup["name"])
        for run in range(1, found["repeats"] + 1):
            seed = seed_of_run(found["seed"], setup["name"], run)
            runs.append(with_brown_cost(shared | setup | {"run": run, "seed": seed}))
    return runs


def seed_of_run(set_seed, setup_name, run):
    """A seed for one run. It stays the same when setups or repeats are added to the set."""
    digest = hashlib.sha256(f"{set_seed}/{setup_name}/{run}".encode()).digest()
    return int.from_bytes(digest[:8]) % 10**12  # short enough for spreadsheets to keep exactly


def with_brown_cost(settings):
    """The settings, with brown hares paying mismatch_cost on snow if they have no cost of their own."""
    if "brown_mismatch_cost" in settings or "mismatch_cost" not in settings:
        return settings  # a missing mismatch_cost is named by check_world
    return settings | {"brown_mismatch_cost": settings["mismatch_cost"]}


def check_world(settings, path):
    """Stop with a clear message if anything is wrong with the settings of one run."""
    check_settings(settings, WORLD_SETTINGS, path)
    if settings["end_year"] < settings["start_year"]:
        sys.exit(f"{path}: end_year is before start_year")
    if not settings["squares"]:
        sys.exit(f"{path}: squares must list at least one square")
    for square in settings["squares"]:
        check_settings({name: value for name, value in square.items() if name != SNOW_CHANGES},
                       SQUARE_SETTINGS, path)
        check_snow_changes(square.get(SNOW_CHANGES, []), settings["start_year"],
                           f"{path}, square {square['name']}")
        if square["starting_hares"] > settings["hares_per_square"]:
            sys.exit(f"{path}: starting_hares is more than hares_per_square")
    check_positions(settings["squares"], path)


def check_snow_changes(changes, start_year, path):
    """Stop if a square's snow changes are not [winter, snowy weeks] pairs, in order, after the start."""
    def is_number(value, kinds=(int, float)):
        return isinstance(value, kinds) and not isinstance(value, bool)

    if not isinstance(changes, list) or not all(
        isinstance(change, list) and len(change) == 2 and is_number(change[0], int)
        and is_number(change[1]) and 0 <= change[1] <= WINTER_WEEKS
        for change in changes
    ):
        sys.exit(f"{path}: {SNOW_CHANGES} must be a list of [winter, snowy weeks] pairs, "
                 f"with whole-number winters and 0 to {WINTER_WEEKS} weeks, not {changes!r}")
    winters = [winter for winter, _ in changes]
    if winters and winters[0] <= start_year:
        sys.exit(f"{path}: every winter in {SNOW_CHANGES} must be after start_year, "
                 f"because the first year and the births use snowy_winter_weeks")
    if any(later <= earlier for earlier, later in zip(winters, winters[1:])):
        sys.exit(f"{path}: the winters in {SNOW_CHANGES} must be in order, each once")


def snow_of_each_year(settings, square):
    """Snowy weeks for every year of the run. Each year has the winter that ended in it.

    The first year is the starting state, before any winter, so it shows the starting snow.
    """
    weeks = square["snowy_winter_weeks"]
    changes = dict(square.get(SNOW_CHANGES, []))
    snow = []
    for year in range(settings["start_year"], settings["end_year"] + 1):
        weeks = changes.get(year, weeks)
        snow.append(weeks)
    return snow


def check_positions(squares, path):
    """Stop if two squares clash, or a name does not match its position. Gaps are fine."""
    names = set()
    name_at = {}
    for square in squares:
        name, position = square["name"], (square["row"], square["column"])
        if name in names:
            sys.exit(f"{path}: two squares are named {name}")
        if position in name_at:
            sys.exit(f"{path}: {name_at[position]} and {name} are both at "
                     f"row {square['row']}, column {square['column']}")
        names.add(name)
        name_at[position] = name
    for (row, column), name in name_at.items():
        expected = f"{ascii_uppercase[row - 1]}{column}"
        if name != expected:
            sys.exit(f"{path}: {name} should be named {expected}, "
                     f"because it is at row {row}, column {column}")


def check_settings(found, expected, path):
    """Stop with a clear message if a settings file has an unknown, missing or out-of-range value."""
    unknown = sorted(found.keys() - expected.keys())
    missing = sorted(expected.keys() - found.keys())
    if unknown or missing:
        sys.exit(f"{path}: unknown settings: {unknown}, missing settings: {missing}")

    for name, (kind, smallest, largest) in expected.items():
        value = found[name]
        # Python counts true and false as whole numbers, so refuse them by name.
        if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
            sys.exit(f"{path}: {name} has the wrong type of value: {value!r}")
        # Written this way round so that "nan" is refused too.
        if smallest is not None and not value >= smallest:
            sys.exit(f"{path}: {name} must be at least {smallest}, not {value}")
        if largest is not None and not value <= largest:
            sys.exit(f"{path}: {name} must be at most {largest}, not {value}")


def young_weaned_per_female(brown_chance, mismatch_cost, brown_mismatch_cost, snowy_weeks):
    """Young each female must wean a year, on average, for 14% growth.

    brown_chance (that a starting hare is brown) and both costs are from 0 to 1.
    mismatch_cost is paid by white hares on bare ground, brown_mismatch_cost by brown hares on snow.
    Half of all hares are female, so
    growth = winter survival x (adult survival + young survival x young per female / 2).
    Winter survival follows the same rule as simulation/hares.slim: change both together.
    """
    white_survival = (1 - mismatch_cost) ** (WINTER_WEEKS - snowy_weeks)
    brown_survival = (1 - brown_mismatch_cost) ** snowy_weeks
    winter_survival = (1 - brown_chance) * white_survival + brown_chance * brown_survival

    most = MOST_YOUNG_BORN * SURVIVAL_TO_WEANING
    if winter_survival == 0:
        return most
    return min(most, 2 * (YEARLY_GROWTH / winter_survival - ADULT_SURVIVAL) / YOUNG_SURVIVAL)


def starting_conditions(settings, square):
    """Work out one square's starting copies of the brown variant and its births."""
    # A brown hare needs two copies, so brown share is the frequency squared.
    starting_frequency = math.sqrt(square["starting_brown_share"] / 100)
    gene_copies = 2 * square["starting_hares"]
    starting_copies = max(
        round(starting_frequency * gene_copies),
        math.ceil(settings["minimum_brown_variant_frequency"] * gene_copies),
    )

    # Births are set once, from the square's own starting conditions, and never change
    # after that. Movement is ignored.
    # The chance that two copies drawn from the square are both the brown variant.
    brown_chance = starting_copies * (starting_copies - 1) / (gene_copies * (gene_copies - 1))
    weaned_per_female = young_weaned_per_female(
        brown_chance, settings["mismatch_cost"] / 100, settings["brown_mismatch_cost"] / 100,
        square["snowy_winter_weeks"])
    return starting_copies, weaned_per_female


def simulate(settings):
    """Simulate every square together and yield the rows of the results table."""
    squares = settings["squares"]
    conditions = [starting_conditions(settings, square) for square in squares]
    snow = [snow_of_each_year(settings, square) for square in squares]
    movement_rate = settings["movement_rate"] / 100 if settings["movement"] else 0

    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "hares.slim").write_text(MODEL)
        with (Path(folder) / "squares.csv").open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")  # SLiM misreads Windows line ends
            writer.writerow([
                "row", "column", "starting_hares", "starting_copies", "young_weaned_per_female",
            ])
            for square, (starting_copies, weaned_per_female) in zip(squares, conditions):
                writer.writerow([
                    square["row"], square["column"], square["starting_hares"], starting_copies,
                    weaned_per_female,
                ])
        # One line per year, from the first, with one value per square in the same order.
        # Snow after the last year is never written, so it cannot change any random draw.
        with (Path(folder) / "snow.csv").open("w") as file:
            for weeks in zip(*snow):
                file.write(",".join(str(value) for value in weeks) + "\n")

        # SLiM runs inside the temporary folder, so the file names need no quoting.
        # It prints every year to a pipe. If this program is killed, the pipe closes and
        # SLiM stops at its next year instead of running on unseen.
        subprocess.run(
            [
                find_slim(),
                "-s", str(settings["seed"]),
                "-d", f"START_YEAR={settings['start_year']}",
                "-d", f"END_YEAR={settings['end_year']}",
                "-d", f"HARE_LIMIT={settings['hares_per_square']}",
                "-d", f"ADULT_SURVIVAL={ADULT_SURVIVAL}",
                "-d", f"YOUNG_SURVIVAL={YOUNG_SURVIVAL}",
                "-d", f"MISMATCH_COST={settings['mismatch_cost'] / 100}",
                "-d", f"BROWN_MISMATCH_COST={settings['brown_mismatch_cost'] / 100}",
                "-d", f"WINTER_WEEKS={WINTER_WEEKS}",
                "-d", f"MOVEMENT_RATE={movement_rate}",
                "-d", "SQUARES='squares.csv'",
                "-d", "SNOW='snow.csv'",
                "-d", "OUTPUT='years.csv'",
                "hares.slim",
            ],
            cwd=folder, check=True, stdout=subprocess.PIPE,
        )
        with (Path(folder) / "years.csv").open(newline="") as file:
            for counts in csv.DictReader(file):
                # SLiM numbers the squares from 1, in the order they were given.
                index = int(counts["square"]) - 1
                _, weaned_per_female = conditions[index]
                weeks = snow[index][int(counts["year"]) - settings["start_year"]]
                yield table_row(settings, squares[index], weaned_per_female, weeks, counts)


def young_born_per_female(weaned_per_female):
    """Turn young weaned into young born, to compare with published births."""
    return round(weaned_per_female / SURVIVAL_TO_WEANING, 1)


def table_row(settings, square, weaned_per_female, snowy_weeks, counts):
    """One row of the results table, from SLiM's counts for one square and year.

    snowy_weeks is the snow of the winter that ended that year.
    """
    year, hares = int(counts["year"]), int(counts["hares"])
    is_start = year == settings["start_year"]
    young_born = young_born_per_female(weaned_per_female)
    return {
        "square": square["name"],
        "row": square["row"],
        "column": square["column"],
        "year": year,
        "run": settings["run"],
        "seed": settings["seed"],
        "settings": settings["name"],
        "hares_per_square": settings["hares_per_square"],
        "mismatch_cost": settings["mismatch_cost"],
        "brown_mismatch_cost": settings["brown_mismatch_cost"],
        "minimum_brown_variant_frequency": settings["minimum_brown_variant_frequency"],
        "movement": "on" if settings["movement"] else "off",
        "movement_rate": settings["movement_rate"],
        "starting_hares": square["starting_hares"],
        "starting_brown_share": square["starting_brown_share"],
        "snowy_winter_weeks": snowy_weeks,
        "birth_adjustment": round(weaned_per_female / young_weaned_per_female(0, 0, 0, 0), 3),
        "young_born_per_female": young_born,
        "births_realistic": "yes" if young_born <= MOST_REALISTIC_YOUNG_BORN else "no",
        # A square with no hares left has no brown share, so leave it blank.
        "brown_share": 100 * int(counts["brown_hares"]) / hares if hares else "",
        "hares": hares,
        "brown_variant_frequency": int(counts["variant_copies"]) / (2 * hares) if hares else "",
        # The first year is the starting state, so nothing was born before it.
        **{name: "" if is_start else counts[name] for name in YOUNG_COLUMNS},
    }


def find_slim():
    """Find SLiM on the path, or beside the Python that is running this file."""
    slim = shutil.which("slim") or shutil.which("slim", path=str(Path(sys.executable).parent))
    if slim is None:
        sys.exit("SLiM was not found. Run: conda activate hare-coat-color")
    return slim


def save_table(rows, path):
    """Save a results table and return its number of rows. Names ending in .gz are compressed.

    The file only gets its real name once it is complete, so a stop never leaves half a table.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = 0
    with written_safely(path) as file:
        if path.suffix == ".gz":
            file.write(compressed_header())
            rows_file = gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0)
        else:
            file.write(header().encode())
            rows_file = nullcontext(file)
        with rows_file as binary:
            text = io.TextIOWrapper(binary, encoding="utf-8", newline="")
            try:
                writer = csv.DictWriter(text, COLUMNS, lineterminator="\n")
                for row in rows:
                    writer.writerow(row)
                    saved += 1
            finally:
                text.detach()  # writes out the last rows
    return saved


def header():
    """The first line of every results table."""
    return ",".join(COLUMNS) + "\n"


def compressed_header():
    """The header, compressed on its own so that join_tables() can leave it out."""
    return gzip.compress(header().encode(), mtime=0)


@contextmanager
def written_safely(path):
    """Open a file to write under a temporary name, and rename it once it is safely on disk."""
    partial = path.with_name(path.name + ".partial")
    try:
        with partial.open("wb") as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def join_tables(paths, output):
    """Join compressed tables into one, without unpacking them or loading them into memory."""
    with written_safely(output) as joined:
        joined.write(compressed_header())
        for path in paths:
            with path.open("rb") as table:
                # Skip the header, which is the first compressed part of every table.
                first_part = zlib.decompressobj(wbits=31)
                first_part.decompress(table.read(4096))  # far more than the header needs
                joined.write(first_part.unused_data)
                shutil.copyfileobj(table, joined)


def finished_run_path(settings, folder):
    """Where a finished run is kept.

    The name ends in a code made from everything that affects the result. If the settings, the
    rates or the model change, the code changes too, so an old run is never taken for a new one.
    """
    everything = [
        settings, [starting_conditions(settings, square) for square in settings["squares"]],
        ADULT_SURVIVAL, YOUNG_SURVIVAL, WINTER_WEEKS, SURVIVAL_TO_WEANING,
        MOST_REALISTIC_YOUNG_BORN, COLUMNS, MODEL,
        inspect.getsource(simulate), inspect.getsource(table_row),
        inspect.getsource(snow_of_each_year),
    ]
    code = hashlib.sha256(json.dumps(everything, sort_keys=True).encode()).hexdigest()[:12]
    setup = re.sub(r"[^A-Za-z0-9]+", "-", settings["name"])[:60]
    return folder / f"{setup}-run{settings['run']}-{code}.csv.gz"


def is_finished(settings, path):
    """Whether a run was saved and can still be read in full, with a row per square and year."""
    if not path.exists():
        return False
    years = settings["end_year"] - settings["start_year"] + 1
    try:
        with gzip.open(path, "rb") as table:
            complete = (table.readline() == header().encode()
                        and sum(1 for _ in table) == years * len(settings["squares"]))
    except (OSError, EOFError, zlib.error):
        complete = False
    if not complete:
        print(f"{path} is damaged, so this run will be done again")
    return complete


def memory_needed(settings):
    """Most memory one run should use, in bytes. High costs need more births, so more memory."""
    most_hares = 0
    for square in settings["squares"]:
        _, weaned_per_female = starting_conditions(settings, square)
        most_hares += settings["hares_per_square"] * (1 + weaned_per_female / 2)
    return 50e6 + BYTES_PER_HARE * most_hares


def runs_at_once(runs):
    """As many runs as fit in half of this computer's memory, with one core left free."""
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    fit = int(memory / 2 / max(memory_needed(settings) for settings in runs))
    return max(1, min(fit, os.cpu_count() - 1))


def run_set(runs, output, at_once):
    """Do every run that is not finished yet, then join them all into one table."""
    folder = output.with_name(output.name.removesuffix(".csv.gz") + "-runs")
    folder.mkdir(parents=True, exist_ok=True)
    # The lock ends with this program, however it stops.
    with (folder / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"Another command is already working on {folder}")
        for partial in folder.glob("*.partial"):
            partial.unlink()

        paths = [finished_run_path(settings, folder) for settings in runs]
        waiting = [(settings, path) for settings, path in zip(runs, paths) if not is_finished(settings, path)]
        print(f"{len(runs) - len(waiting)} of {len(runs)} runs are already finished")
        others = len(set(folder.glob("*.csv.gz")) - set(paths))
        if others:
            print(f"Left out {others} finished runs in {folder} that do not match these settings")

        if waiting:
            # A table from an earlier set would look like the result if this one stops early.
            output.unlink(missing_ok=True)
            do_runs(waiting, len(runs), at_once)
        join_tables(paths, output)
    print(f"Joined {len(runs)} runs in {output}")


def do_runs(waiting, total, at_once):
    """Do the waiting runs, several at a time. One failed run does not stop the others."""
    print(f"Running {min(at_once, len(waiting))} at a time", flush=True)
    started = time.monotonic()
    finished = total - len(waiting)
    failed = []
    with ThreadPoolExecutor(at_once) as pool:
        # Each thread only waits for its own SLiM process and then saves the table.
        futures = {pool.submit(lambda s, p: save_table(simulate(s), p), settings, path): settings
                   for settings, path in waiting}
        try:
            for future in as_completed(futures):
                settings = futures[future]
                label = f"{settings['name']}, run {settings['run']}"
                try:
                    future.result()
                except (subprocess.CalledProcessError, OSError) as error:
                    failed.append(label)
                    print(f"Failed: {label}: {error}", file=sys.stderr, flush=True)
                    continue
                finished += 1
                minutes = (time.monotonic() - started) / 60
                print(f"{finished} of {total} finished after {minutes:.1f} minutes: {label}",
                      flush=True)
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit("Stopped. Finished runs are kept: run the same command again to continue.")
    if failed:
        sys.exit(f"{len(failed)} of {total} runs failed, so no joined table was saved. "
                 "Finished runs are kept: run the same command again to retry the rest.")


def main():
    """Read the settings file and run one simulation or a whole set, saving the results table."""
    parser = argparse.ArgumentParser(description="Simulate hares and save a results table.")
    parser.add_argument("settings", type=Path, help="settings file, such as settings/one-square.toml")
    parser.add_argument("--output", type=Path, help="where to save the results table")
    parser.add_argument("--at-once", type=int, metavar="N",
                        help="for a set: how many runs to do at once, instead of what fits in memory")
    arguments = parser.parse_args()
    if arguments.at_once is not None and arguments.at_once < 1:
        parser.error("--at-once must be at least 1")

    settings = read_settings(arguments.settings)
    is_set = "setups" in settings
    if arguments.at_once is not None and not is_set:
        parser.error("--at-once only works with a set of runs")
    ending = ".csv.gz" if is_set else ".csv"
    output = arguments.output or PROJECT / "results" / f"{arguments.settings.stem}{ending}"

    if is_set:
        if not output.name.endswith(ending):
            parser.error(f"the table of a set is compressed, so --output must end in {ending}")
        runs = settings_of_each_run(settings, arguments.settings)
        for first_run in runs[::settings["repeats"]]:
            warn_about_births(first_run, f"Setup {first_run['name']}: ")
        run_set(runs, output, arguments.at_once or runs_at_once(runs))
    else:
        settings = with_brown_cost(settings)
        check_world(settings, arguments.settings)
        saved = save_table(simulate(settings), output)
        print(f"Saved {saved} rows to {output}")
        warn_about_births(settings)


def warn_about_births(settings, label=""):
    """Name the squares that need an unrealistic number of births, highest first."""
    squares = settings["squares"]
    born = {square["name"]: young_born_per_female(starting_conditions(settings, square)[1])
            for square in squares}
    unrealistic = sorted((name for name in born if born[name] > MOST_REALISTIC_YOUNG_BORN),
                         key=lambda name: -born[name])
    if not unrealistic:
        return
    names = ", ".join(f"{name} ({born[name]})" for name in unrealistic[:10])
    more = f" and {len(unrealistic) - 10} more" if len(unrealistic) > 10 else ""
    print(f"{label}Warning: {len(unrealistic)} of {len(squares)} squares need more than "
          f"{MOST_REALISTIC_YOUNG_BORN} young born per female per year, which is unrealistic: "
          f"{names}{more}.")
    if born[unrealistic[0]] == MOST_YOUNG_BORN:
        print(f"{MOST_YOUNG_BORN} is the most the model allows, "
              "and it is not enough for 14% growth.")


if __name__ == "__main__":
    main()
