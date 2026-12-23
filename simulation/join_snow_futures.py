"""Join the three snow futures' results into one table with a snow_future column.

    python simulation/join_snow_futures.py

Reads results/snow-future-<future>.csv.gz for each future and saves results/snow-futures.csv.gz.
The column is added here because adding it in run.py would change every run's file code.
"""

import gzip
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from run import written_safely  # noqa: E402
from snow_futures import FUTURES  # noqa: E402

COLUMN = "snow_future"
CHUNK = 1 << 22  # bytes read at a time


def join_snow_futures(tables, output):
    """Join {future: compressed table} into one compressed table and return its number of rows."""
    headers = {}
    for future, path in tables.items():
        with gzip.open(path, "rb") as table:
            headers[future] = table.readline()
    if len(set(headers.values())) != 1:
        sys.exit(f"The tables have different columns: {', '.join(map(str, tables.values()))}")

    rows = 0
    with written_safely(output) as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0, compresslevel=6) as joined:
            joined.write(f"{COLUMN},".encode() + next(iter(headers.values())))
            for future, path in tables.items():
                start = f"{future},".encode()
                with gzip.open(path, "rb") as table:
                    table.readline()
                    partial_row = b""
                    while chunk := table.read(CHUNK):
                        *lines, partial_row = (partial_row + chunk).split(b"\n")
                        joined.write(b"".join(start + line + b"\n" for line in lines))
                        rows += len(lines)
                    if partial_row:
                        sys.exit(f"{path} ends in the middle of a row")
    return rows


def main():
    results = PROJECT / "results"
    tables = {future: results / f"snow-future-{future}.csv.gz" for future in FUTURES}
    output = results / "snow-futures.csv.gz"
    rows = join_snow_futures(tables, output)
    print(f"Saved {rows:,} rows in {output}")


if __name__ == "__main__":
    main()
