# The interactive map

A static page that replays saved results. It does not simulate live.

**Open it:** double-click `index.html`. Nothing to install, no server needed. Every data file is a script, because browsers refuse to read plain JSON files from a double-clicked page.

**GitHub Pages:** all paths are relative, so the folder works under any address, such as `https://<user>.github.io/<repository>/map/`. Publish the repository root (Settings, Pages, deploy from the `main` branch, `/ (root)`). Nothing has been published.

## What is in `data/` right now

**The real results** from `results/snow-futures.csv.gz` (ticket 19): 18 setups, which are 3 snow futures x 3 mismatch costs x movement off or on, each the average of 20 runs, for 618 squares, 1950 to 2100. The sample results are gone. `manifest.js` says `"sample": false`, so the sample banner is hidden and the hare records are shown. The records are counts only (no places, no photos).

Rebuild from the project root (about 50 seconds; the table has about 34 million rows and is read in chunks):

```bash
python map/make_map_data.py results/snow-futures.csv.gz --today 2026 --default snow-moderate-cost-4-movement-on
```

A tiny sample can still be made with `--sample` (see `settings/example-set.toml`; set `end_year = 2100` to show today's mark). The page then says "sample" everywhere and hides the records.

**Setup names.** The table repeats each `settings` name in every snow future, so the converter makes the snow future part of the setup: `snow-severe-cost-4-movement-on`. A choice that always changes together with an earlier one (`brown_mismatch_cost` equals `mismatch_cost` in these runs) is not offered twice, because it would show combinations that were never run.

**Size.** The page needs `manifest.js` (5 kB), `squares.js` (7 kB), `records.js` (4 kB) and one setup file (498 kB, about 80 kB gzipped), plus `app.js`, `style.css` and `index.html`. The spread files (498 kB each) load only when a square is selected. All 38 data files together are about 18 MB.

## Putting the real results on the map

```bash
python map/make_map_data.py results/<joined table>.csv.gz --today 2026
```

It reads only the results table (and `results/map-records.csv` for the hare records) and replaces everything in `map/data/`.

| File | Holds | Loaded |
|---|---|---|
| `manifest.js` | title, sample or not, today's year, the choices and the list of setups | at once (about 2 kB) |
| `squares.js` | each square's name, row and column | at once (about 7 kB for 618 squares) |
| `records.js` | real hare records counted per square, source and color (`null` if `results/map-records.csv` is missing) | at once (about 10 kB) |
| `setup-<id>.js` | per square and year: mean brown share and mean hares | only when that setup is chosen |
| `spread-<id>.js` | per square and year: lowest and highest brown share across runs | when a square is selected (the shaded band in its chart) |

Why it stays quick at full size (618 squares, 1950 to 2100): the numbers are 16-bit whole numbers packed as base64, one file per setup, and only the first setup loads at first. Measured on the real results in the browser pane from a local server: the page was ready in 76 ms (fully loaded in 97 ms) with about 560 kB read before compression, and switching through all 18 setups, each loaded on first choice, took 2.8 seconds in all, nearly all of it the 150 ms pause my test script left between setups. Over the internet the first visit is about 100 kB once gzipped (80 kB for the setup file, 21 kB for the rest, measured with gzip), which GitHub Pages does by itself.

## Choices made

- **Today** is the `--today` year (default 2026, the last winter of the past snow data). Change it if the check against today uses another year.
- **Squares** are drawn by row and column, not by latitude and longitude, so no map library or coastline file is needed. Squares left out as mostly water are simply not drawn.
- **Colors** go from white to dark brown by brown share, so they also read in grayscale. The legend is built from the same color table as the map.
- **Brown share of the whole area** (the summary line) weights each square by its hares, so it is a share of hares, as in `GLOSSARY.md`, and not an average of percentages.
- **Squares that die out.** `run.py` leaves brown share blank when a square has no hares. Brown share is averaged over only the runs that still have hares there, and hares over all runs. A square that died out in every run is drawn gray, with the legend saying so. This was checked with a copy of the sample table where runs were emptied.
- Hare photos are not used anywhere.

## The choices come from the results

Nothing in the page names a setting. `make_map_data.py` looks for table columns that are the same within a setup but differ between setups, and writes them to `manifest.js` as `choices`. Each becomes a group of buttons. So the snow future (ticket 18), a lower cost for brown hares on snow (ticket 15b) or a 5% movement rate appear when they appear in the table, and the setup labels include them.

- `KNOWN_CHOICES` in the converter gives familiar choices a title and a plain explanation (the "What is this?" text). Any other column gets its name made readable and no explanation. Add a line there to give a new choice one.
- A column that varies inside a setup (a per-square value) is never a choice. Columns in `NOT_CHOICES` are skipped by name.
- A setting left blank for some setups shows as "Not set".
- If not every combination was run, choosing an option keeps it and changes the others as little as needed, and the page says what it changed.
- Tested in `tests/test_map_data.py`.

## Square view, records and explanations

- **Square view.** Click or tap a square, use the arrow keys on the map (Escape clears), or use the Square list. Two charts show brown share (with the lowest to highest run as a shaded band) and number of hares, 1950 to 2100, with today and the slider's year marked.
- **Records.** "Then" (before 1960) and "Now" (since 2000) can be switched on separately. A circle in a square's top-left corner is a then record and a diamond in its bottom-right is a now record: white, brown, split for both colors, dashed for color not known. Photos with no hare are counted in the square's list but not drawn. The records do not change with the year. Each layer is switched off, with a note, if its data is missing, so a layer that is not ready has a place waiting. Records are hidden on sample results, because the sample's squares are made up and their names (A1 to A3) match real squares.
- **Jones et al. hares** are drawn by their color like the others. They are one place in one square, and the maps from ticket 14 draw them in a neutral color, so change `markerKind` if you want them to match.
- **Explanations and limits** are written in `index.html` (sections "How to read this map" and "Limits"), linked from the top. Check them whenever the model changes.
