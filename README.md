# Simulating Winter Coat Color in the Washington Cascades

Can brown winter coats become more common in snowshoe hares as snow seasons get shorter? This project simulates snowshoe hares in the Washington Cascades from 1950 to 2100.

The area is divided into squares about 10 km wide. Each square holds up to 500 hares, and every hare is white or brown in winter. Hares whose coats do not match the ground survive the winter less well. Each year hares are born and die, and some young move to a neighboring square. Past snow comes from the Copernicus ERA5-Land reconstruction. After 2026, three snow futures (no further loss, moderate loss, severe loss) are what-if scenarios, not forecasts: a check against recent hare records shows the model does not predict their colors better than assuming nothing has changed since 1950.

## Contents

| Path | Holds |
|---|---|
| `run.py`, `simulation/` | The simulation: `run.py` runs a settings file, and `simulation/hares.slim` is the [SLiM](https://messerlab.org/slim/) model |
| `settings/` | Settings for the small examples and the full area |
| `snow/` | Divides the area into squares and finds each square's past and future snow |
| `records/`, `labeling/` | Cleans the hare records, labels winter photos and checks the model against real hares |
| `analysis/` | Compares the results across snow futures, costs and movement |
| `map/` | The interactive map, a static page that replays saved results ([its README](map/README.md)) |
| `tests/` | Automated tests on small made-up worlds |
| `environment.yml` | The software environment |

## Install

You need [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html).

```bash
conda env create -f environment.yml
conda activate hare-coat-color
```

## Interactive map

**[Open the map](https://alxharris.github.io/Simulating-Winter-Coat-Color-in-the-Washington-Cascades/map/)**, or clone the repository and open `map/index.html` in a browser. Nothing to install. It replays saved results and does not simulate live.

## Tests

```bash
python -m pytest
```

Tests that need a download are skipped until it is in `data/`.

## Quick start

These need no downloads and take a few seconds.

```bash
python run.py settings/one-square.toml
python run.py settings/example-set.toml
```

The first runs one square and saves `results/one-square.csv`. The second runs 12 simulations on three squares and saves `results/example-set.csv.gz`.

## Full pipeline

First download these into `data/`, without unzipping:

| Download | Save as |
|---|---|
| [Mills et al. 2018 dataset](https://doi.org/10.5061/dryad.8m0p1) (2.4 GB) | `data/doi_10_5061_dryad_8m0p1__v20190104.zip` |
| [Natural Earth land map](https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip) (3 MB) | `data/natural-earth/ne_10m_land.zip` |
| [GBIF occurrence download](https://doi.org/10.15468/dl.j45pmh) | `data/0007380-261214114630708.zip` |

The snow download needs a free Copernicus account with a key in `~/.cdsapirc` ([instructions](https://cds.climate.copernicus.eu/how-to-api)).

Then run these from the project folder, in order.

```bash
# 1. Squares and snow
python snow/make_squares.py
python snow/download_snow.py
python snow/make_snowy_weeks.py
python snow/download_measurements.py
python snow/check_past_snow.py
python snow/make_snow_futures.py

# 2. Hare records and starting map
python records/clean_records.py
python records/starting_map.py
python simulation/make_real_area_settings.py
python labeling/download_photos.py
python records/extra_records.py
python records/draw_maps.py

# 3. Simulations (on a Mac, put "caffeinate -i" first to stay awake)
python run.py settings/real-area-to-today.toml
python run.py settings/snow-future-none.toml
python run.py settings/snow-future-moderate.toml
python run.py settings/snow-future-severe.toml
python simulation/join_snow_futures.py

# 4. Checks and analysis
python records/past_check.py
python records/past_check_metrics.py
python analysis/snow_loss.py
python analysis/cost_and_movement.py
python analysis/similar_snow.py
python analysis/claim_tests.py

# 5. Map data
python map/make_map_data.py results/snow-futures.csv.gz --today 2026 --default snow-moderate-cost-4-movement-on
```

Results are saved in `results/`. The simulations take a few hours, and a stopped run continues where it left off.

The photo labels used here are saved in `labeling/`. To label the photos yourself, run `python labeling/label_photos.py` (add `--extra` for the second set).

## Data sources

| Source | Terms |
|---|---|
| Mills et al. 2018, [Dryad](https://doi.org/10.5061/dryad.8m0p1) | CC0 |
| [Natural Earth](https://www.naturalearthdata.com/) | Public domain |
| [ERA5-Land](https://doi.org/10.24381/cds.68d2bb30), Copernicus Climate Change Service | CC BY 4.0 and the Copernicus licence |
| [GBIF occurrence download](https://doi.org/10.15468/dl.j45pmh) | CC0, CC BY or CC BY-NC, by record |
| iNaturalist photos, used for labeling only and not republished | Mostly CC BY-NC or all rights reserved |
| [Jones et al. 2018](https://doi.org/10.1126/science.aar5273) | Facts only |
| USDA NRCS snow surveys and NOAA GHCN-Daily | US government data |
| Mills et al. 2013, [snow loss by late century](https://doi.org/10.1073/pnas.1222724110) | Cited |
