# Regenerating homepage maps

These scripts keep plotting code out of the examples in `docs/index.md`. They
write PNGs to the directory passed to `--output`; use a separate directory to
review the results before replacing the images in `docs/images`.

Inputs:

- The [2023 Census state boundaries, 1:20 million](https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip). A copy is in `scripts/data/`.
- [Natural Earth 1:110m coastlines](https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_coastline.zip). A copy is in `scripts/data/`.
- WorldPop Global 2020 1 km population counts: download with
  `population_exposure.populations.download("worldpop-global-1km:2020")`.
  This is a large file. No LandScan download is needed.
- For the heat map, the peak UTCI grid for July 22, 2024 saved in
  `notebooks/data/utci-2024-07-22.csv.gz`. The hottest day notebook reads the
  same file, so the map and the notebook use the same numbers.

With the files downloaded locally, set `DATA` to their folder (the Census and
Natural Earth files are in `scripts/data/`) and run:

```sh
make run ARGS="--group charts python scripts/docs_charts.py states --census $DATA/cb_2023_us_state_20m.zip --worldpop $DATA/ppp_2020_1km_Aggregated.tif --output $DATA/charts"
make run ARGS="--group charts python scripts/docs_charts.py flood --census $DATA/cb_2023_us_state_20m.zip --worldpop $DATA/ppp_2020_1km_Aggregated.tif --output $DATA/charts"
make run ARGS="--group charts python scripts/docs_charts.py grid --coast $DATA/ne_110m_coastline.zip --output $DATA/charts"
make run ARGS="--group charts python scripts/docs_charts.py population --coast $DATA/ne_110m_coastline.zip --worldpop $DATA/ppp_2020_1km_Aggregated.tif --output $DATA/charts"
make run ARGS="--group charts python scripts/docs_charts.py heat --coast $DATA/ne_110m_coastline.zip --worldpop $DATA/ppp_2020_1km_Aggregated.tif --output $DATA/charts"
```

The population and heat commands each sum the WorldPop raster to a quarter
degree. To avoid repeating that expensive step, save the result of
`sum_population_to_grid(..., cell_size=0.25)` as a CSV and pass it with
`--grid` instead of `--worldpop` to either command. Missing population data
remains missing, not zero. The flood is simulated; the heat map combines
ERA5-derived UTCI with WorldPop residential estimates, not the LandScan
population used in the notebook.

All maps share one style, defined at the top of `docs_charts.py`: the same
width (2560 pixels), the same orange palette and grey outlines as the
notebooks, and the same small legend. Text is sized to stay readable when a
phone shrinks the image, and `docs/index.md` shows each image at full width.

## Home page globe

The rotating globe at the top of the home page shows peak heat stress (UTCI) for
each day from July 19 to 25, 2024, with the share of the world's people in each
heat category as bars. Two steps rebuild its data:

```sh
make run ARGS="--group notebooks python scripts/docs_globe_weather.py $DATA/utci-week"
make run ARGS="--group charts python scripts/docs_globe.py $DATA/utci-week docs/globe/heat-globe.json"
```

The bands come from [isobands](https://palewi.re/docs/isobands/), which needs the
GDAL Python bindings. They are not in the lock file, so install them once into
the project environment, matching your system GDAL, and skip syncing when you
run the second step:

```sh
brew install gdal
uv pip install "GDAL==$(gdal-config --version)"
uv run --no-sync --group charts python scripts/docs_globe.py $DATA/utci-week docs/globe/heat-globe.json
```

`python -m isobands check` may warn that a newer GDAL than the tested ones is
installed. The bands still build. A later `make bootstrap` removes the bindings.

- `docs_globe_weather.py` reads ARCO-ERA5 over the network and takes about three
  minutes a day. It uses the same method and wind limits as the hottest day
  notebook, and stops if its July 22 grid differs from the notebook's saved one.
  The daily grids are large, so they are not committed.
- `docs_globe.py` shades each day into heat bands with isobands and counts the share of
  LandScan 2024 people in each category with the same `assign_population` call
  and cutoffs as the notebook. LandScan must already be in the package cache.
  The July 22 shares match the notebook's table.
- `docs/globe/heat-globe.html` is the page itself, a MapLibre globe that loads
  `heat-globe.json`. Sphinx copies both files to the site root, and the home page
  shows the page in a frame.
