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

The rotating globe shows peak heat stress (UTCI) for each UTC day from
July 19 to 25, 2024. Column height represents estimated LandScan Global 2024
ambient population. Each column is placed on a half-degree cell with more than
10,000 people. Its color comes from the quarter-degree UTCI value at the same
center. The bars use the quarter-degree grid and divide each category's
population estimate by the total population in cells with both an estimate and
a valid peak UTCI for that UTC day.

Use a separate output directory to review the results before replacing the
published files. Two steps rebuild the data:

```sh
make run ARGS="--group notebooks python scripts/docs_globe_weather.py $DATA/utci-week"
make run ARGS="--group charts python -m scripts.docs_globe_columns $DATA/utci-week $DATA/globe/heat-columns.json"
```

- `docs_globe_weather.py` reads ARCO-ERA5 over the network and takes about three
  minutes a day. It uses the same method and wind limits as the hottest day
  notebook, and stops if its July 22 grid differs from the notebook's saved one.
  The daily grids are large, so they are not committed.
- `docs_globe_columns.py` writes `heat-columns.bin` (about 0.4 MB) and
  `heat-columns.json`. The binary file holds each column's position, people and
  daily heat category as plain numbers the browser reads directly. The JSON holds
  the bar numbers, calculated with the same checked pandas merge and UTCI
  cutoffs as the notebook. LandScan 2024 must already be in the package cache. The July 22
  shares match the notebook's table.
- `docs/globe/heat-columns.html` is the page itself, a MapLibre globe with a
  deck.gl layer. Sphinx copies the three files to the site root, and the home
  page shows the page in a frame.
