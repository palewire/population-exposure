# Regenerating homepage maps

These scripts keep plotting code out of the examples in `docs/index.md`. They
write PNGs to the directory passed to `--output`; use a separate directory to
review the results before replacing the images in `docs/images`.

Inputs:

- The [2023 Census state boundaries, 1:20 million](https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip). A copy is in `scripts/data/`.
- [Natural Earth 1:110m coastlines](https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_coastline.zip). A copy is in `scripts/data/`.
- WorldPop Global 2020 1 km population counts: download with
  `population_exposure.populations.download("worldpop-global-1km:2020")`.
  This is a large file.
- LandScan Global 2020, for the state map: download with
  `population_exposure.populations.download("landscan-global:2020", ...)`,
  passing your own `landscan_email`, `landscan_primary_use` and
  `landscan_sector` for ORNL's form.
- For the heat map, the peak UTCI grid for July 22, 2024 saved in
  `notebooks/data/utci-2024-07-22.csv.gz`. The hottest day notebook reads the
  same file, so the map and the notebook use the same numbers.

With the files downloaded locally, set `DATA` to their folder (the Census and
Natural Earth files are in `scripts/data/`) and run:

```sh
make run ARGS="--group charts python scripts/docs_charts.py states --census $DATA/cb_2023_us_state_20m.zip --landscan $DATA/landscan-global-2020.tif --output $DATA/charts"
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

## How the examples count people

The state example uses LandScan Global 2020. The Louisiana flood and July 22
heat examples use WorldPop Global 2020 residential estimates. The rotating globe
and the hottest-day notebook use LandScan Global 2024. LandScan's ambient
estimates describe average presence over a 24-hour day. Each estimate describes the population product and its reference
year. The hour of peak UTCI varies by location. See the [data credits](https://palewi.re/docs/population-exposure/api.html#data-credits).

For matching coordinate systems, the calculation allocates each source cell's
count by its fraction covered. Covering a quarter of a cell with 100 people
therefore assigns 25 people. This assumes people are distributed uniformly in
the source cell. Fractions are measured in the source coordinate plane. In
longitude and latitude, one degree of longitude covers a shorter distance at
higher latitudes. A finer output grid adds no new population information.
If raster reprojection is needed, GDAL resampling can shift counts between
cells even when the total agrees. Use matching grids or equivalent vector
polygons when the source-grid weights matter. [Reprojection example](https://github.com/palewire/population-exposure/issues/193)

Coverage describes how much of the footprint falls inside the source raster's
bounds. Data support measures the part with usable source counts. Vector results
report data support by feature, grid tables by cell, and raster results for the
whole grid in `attrs["population_assignment"]`. Keep unknown counts as
`NaN`. When selecting cells by hazard value, report the missing cells alongside
the total and use `.sum(min_count=1)` to preserve an unknown total when every
selected cell lacks a count. Dissolve overlapping polygons before totaling
population inside their combined area.

Join weather and population tables using matching cell sizes, centers and
longitude ranges. Use a checked one-to-one merge and verify every weather row
matched. Each UTCI cutoff starts the hotter category. Report the share using
the population in cells with both a count and a heat category.

Use the repository revision for the examples and install from its lock file.
Record the package revision, Rasterio and GDAL versions, input files and options.
Save the result's `attrs["population_source"]` with the estimate. `local_sha256`
identifies the main population GeoTIFF, and `companion_files` records a SHA-256
fingerprint for any file used alongside it, such as an external mask.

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
