# Regenerating homepage maps

These scripts keep plotting code out of the examples in `docs/index.md`. They
write PNGs to the directory passed to `--output`; use a separate directory to
review the results before replacing the images in `docs/images`.

Inputs:

- The [2023 Census state boundaries, 1:20 million](https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip).
- The [PublicaMundi state GeoJSON](https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json), used only to mask the fictional Louisiana flood.
- [Natural Earth 1:110m coastlines](https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_coastline.zip).
- WorldPop Global 2020 1 km population counts: download with
  `population_exposure.populations.download("worldpop-global-1km:2020")`.
  This is a large file. No LandScan download is needed.
- For the heat map, peak UTCI on July 22, 2024, calculated from
  [ARCO-ERA5](https://github.com/google-research/arco-era5) with the same
  method and wind limits as `notebooks/hottest-day-heat-stress.py`. This
  reads 24 hours of nine global fields over the network and can take time.

With the files downloaded locally, set `DATA` to their folder and run:

```sh
make run ARGS="--group charts python scripts/docs_charts.py states --census $DATA/cb_2023_us_state_20m.zip --worldpop $DATA/ppp_2020_1km_Aggregated.tif --output $DATA/charts"
make run ARGS="--group charts python scripts/docs_charts.py flood --census $DATA/cb_2023_us_state_20m.zip --mask $DATA/us-states.json --worldpop $DATA/ppp_2020_1km_Aggregated.tif --output $DATA/charts"
make run ARGS="--group charts python scripts/docs_charts.py grid --coast $DATA/ne_110m_coastline.zip --output $DATA/charts"
make run ARGS="--group charts python scripts/docs_charts.py population --coast $DATA/ne_110m_coastline.zip --worldpop $DATA/ppp_2020_1km_Aggregated.tif --output $DATA/charts"
make run ARGS="--group notebooks python scripts/docs_chart_utci.py $DATA/utci-2024-07-22.csv.gz"
make run ARGS="--group charts python scripts/docs_charts.py heat --coast $DATA/ne_110m_coastline.zip --worldpop $DATA/ppp_2020_1km_Aggregated.tif --utci $DATA/utci-2024-07-22.csv.gz --output $DATA/charts"
```

The population and heat commands each sum the WorldPop raster to a quarter
degree. To avoid repeating that expensive step, save the result of
`sum_population_to_grid(..., cell_size=0.25)` as a CSV and pass it with
`--grid` instead of `--worldpop` to either command. Missing population data
remains missing, not zero. The flood is simulated; the heat map combines
ERA5-derived UTCI with WorldPop residential estimates, not the LandScan
population used in the notebook.
