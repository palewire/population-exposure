# Using population-exposure as an agent

This guide is for agents writing code that uses the package. For contributor
instructions, see `AGENTS.md`. For examples and details, see the
[documentation](https://palewi.re/docs/population-exposure/).

## Choose inputs

- Use `population_exposure.assign_population(footprint, population)`.
  Footprints can be GeoPandas shapes, raster paths, or two-dimensional xarray
  `DataArray` grids with a `spatial_ref` coordinate, with population counts
  from a raster path, `PopulationGrid`, or a `source-id:YYYY` choice. Plain
  tables are not footprints. To add population to a table of grid cells, merge
  it with `sum_population_to_grid()` output using `pandas.merge`.
- To split each region's people across the cells of a grid, such as a grid of
  weather data, use `assign_population_by_cell(footprint, population,
  grid=...)`. Do not cut the shapes with the grid yourself. `grid` is
  required: a cell size in degrees, such as `grid=0.25`, gives `longitude` and
  `latitude` labels that merge exactly with `sum_population_to_grid()` output
  for the same cell size and `longitude_range`; an xarray `DataArray`, such as
  one day of the weather data, uses its own cells and labels. It returns one
  row per region and cell, indexed by the region's own label. Each region is
  cut along the grid's cell edges, and each piece is counted the way
  `assign_population` counts a footprint. Each region's
  rows add up to its `assign_population` total, to within about one
  millionth. The docs' "People by continent and heat band" section has a
  worked example, with Natural Earth continents and a day of UTCI heat data.
- Use `populations.list()` to see sources and available years, and
  `populations.info("source-id:YYYY")` to check a particular choice. Record
  the source and year, and distinguish residential estimates from ambient
  average presence. Neither is a count of people at a particular event.
- Population rasters must contain counts per cell, not density. Check that
  the footprint and population cover the same area and use compatible
  coordinate systems.

## Handle gaps

- Missing data is not zero. For map shapes, check `population_data_fraction`
  and `population_data_complete` and the corresponding coverage fields. For
  rasters, check `population_data_fraction`, `population_data_complete`, and the coverage fields in
  `attrs["population_assignment"]`. Do not silently fill missing values with
  zero.
- Raster results are xarray datasets with `footprint` and `population` layers.
  Missing values are `NaN`. The result is complete when the call returns and
  does not depend on an open `PopulationGrid`.

## Download responsibly

- A registry selection can trigger a download. Check the source, size, and
  access requirements before requesting a large file.
- Before downloading LandScan for someone, ask them for their email address,
  primary use, and sector. Pass all three as `landscan_email`,
  `landscan_primary_use`, and `landscan_sector` to `populations.download()`;
  do not use or invent default answers on their behalf. Download explicitly
  before using the returned path in an assignment.
- Tests must not submit the LandScan form. Mock
  `population_exposure.populations._landscan._open_url`.
