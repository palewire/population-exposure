# Reporting your results

## Reporting checklist

With each result, report:

- the population source or release, the population year, and whether it counts
  residents or ambient (daily average) population;
- the footprint date, and the threshold or rule you used to select the footprint;
- the method used to assign population (coverage-weighted extraction, raster sum
  resampling, or exact table-key match);
- whether you moved data between coordinate systems, and in which direction;
- any gaps in population support and how you handled them. Use the coverage and
  data-support facts the result carries. `population_coverage_fraction` and
  `population_coverage_complete` show how much of the footprint the grid reached
  over. `population_data_fraction` and `population_data_complete` show how much
  of it the grid had values for. Raster results keep these facts in
  `attrs["population_assignment"]` as `coverage_fraction`,
  `coverage_complete`, `data_fraction`, and `data_complete`. Name any option
  you turned on to allow gaps;
  and
- for rasters, the conservation difference, described as a check on the math of
  lining up the grids. It does not validate the source and is not a margin of
  error.
