# Using population-exposure as an agent

This guide is for agents writing code that uses the package. For contributor
instructions, see `AGENTS.md`. For examples and details, see the
[documentation](https://palewi.re/docs/population-exposure/).

## Choose inputs

- Use `population_exposure.assign_population(footprint, population)`.
  Footprints can be pandas tables, GeoPandas shapes, or raster paths. Tables
  match a population table by exact keys; shapes and rasters use population
  counts from a raster path, `PopulationGrid`, or a `source-id:YYYY` choice.
- Use `populations.list()` to see sources and available years, and
  `populations.info("source-id:YYYY")` to check a particular choice. Record
  the source and year, and distinguish residential estimates from ambient
  average presence. Neither is a count of people at a particular event.
- Population rasters must contain counts per cell, not density. Check that
  the footprint and population cover the same area and use compatible
  coordinate systems.

## Handle gaps

- Missing data is not zero. Check `population_data_fraction` and
  `population_data_complete`, and, when partial coverage is allowed, the
  corresponding coverage fields. Do not silently fill missing values with zero.
- For raster results, `read()` returns masked footprint and population arrays;
  inspect `attrs` for coverage and data fields. Keep a `PopulationGrid` open
  until all raster results using it have been read.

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
