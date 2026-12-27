# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- Refuse, with an error that explains both readings, a shape drawn with
  edges nearly or exactly 360 degrees long, such as a box from -179.9 to
  179.9, when `antimeridian="split"`. It used to be read as a sliver less than
  half a degree wide at the date line, giving a wrong population with no warning
  (#265). Outlines that cross the date line, such as Fiji and Russia, and
  ordinary boxes across it are not affected.

## [0.2.0] - 2026-12-22

No changes since 0.2.0rc1. This release makes `assign_population_by_cell`
and the other 0.2.0rc1 changes final.

## [0.2.0rc1] - 2026-12-22

### Added

- Add `assign_population_by_cell`, which breaks each map-shape footprint's
  population down by the cells of a longitude and latitude grid. The grid is
  required: `grid=0.25` uses the quarter-degree cells and labels of
  `sum_population_to_grid`, and `grid=` with an xarray `DataArray`, such as a
  day of weather data, uses that data's own cells and labels, including grids
  whose cell edges, not centers, sit on whole degrees. It returns one row per
  footprint and cell. Each footprint is cut along the grid's cell edges, and
  each piece is counted the way `assign_population` counts a footprint, so
  each footprint's rows add up to its `assign_population` total, to within
  about one millionth. Callers no longer
  need to cut regions with grid cells themselves, which left lines and points
  that had to be cleaned up (#258).

### Removed

- Drop the `population_data_complete` and `population_coverage_complete`
  columns from `assign_population`, `assign_population_by_cell` and
  `sum_population_to_grid` results, and the same two keys from raster
  results' `attrs["population_assignment"]`. They only repeated whether
  `population_data_fraction` or `population_coverage_fraction` equals 1. Check
  `population_data_fraction == 1` instead.

### Fixed

- Make the error for non-polygon footprint shapes give advice that works: lines
  and points have no area and can be dropped, so keep only the polygon parts,
  then dissolve. A bare `LineString` or `Point` now gets the same hint, and
  the advice no longer leaves a `GeometryCollection` behind.

### Security

- Downloads that sign in with a token, such as GPWv4 with an Earthdata token,
  now drop the token when a redirect moves to plain HTTP, even on the same
  website. Before, only a move to another website or port dropped it.

## [0.1.1] - 2026-12-21

### Added

- Publish the guide for AI coding agents that write code using the package
  as a documentation page, and point to it from the README.

### Changed

- Describe the package on PyPI as estimating how many people are in any
  given area, mark it as production-ready, and list its keywords, audience,
  subject, typing and changelog link.

## [0.1.0] - 2026-12-21

### Fixed

- Label clipped grid cells at the date line and poles by their midpoints
  when their nominal centers fall outside the cells.

- Restart interrupted population downloads when a publisher checksum is
  unavailable, so a retry cannot join bytes from different file revisions.

- Compare the cached July 22 UTCI grid with the notebook when rebuilding the
  documentation globe.

- Bound source reads when one shifted raster footprint cell spans many
  population cells.

- Report full coverage for projected vector footprints near the date line
  when partial coverage is allowed.

## [0.1.0rc3] - 2026-12-20

### Changed

- When a raster footprint reaches past the date line of a population raster
  that covers the whole globe, the coverage error now says so. It suggests
  renumbering a regional grid's longitudes, or using `sum_population_to_grid()`
  for a whole-globe grid, because the raster route does not wrap cells around
  the date line.
- With `allow_reprojection=True`, cut every converted side of a footprint into
  pieces no longer than one population cell, on top of the existing
  one-tenth-of-a-cell allowance. Long, gently curved sides, such as the
  north-south sides of a quarter-degree weather square in World Mollweide,
  used to be drawn as one straight line, which could add or drop hundreds of
  people in a dense place and made a shape and the pieces cut from it disagree.
  Sides are read as straight lines on a flat map of the source coordinates, so
  a side along a line of latitude stays on that line. Totals for shapes with
  long sides change slightly.
- `sum_population_to_grid()` now always returns the whole globe for its
  `cell_size` and `longitude_range`, so its result merges straight into a table
  of climate cells with `pandas.merge`. Places the source does
  not reach are `NaN` with a data fraction of 0, the same as no-data cells such
  as ocean. A cell with partial data keeps the sum of the pixels that have data,
  and real zeros stay zero.
- Rename the grid columns to `population_data_fraction` and
  `population_data_complete` (the second is new), matching the vector output.
  The result's `attrs` now hold `population_source` and `population_grid`.
- Rename the raster result's `attrs["population_assignment"]` keys to
  `population_coverage_fraction`, `population_coverage_complete`,
  `population_data_fraction` and `population_data_complete`.
- Limit the rounding allowance for complete population data to 0.001 of both
  a source pixel and the area being assessed. Small footprints with substantial
  gaps now report partial data support.
- Update the docs and the hottest-day notebook to merge the grid into a table of
  climate cells with `pandas.merge`, and to check that every row found a match.

### Fixed

- `assign_population()` no longer misses whole cells inside a vector footprint
  whose outline nearly touches itself, such as a corner left by merging shapes
  that sits on another side to within floating-point noise. exactextract
  marked such cells as outside (isciences/exactextract#200). Such shapes are
  now rounded to a grid a million times finer than a population cell, which
  removes the near-touch, before they are measured. Shapes that rounding would
  not change in structure are measured as drawn, so other totals do not change:
  all 21,209 National Weather Service zones on LandScan 2024 come out
  identical.

### Removed

- Remove table inputs from `assign_population()`, and with them the
  `cell_columns` option. The function now takes map shapes and rasters only, and
  a plain table raises a `TypeError` that points to the fix. To add population
  to a table of grid cells, merge it with the output of
  `sum_population_to_grid()` using `pandas.merge`, as the docs show.
- Remove `fill_value` from `sum_population_to_grid()`. Filling zeros merged
  "nobody lives here" with "we don't know".
- Drop support for Python 3.11. The package now needs Python 3.12 or newer,
  Rasterio 1.5.0 or newer, NumPy 2.0 or newer and pyproj 3.7 or newer. The GDAL inside Rasterio
  1.4.x could lose people at the last column of a large warp; every Rasterio
  1.5 release fixes it. See #155.
- Remove the made-up table example (`examples/basic.py`), the source list example
  (`examples/catalog.py`), the matching README quick start and the "Tabular heat
  exposure" docs section. They used invented numbers or
  only listed sources, which does not teach anything about real data. The README
  now leads with the Hurricane Helene example.

### Added

- Record SHA-256 fingerprints for external raster masks and other companion
  files used in population assignments.
- Include WorldPop 2020 in the offline release checks for world and U.S.
  population totals.
- Reject population bands labeled as density and xarray footprints with
  rotated or sheared transforms.
- `assign_population()` accepts a two-dimensional xarray `DataArray` as a raster
  footprint and returns the same `Dataset` a GeoTIFF of the same grid gives, so
  climate data no longer needs to be saved as a GeoTIFF first. The array needs a
  `spatial_ref` coordinate with its map system and evenly spaced, north-up cell
  centers. `NaN` or a `_FillValue` attribute marks no data. A raster result's
  `footprint` layer can be passed back in. A `Dataset`, extra dimensions such
  as time, and `footprint_band` raise clear errors. See #159. A new notebook, `notebooks/europe-heat-wave-xarray.ipynb`,
  counts people under a day of ERA5 heat this way.
- Warn before population shorthand starts a download, showing the source,
  year, estimated size, and cache location. Add optional logs for cache reuse,
  download start, retries, and completion, and lead the quick start with
  shorthand.
- Add a recipe to the docs for a table of grid squares: add the people in each
  square, then the people inside one outline, with made-up numbers a reader can
  check.
- Add a docs recipe for counting people under overlapping weather zones. It
  explains each option, how to round and treat unknown as zero, and why zone
  totals cannot be added up.
- Add tests built from real National Weather Service zones, and explain in the
  docs how to merge a GeometryCollection into one polygon shape before the
  call. The package refuses every GeometryCollection, and the error says how
  to fix it.
- Say in the docs that a conservation difference around `1e-10` is ordinary
  rounding, with the measured size on the LandScan 2024 file.
- Explain in the docs how to handle a shape drawn past 180 degrees, and why
  `antimeridian="split"` fixes a shape that jumps across the date line but not
  one whose longitudes keep counting past 180.
- Explain in the docs how a raster footprint on a world grid behaves at the date
  line, and point to `sum_population_to_grid` for grids centered on multiples of
  their cell size.
- Warn when a LandScan download fills in ORNL's form with the default email
  address, and ask for `landscan_email`, `landscan_primary_use` and
  `landscan_sector`. Saved files and registered files do not warn.
- Add release checks that count the world and the United States in catalog
  files with recorded totals through the package's own functions. `make release-check
  CACHE=<folder>` runs them against a cache of downloaded files (about 30
  minutes); they are skipped in ordinary test runs. The recorded totals, the
  Natural Earth US outline and `scripts/update_release_totals.py` live with the
  tests. Quick tests on the recorded totals run every time: each US total must
  be 3.5% to 6% of its world total, and sources must agree within 5% for the
  same year.
- Check every downloaded or registered LandScan, GHSL and GPW file against the
  SHA-256 fingerprint of the file the publisher released. The fingerprints
  live in the package, and `scripts/update_checksums.py` rebuilds the list
  from a cache of checked files. A file that does not match is refused and
  not saved.
- Retry downloads automatically when a connection drops, times out or a
  server is busy. A new `retries` option on `populations.download()` sets how
  many more times to try (default 3). Waits grow from 2 seconds to a minute,
  and a server's `Retry-After` answer is followed. Each try resumes where the
  last one stopped.
- Explain failed downloads. The error now names the server and the problem
  and lists what to try: running again later, checking for a firewall or
  proxy, and downloading by hand with `populations.register()`. A refused
  Earthdata login suggests making a new token.
- Download LandScan Global with `populations.download()`, like the other
  catalog sources. ORNL gives out LandScan through a short form, and the
  package fills it in. New `landscan_email`, `landscan_primary_use` and
  `landscan_sector` options let you send your own answers, and the new
  `populations.LandScanPrimaryUse` and `populations.LandScanSector` enums list
  the choices ORNL's form offers. Every answer is checked before anything is
  sent. By default the form gets the package maintainer's email address and
  "Other"; the docs ask people and coding agents to send the real user's own
  answers. The answers go only to ORNL and are not saved.
  `populations.register()` still accepts a copy you downloaded by hand.
- Add LandScan Global 2026, ORNL's newest release. ORNL skipped 2025, so
  asking for `landscan-global:2025` stops with an error that lists the
  supported years.
- Add `PopulationGrid`, for calling `assign_population` many times with the
  same population file. It opens the file and checks every cell once, then you
  pass it as `population` on every call. Before, an open Rasterio reader was
  checked cell by cell on every call (about 7 seconds on the LandScan world
  file), and each call also fingerprinted the file. A call with a grid and one
  shape takes about 3 milliseconds less than a call with a file path. The
  results and errors are the same. The docs now say that one call with many
  shapes is the fastest way of all.
- Add `sum_population_to_grid()`, which adds up a population raster onto a
  regular grid of larger cells, such as quarter-degree cells over the world, and
  returns a table with each cell's center, its population and the share of its
  area that has data. Cells can be centered on multiples of the cell size or
  have their edges on them. The cell that straddles the line at -180 and 180
  degrees can take the sliver from the other end of the raster. Cells with no
  data are `NaN` unless you ask for a fill value. The raster is read a few rows
  of cells at a time, and the function raises an error if any people are lost
  or added. It refuses a raster that is tilted (rotated or sheared), a raster
  whose units are not degrees, and a raster whose band has a scale or offset,
  because the totals would not mean what they seem to. Each cell's share of
  the raster is worked out in degrees on the flat map, not on the ground.

### Changed

- A raster footprint now gives back an xarray `Dataset` instead of a
  `RasterAssignment`. It holds a `footprint` layer and a population layer on
  the footprint grid, with `x` and `y` cell centers and the coordinate system
  in `spatial_ref`. No-data cells hold `NaN`. The whole result is worked out
  during the call, so the population is warped once instead of twice (the
  Ridgecrest example takes about half the time) and no file stays open, so a
  `PopulationGrid` or footprint reader can be closed right away.
  `RasterAssignment`, `read()` and `iter_blocks()` are removed. xarray is now
  a required dependency. See #153.
- `population_column` now names the population layer of a raster result. It
  used to be stored in `attrs` and did nothing else. It cannot be
  `"footprint"`, `"x"`, `"y"` or `"spatial_ref"`, the names the result
  already uses.
- Raster results now lay out `attrs` the same way as map-shape results: an
  `attrs["population_assignment"]` dictionary with `method`, the options used,
  the coverage and data-support facts and the conservation totals, plus
  `attrs["population_source"]`. The old flat keys such as
  `population_aligned_total` are now `attrs["population_assignment"]["aligned_total"]`.
- A rotated or sheared footprint raster is now refused, because its cells
  cannot be labeled with one `x` for each column and one `y` for each row. A
  64-bit whole-number footprint with a value above 2**53 is refused too,
  because it cannot be stored exactly as a decimal number.
- Stop accepting the path of a map-shape file as a footprint, and stop guessing
  how to open a file from its ending. Load the file yourself, for example with
  `geopandas.read_file`, and pass the GeoDataFrame. A footprint path must now be
  a GeoTIFF ending in `.tif` or `.tiff`, and any other ending stops with an
  error that says how to fix it.
- Add `longitude_range` to `sum_population_to_grid()`, with a new `LongitudeRange`
  choice: `STARTS_AT_MINUS_180` (the default, -180 to 179.75 for 0.25 degree cells,
  as in ECMWF open forecast data), `ENDS_AT_180` (-179.75 to 180) and
  `STARTS_AT_ZERO` (0 to 359.75, as in ERA5 from the Copernicus Climate Data
  Store). The grid has the same cells and people whichever you pick; only the
  longitude numbers change, so the table joins to climate data with an exact
  match (for cell sizes that are not exact in binary, such as 0.1, both tables
  must write each longitude the same way; the docs explain how). Rows now run from north to south and, within a row, from the smallest
  longitude to the largest.
- Remove the `centers_on_multiples` and `wrap_seam` options from
  `sum_population_to_grid()`. Cells are always centered on multiples of the cell
  size, and the column on the date line is always one column.
- Stop accepting an open Rasterio reader as `population`, for `assign_population`
  and `sum_population_to_grid`. It now raises a `TypeError` that says to pass the
  file's path or make a `pe.PopulationGrid`. The package could not tell whether the
  file behind a reader had been swapped, so it read every cell again on every
  call (about 6 seconds on a world file). `population` is now a catalog choice,
  the path to a GeoTIFF, or a `pe.PopulationGrid`. A footprint raster may still be
  an open reader. Closes #96.
- Stop with an error when `cell_columns` is used with anything but a table
  footprint, or `conservation_tolerance` with anything but a raster footprint.
  Both used to be ignored without a word, while `footprint_band` already raised
  an error. Every option that does not apply to the kind of footprint now
  raises the same kind of error.
- Rename the input from "hazard" to "footprint" everywhere. The first argument
  of `assign_population` is now `footprint` (it was `hazard`), and the band
  option is now `footprint_band` (it was `hazard_band`). The error and warning
  messages, the docs and the examples use the new word too. The old names are
  gone and there is no alias, so change `assign_population(hazard=...)` to
  `assign_population(footprint=...)` and `hazard_band=` to `footprint_band=`.
  The result keeps the same columns and `attrs` keys.
- With `allow_partial_coverage=True`, a map shape or footprint raster that sits
  entirely outside the population grid no longer stops with an error. A map
  shape gets `NaN` population, and a footprint raster gets no population values.
  Coverage is reported as `0.0` and not complete, and data support as `0.0` and
  not complete. Other rows in the same batch are worked out as usual. Without
  the option, such a footprint still raises `PartialCoverageError`, and the message
  now mentions the option.
- The docs now say that `allow_missing_population_data=True` already returns
  `NaN` only for the rows that have no values, and show how to round population
  to whole people with `.round()`. The library has no rounding option on
  purpose.
- Stop re-reading the whole population grid on every assignment. The check
  that every population value is real, not negative, and not all missing used
  to read every cell each time, which took about 7 seconds on a world-sized
  grid even for one small shape. The total is now reused when the answer
  cannot have changed: for downloaded catalog files, from the total saved in
  their verified receipt; for GeoTIFF files you supply, from a small record kept
  in memory and in a `validation` folder inside the library's cache folder. The
  record is keyed on the file's full path, size and modification time, so any
  change to the file triggers a full check, and a file that fails the check is
  never remembered as valid. In-memory and virtual rasters, rasters you open
  yourself and pass in, and GeoTIFFs with sidecar files such as a `.msk` mask are
  always checked in full. If the cache folder cannot be used, the check simply runs again. The
  SHA-256 fingerprint of a supplied file is remembered the same way. The
  fingerprint appears in the result's metadata. On a world-sized grid, a single-shape
  call went from about 7 seconds to about 12 milliseconds. The library now
  depends on `pydantic` (2.7 or newer), which checks the saved records and
  receipt totals.
- The library now requires affine 3.0 or newer. Older versions (such as 2.4.0,
  which Rasterio still allows) crashed with a `TypeError` when the library
  worked out a raster's corners.
- Accept Rasterio 1.5 and newer. The old upper limit (below 1.5) was removed,
  and the lock file now uses the latest release, Rasterio 1.5.2. The lowest
  supported version is still 1.4.4.

### Removed

- Remove the Chambers Hybrid population source (`chambers-hybrid`) and the
  `h5py` dependency it needed, until how its grid lines up with ERA5 is
  confirmed with the dataset's author. Its cells appear to be labeled by their
  top-left corner, not their center, despite the Zenodo description. See
  issue #106. The code is kept in a pull request that can be merged once that
  is settled.

### Fixed

- Decode CF scale and offset on xarray footprints before applying hazard
  thresholds. A lone integer scale uses floating-point arithmetic to avoid
  integer overflow and truncation.
- Reject explicit density labels with a leading year or product name, and
  density units such as people per 100 square meters.
- Check density labels on the whole GeoTIFF as well as on its band. A
  single-band file labeled "people per km²" at the file level used to pass as
  counts of people.
- Give a raster footprint whose grid is shifted from the population grid, or
  finer than it, exact per-cell counts. Each population cell is now split by
  the share of its width and height inside each footprint cell, instead of
  using GDAL's sum resampling, which could refuse a correct footprint or,
  rarely, put a few percent too many people in some cells. It is as fast as
  before. Grids that line up with the population grid, such as a quarter-degree
  climate grid over 30-arc-second population, are unchanged.
- Refuse an xarray footprint that still carries `missing_value` or `_Unsigned`
  in its attributes, with or without scale and offset. Those values were read
  as real hazard values, so a missing-data marker such as 32767 could count as
  extreme heat. Decode the array with `xarray.decode_cf` first.
- Population rasters in the catalog must now be single GeoTIFFs. Registering a
  file with a mask or other companion file beside it is refused, stale
  companion files are removed when a file is installed, and a cached file that
  GDAL reads together with other files is refused. Before, such a file could
  change the population without changing the checksum.
- Credit LandScan Global 2020, not WorldPop, for the state maps in the docs.
- Honor explicit population raster masks in vector, raster and global grid
  assignment. Count mask-valid cells even when their value equals the
  band's no-data value, and preserve missing cells as missing.
- Neighboring vector shapes that only share an edge are no longer refused as
  overlapping after `allow_reprojection=True` converts them. Before, two
  neighbors that drew their shared edge with different points, such as the
  Census state outlines, were bent differently by the conversion and left a
  sliver less than a metre wide, so the call failed unless `allow_overlaps=True`
  was passed. Each shape now takes the corners of neighbors whose edge runs
  along its own before conversion, so both sides of a shared edge are converted
  the same way and still meet exactly, and their totals add up to their union.
  A shape that only crosses another, or touches it at a point, is left as it
  was, and with `allow_overlaps=True` every shape is converted on its own as
  before. Overlaps are checked on the shapes as drawn and again after
  conversion. A shape or part that holds all of another, such as a duplicate,
  is always refused. Any other shared piece is forgiven only when it is thinner
  than rounding error, lies along both shapes' edges, and the two shapes
  touched before conversion, so real overlaps are still refused, including
  shapes that only land on the same place after conversion, such as longitudes 350 and -10. A shape with a vertex lying
  on a neighbor's slanted edge is also no longer refused because of rounding.
- When raster footprints use a different coordinate system, allocate counts
  by source-cell overlap. This fixes cell placement errors that could leave
  the overall total unchanged.
- Keep global grid cells fixed when source longitudes move by whole turns.
  Reject non-Greenwich rasters and grids that exceed the memory estimate.
- Apply GeoTIFF band scale and offset to raster footprint values while
  preserving no-data. Require population rasters to store counts directly.
- Stop a raster footprint with coarse cells from using huge amounts of memory
  while the population is moved onto it. A piece of the warp that would reach
  over more than 4,096 by 4,096 population cells is now cut smaller. On a
  footprint with cells 100 times wider than GHSL's 1 km cells, peak memory
  fell from about 24 GB to about 5 GB, and a quarter-degree world grid over
  LandScan fell from about 7.5 GB to 5 GB, with no loss of speed. exactextract
  now holds at most 1 million cells at a time in the coverage and map-shape
  steps, the same limit `sum_population_to_grid` already used. The docs
  explain `GDAL_CACHEMAX`. See #158.
- Explain how to fix mistyped years in population shorthand and how to supply
  an Earthdata token or choose your own LandScan form answers.
- List LandScan Global under its real license, CC BY 4.0. The catalog said it
  was under an ORNL end-user license that did not allow redistribution, but
  ORNL has published LandScan under CC BY 4.0 since 2022.
- Accept every LandScan Global year. The catalog expected the 2024 grid for all
  years, so older files failed the checks even when registered by hand.
  Releases for 2000 end at 86 degrees north, 2001 through 2012 end at 84
  degrees north, and the edges of later years differ by tiny rounding amounts.
- The raster path no longer loses people when the GDAL inside some Rasterio
  1.4.x builds mishandles one large warp. On a wide footprint
  grid it dropped part of the last source column of a destination column, for
  example 0.016% of the world's people on a 0.25 degree grid. Population is now
  moved onto the footprint grid by warping one small block at a time, so no single
  warp is large enough to trigger the problem. Results on Rasterio 1.5 are
  unchanged.
- A footprint that reaches the very edge of a world population grid is no longer
  refused. Real files stop a hair short of the world's edge (the LandScan file
  ends 1.4e-8 degrees short of 180 degrees east and 7e-10 degrees short of 90
  degrees south), and the old allowance, a share of area, was smaller than that
  gap. The allowance is now a distance: one ten-thousandth of the shorter side
  of a population cell. It applies the same way to vector footprints, raster
  footprints and the population data check. A footprint inside the allowance reports
  coverage of exactly 1 and complete. A footprint that reaches farther past the
  edge is still refused, or flagged when partial coverage is allowed.
- The coverage error no longer says "covered 100.0%" while refusing. It shows
  as many digits as needed and, for one feature, says how far the footprint
  reaches past each side of the grid.

## [0.1.0rc2] - 2026-09-01

### Added

- Add `antimeridian="split"` as an explicit vector-assignment opt-in that
  interprets wrapped geographic polygon boundaries as the shorter route,
  normalizes temporary assignment geometry to the population raster's longitude
  range, and leaves returned geometry unchanged. The default remains `"error"`.

## [0.1.0rc1] - 2026-08-31

### Changed

- Report missing and partial population support explicitly. Coverage, which
  asks whether the population grid reaches over the hazard, is now reported
  separately from data support, which asks whether the grid holds values there.
  Coverage is strict by default. Partial data support is allowed and reported
  in every result, because coastlines are made of it; only zero data support
  raises, and that can be allowed explicitly.
- Stop reporting a vector feature that sits entirely on no-data cells as `0.0`.
  It now raises the new `MissingPopulationDataError`, or returns `NaN` with
  `allow_missing_population_data=True`. No-data records the absence of an
  answer, not an empty place, so it is never turned into a count. Real
  zero-count cells are still returned as `0`.
- Add `population_data_fraction` and `population_data_complete` to every vector
  result, so a partly no-data feature says how much real data stood behind its
  total. Ordinary coastal work is unchanged and still allowed. Raster
  assignments report the same two facts about the hazard footprint, measured on
  the population raster's own cells rather than the sum-resampled output, which
  marks a cell valid when any part of it had a value. The data share is valid
  source-cell area in the population raster's coordinate plane, not physical
  Earth-surface area like `population_coverage_fraction`, and neither share is
  a population multiplier.
- Require a hazard raster to sit entirely inside the population raster by
  default. Cells beyond its edge were returned masked, which hid them rather
  than reporting them. `allow_partial_coverage` now applies to raster hazards
  as well as vector ones, and records the covered share.
- Add `population_coverage_fraction`, `population_coverage_complete`,
  `population_data_fraction`, `population_data_complete`,
  `population_partial_coverage_allowed`, and `population_missing_data_allowed`
  to `RasterAssignment.attrs`.
- Align `population_coverage_fraction` with `population_coverage_complete`. A
  fully covered feature now reports a share of exactly `1.0`, so the measured
  share and the completeness flag can no longer disagree.
- Describe the raster conservation check as a computational test of regridding
  arithmetic. It compares totals over available support and cannot establish
  completeness or uncertainty; the coverage and data-support facts do that.
- Require hazard and population inputs to share one coordinate system. A
  mismatch now raises `CrsMismatchError` and explains both the manual and the
  automatic route, instead of silently reprojecting.
- Require vector features to sit inside the population raster. A feature that
  reaches beyond its edge now raises `PartialCoverageError` instead of
  returning a total that quietly omits the missing area.
- Change `conservation_tolerance` to default to `None`, which resolves to
  `1e-6` on a shared coordinate system and `1e-3` when reprojection is used.
  Measured cross-system warping differences were between `6e-5` and `4e-4`.

### Fixed

- Derive Chambers Hybrid annual totals directly from its published NetCDF-4
  layout. The file stores 720 latitude rows and 14 age bands, which GDAL cannot
  read as the 721-row, 21-band raster previously assumed.
- Correct source licenses, citations, and caveats in the population catalog,
  including the GHS-POP R2023A European Commission reuse notice and the
  LandScan 2024 DOI citation.
- Reject same-CRS geographic polygon rings with unsplit edges crossing the
  antimeridian instead of calculating population for the long way around the
  world. Properly split and supported unwrapped-domain polygons remain valid.
- Raster hazards entirely outside the population raster now raise
  `PartialCoverageError`; overlapping no-data and zero-count areas remain
  valid.
- Report `population_coverage_fraction` as a share of physical Earth-surface
  area rather than planar area in the raster's coordinate system. It remains a
  coverage description, not a population multiplier.
- Document the conservative `1e-6` relative area bound for 0.1-degree
  geographic boundary splitting, and distinguish invalid-area and no-area
  failures from the half-Earth geodesic limitation.
- Split longitude-latitude boundary edges before calculating physical area, so
  ordinary wide features follow their intended straight raster boundaries.
- Limit only new vertices created while splitting long longitude-latitude edges,
  across the full geometry, without rejecting already detailed boundaries.
- Keep boundaries curved when reprojecting. Vector features and raster
  footprints now gain points along every edge until the moved boundary is
  within a tenth of one population cell of the true curve. Moving only the
  corners undercounted an ordinary 40-degree box by about 11 percent, and threw
  the raster conservation check off by about 2.5 percent.
- Correct LandScan Global 2024 grid validation to accept the published global
  43,200 by 21,600-cell raster.

### Added

- Add a CI check for the declared minimum runtime dependency versions. It uses
  uv's lowest-direct resolution on Python 3.11 while resolving transitive
  dependencies normally.
- Add `allow_reprojection=True` to opt in to automatic reprojection for vector
  and raster hazards, and `allow_partial_coverage=True` to opt in to partial
  vector results with `population_coverage_fraction` and
  `population_coverage_complete` columns.
- Add the public `CrsMismatchError` and `PartialCoverageError` exceptions, both
  subclasses of `ValueError`.
- Report `population_conservation_relative_difference` and
  `population_reprojected` on raster results, and `reprojected` and
  `partial_coverage_allowed` on vector results.
- Add an offline GPWv4 Revision 11 same-product cross-resolution consistency
  fixture that matches shuffled native cells and separately published
  one-degree totals from the same product.
- Add a maintainer-only, offline UNOSAT FL20221125COD real-data method
  comparison fixture and an explicit source-checked regeneration script.
- Add a single-page Sphinx documentation site, published at
  https://palewi.re/docs/population-exposure/.
- Add `assign_population()` for joining population values to tabular hazard rows
  by exact cell keys.
- Extend `assign_population()` to GeoDataFrames, common vector paths, GeoTIFFs,
  and Rasterio readers using coverage-aware vector sums and count-preserving
  raster alignment.
- Add a lazy, window-readable `RasterAssignment` result for paired hazard and
  aligned-population cells.
- Add a curated `populations` catalog with structural checks for explicit WorldPop,
  GHSL, GPWv4, Chambers, and LandScan source/year selections, safe downloads and
  registration, platform caching, offline use, receipts, and assignment attrs.
- Add validation, examples, plain-language documentation, property tests, and
  package build checks for population assignment.
- Add opt-in live provider download coverage outside pull-request CI, with
  monthly anonymous WorldPop and GHSL checks, manual GPW and Chambers options,
  and documented Earthdata and LandScan limits.
- Compare the manual authenticated GPW fine population-count raster against
  CIESIN's official one-degree count grid for the same catalog year.
- Base GPW parity tolerances on each official coarse float32 count's
  representable precision, while retaining low-value and aggregate checks.
- Add an opt-in USGS PAGER Ridgecrest conditional published-result
  reproduction using the exact public hazard grid and a caller-supplied
  licensed LandScan 2017 file.

### Fixed

- Correct the catalogued grid bounds and nodata values for the official
  WorldPop 1 km mosaics by selected year.

[Unreleased]: https://github.com/palewire/population-exposure/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/palewire/population-exposure/compare/v0.2.0rc1...v0.2.0
[0.2.0rc1]: https://github.com/palewire/population-exposure/compare/v0.1.1...v0.2.0rc1
[0.1.1]: https://github.com/palewire/population-exposure/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/palewire/population-exposure/compare/v0.1.0rc3...v0.1.0
[0.1.0rc3]: https://github.com/palewire/population-exposure/compare/v0.1.0rc2...v0.1.0rc3
[0.1.0rc2]: https://github.com/palewire/population-exposure/compare/v0.1.0rc1...v0.1.0rc2
[0.1.0rc1]: https://github.com/palewire/population-exposure/tree/v0.1.0rc1
