# Methods and limits

Population exposure is estimated by assigning counts from a population raster
to a footprint, such as a state boundary, a flood-depth grid or a table of
weather cells. The estimate describes the population dataset and its reference
year. WorldPop estimates where people usually live. LandScan Global estimates
where people typically spend time over a 24-hour day. Both are modeled
estimates. Neither measures who was present at the time of a flood or a
particular hour of heat stress.

(population-weighting)=
## How counts are allocated

For matching coordinate reference systems (CRSs), each footprint gets the
count from each source cell multiplied by the fraction of that cell it covers.
If a footprint covers a quarter of a cell with 100 people, the estimate is
25. This assumes population is spread uniformly within each source cell.
Fractions are measured in the plane of the source grid. On a longitude and
latitude grid, a degree of longitude spans a shorter distance toward the poles.
Overlap measured in degrees can therefore differ from the fraction of physical
surface area. A finer footprint grid spreads the source estimates across
smaller cells without adding information about where people are.

Use a single-band, unrotated population raster with counts per cell. The vector
and raster routes require matching CRSs by default. With
`allow_reprojection=True`, the vector route transforms the footprint into the
population CRS before weighting. The raster route warps population to the
footprint CRS and grid. With different CRSs, that warp can assign different
counts to individual cells than source-grid overlap weighting would, even when
the total passes the conservation check. Use a matching-CRS grid or equivalent
vector polygons when you need source-grid weights. See the high-latitude
example in [issue #193](https://github.com/palewire/population-exposure/issues/193).

`sum_population_to_grid()` requires a longitude and latitude raster with
coordinates in degrees. Global output cells are centered on multiples of
`cell_size`. The date line is one column, and cells at the poles are half
cells. To join a population table to weather data, use the same spacing, cell
centers, numeric precision and longitude range. Join on exact longitude and
latitude values with `validate="one_to_one"` and `indicator=True`. Check that
every weather cell matched before interpreting missing population values. See
the {ref}`checked merge example <checked-grid-merge>`.

The calculations use [exactextract for vector features](https://github.com/palewire/population-exposure/blob/main/src/population_exposure/vector.py),
[GDAL sum resampling for raster footprints](https://github.com/palewire/population-exposure/blob/main/src/population_exposure/_blocks.py)
and [overlap sums for the regular global grid](https://github.com/palewire/population-exposure/blob/main/src/population_exposure/grid_sum.py).
Independent checks include a [vector fixture with known fractional counts](https://github.com/palewire/population-exposure/blob/main/tests/test_vector.py),
[a raster comparison against independently calculated overlap areas](https://github.com/palewire/population-exposure/blob/main/tests/test_raster_cross_crs_cellwise.py)
and [whole-grid total and date line checks](https://github.com/palewire/population-exposure/blob/main/tests/test_grid.py).

## Coverage, valid data and tolerance

Coverage describes how much of a footprint lies within the population raster's
outer boundary. Valid-data support describes how much of the footprint
intersects source cells with usable population counts. No-data pixels and
places beyond the raster boundary both lack support. A valid zero count stays
zero. Partial support contributes only the counts available, so report gaps
alongside totals. Area fractions cannot tell you how many people may be
missing.

| Output | Coverage and support | Numerical checks |
| --- | --- | --- |
| Vector | Each feature has `population_data_fraction` and `population_data_complete`. With `allow_partial_coverage=True`, it also has `population_coverage_fraction` (approximate physical surface area) and `population_coverage_complete`. Data support is measured on the source grid. A wholly unsupported feature within the raster needs `allow_missing_population_data=True` to return `NaN`. A wholly outside feature returns `NaN` with partial coverage allowed. | Tiny coordinate differences at raster edges are tolerated. The library checks for positive-area overlaps by default. It does not compare the sum of arbitrary features to the source raster total. |
| Raster or xarray | The Dataset's `attrs["population_assignment"]` reports coverage and data support for the whole footprint grid, measured on the source grid. Unsupported output cells have `NaN` population. A grid that overlaps the source but has no data needs `allow_missing_population_data=True`. | The result records the covered source total, aligned total and their difference as a fraction of the covered total (with a minimum divisor of 1). The default limit is one part per million (`1e-6`), or one part per thousand (`1e-3`) for reprojection. |
| Regular grid table | The table covers the globe by design. Each cell's `population_data_fraction` counts area outside the source as unsupported. Cells with no valid source values have `NaN` population. | `population_data_complete` allows for rounding at pixel edges, within 0.001 of a source pixel's area. The whole-grid sum is compared with the source total using a tolerance of `1e-6` times the absolute source total (or 1 if the total is smaller). |

The raster and regular-grid conservation checks compare totals before and after
allocation. They measure numerical agreement of those totals. They cannot
measure the accuracy of the underlying population estimate, reveal how many
people live in areas without data or guarantee counts in individual cells.

When combining overlapping shapes, dissolve them into their union before
assignment to estimate the population inside any of them. Passing
`allow_overlaps=True` produces independent feature estimates that can count
the same area several times if added together.

For a raster with flood depths in inches, select the cells with known depths
above six inches. Keep unknown population as missing and report the number of
selected cells without an estimate:

```python
deep = exposed.footprint > 6
known_total = exposed.population.where(deep).to_series().sum(min_count=1)
unknown_population_cells = int((deep & exposed.population.isnull()).sum().item())
unknown_depth_cells = int(exposed.footprint.isnull().sum().item())
```

`min_count=1` leaves the sum missing when no selected cell has a population
estimate. If any depth is unknown or any selected cell lacks a population
estimate, report the sum as the estimate supported by the available data.

## Reproducing the public examples

| Example | Population input | Footprint or weather input |
| --- | --- | --- |
| Contiguous U.S. states | WorldPop Global 2020, 1 km residential counts | 2023 U.S. Census Bureau boundaries at 1:20 million |
| Louisiana flood | WorldPop Global 2020, 1 km residential counts | Simulated flood depths in inches generated by the chart script |
| Quarter-degree population map | WorldPop Global 2020, 1 km residential counts | Regular quarter-degree grid |
| July 22 heat table and map | WorldPop Global 2020, 1 km residential counts | July 22, 2024 peak UTCI calculated from hourly ERA5 and saved as a CSV with the notebook |
| Rotating heat globe | LandScan Global 2024 ambient counts | Hourly ARCO-ERA5, July 19–25, 2024, reduced to a peak for each UTC day and each weather cell |
| Hottest day notebook | LandScan Global 2024 ambient counts | The same July 22, 2024 peak UTCI CSV used by the heat map |

The weather reductions use 00:00–23:00 UTC at each cell. The local date and
time of the peak vary by location. The globe uses the UTCI at the center of
each displayed half-degree population cell. Its bars use the quarter-degree
grid and include population only where both a valid population estimate and a
heat category are available.

Use the repository revision that corresponds to the examples and install from
its `uv.lock` with Python 3.12 or newer. The lock file pins the plotting and
weather dependencies. The local workflow uses the `charts` group for maps and
the `notebooks` group for UTCI. Use the exact population product and year from
the table, and record the package revision, Rasterio and GDAL versions, selected
inputs and options when reporting an estimate. The [rebuild instructions](https://github.com/palewire/population-exposure/blob/main/scripts/README.md)
list the file names and commands. The {ref}`data credits <data-credits>`
identify the providers and licenses.
