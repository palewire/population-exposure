# Rasters and grids

## Raster footprint exposure

The [M 7.1 Ridgecrest earthquake](https://earthquake.usgs.gov/earthquakes/eventpage/ci38457511)
struck near Searles Valley, California, on July 6, 2019. The official USGS
ShakeMap archive for it includes a 10 MB Modified Mercalli Intensity (MMI) grid.
MMI rates how strong the shaking felt. The archive stores the grid in an ESRI
float raster format. So this example saves the MMI values as a GeoTIFF on the
WGS 84 grid (the standard latitude-longitude system used by GPS) before it adds
population. To match the 2019 quake year, it uses the **LandScan 2019 ambient
population**. "Ambient" means the average number of people present over a day,
not where they sleep. The result is the population that source and year assign
to the shaken cells. It is not a count of who was there at the moment of the
quake.

```python
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import rasterio

import population_exposure as pe

# Obtain the LandScan file first.
landscan_population = "landscan-2019.tif"

archive_url = (
    "https://earthquake.usgs.gov/product/shakemap/ci38457511/"
    "atlas/1594160054783/download/raster.zip"
)
archive_path = Path("ridgecrest-shakemap-raster.zip")
footprint_directory = Path("ridgecrest-shakemap")
urlretrieve(archive_url, archive_path)
with ZipFile(archive_path) as archive:
    archive.extract("mmi_mean.flt", footprint_directory)
    archive.extract("mmi_mean.hdr", footprint_directory)

with rasterio.open(footprint_directory / "mmi_mean.flt") as source:
    profile = source.profile | {"driver": "GTiff", "crs": "EPSG:4326"}
    with rasterio.open("ridgecrest-mmi.tif", "w", **profile) as destination:
        destination.write(source.read(1), 1)

exposed = pe.assign_population("ridgecrest-mmi.tif", landscan_population)
pager_vi_or_greater_population = float(
    exposed.population.where(exposed.footprint >= 5.5).sum(min_count=1)
)
print(
    "LandScan 2019 ambient population represented at MMI VI or greater: "
    f"{pager_vi_or_greater_population:,.1f}"
)
```

This is raster-to-raster work. The population counts are moved onto the same
grid as the MMI cells. The final sum counts only cells at MMI VI or stronger,
which is a value of 5.5 or higher. That cutoff follows the one used by PAGER,
the USGS system that estimates earthquake impact. This works differently from
the [map-shape method](index.md) (where each
polygon gets the population of the cells it covers) and from an exact table
match.

## Raster results

A raster footprint returns an [xarray](https://docs.xarray.dev/) `Dataset`:
the footprint with population added, on the same grid.

- `footprint` holds the values from the chosen footprint band.
- `population` holds the estimated people in each cell. The `population_column`
  option changes this name. It cannot be `footprint`, `x`, `y`, or `spatial_ref`.
- `x` and `y` give the map positions of the cell centers. `spatial_ref` stores
  the coordinate system and grid layout in a form that rioxarray and GDAL can read.
- `attrs["population_assignment"]` records how the population was assigned.
  `attrs["population_source"]` describes the source.

Missing values are `NaN`, not zero. Each layer has its own missing values: a
cell may have a population value even when its footprint value is missing.
xarray normally skips missing values when it sums. Use `min_count=1` to avoid
getting zero when the selection has no known population values. This also
returns `NaN` if no cells match the condition:

```python
exposed = pe.assign_population("ridgecrest-mmi.tif", "population-counts.tif")
strong = exposed.population.where(exposed.footprint >= 5.5).sum(min_count=1)
corner = exposed.isel(y=slice(0, 100), x=slice(0, 100))
```

The whole result is calculated before the call returns, so it remains usable
after input files are closed. Both layers are held in memory; large footprint
grids need substantial memory. The result uses about 14 bytes per cell, so a
10,000 by 10,000 grid needs about 1.4 GB. The footprint grid must have north at
the top: rotated or sheared grids are not accepted.

Moving population onto the grid needs additional memory. The package splits
work that covers more than about 16.8 million population cells into smaller
pieces. A single footprint cell is not split, even if it covers more than that.
Some coverage calculations also process at most one million cells at a time.

GDAL keeps recently read data in a cache, which defaults to 5% of the
computer's memory. To use less memory, set `GDAL_CACHEMAX` to a size in
megabytes before Python starts, for example `GDAL_CACHEMAX=256`.

You can save the result to Zarr with `exposed.to_zarr("result.zarr")` if Zarr
is installed. To save it to NetCDF, convert its dictionaries to text first:

```python
import json

saved = exposed.copy()
saved.attrs = {
    key: json.dumps(value, default=str) for key, value in exposed.attrs.items()
}
saved.to_netcdf("result.nc")
```

The package lines the population up with the footprint's coordinate system and grid
using coverage-weighted sum resampling. This adds up counts. It does not
estimate in-between values. The package then compares the total after lining up
with the population covered by the footprint. The footprint is the whole
outer edge of the footprint grid. It includes cells that are no-data, and it
includes cells a footprint threshold would leave out. It is not just the cells you
selected. The package raises an error when the difference is bigger than:

```text
conservation_tolerance * max(1, covered_population)
```

This check is about arithmetic. It asks whether moving the counts onto the new
grid created or lost people. It uses only the population that the two rasters
could provide in the first place. It cannot tell you whether the population
raster reached over the whole footprint, or whether it had values there. For that,
read `coverage_complete` and `data_complete` in
`attrs["population_assignment"]`. This difference is not a margin of error.

When two rasters already share a coordinate system, the package only has to move
counts to a new grid. That is simple arithmetic, so the allowed difference is
`1e-6`. Warping from one coordinate system to another is not exact. GDAL, the
mapping software the package relies on, assigns source cells to destination
cells only approximately. In our testing, the difference ran between about
`6e-5` and `4e-4`. So the allowed difference with `allow_reprojection=True` is
`1e-3`. That is still tight enough to catch the much bigger errors that come
from using the wrong footprint. Very coarse population grids, only a few hundred
cells across, can go over the limit. For those, raise `conservation_tolerance`
yourself. The error message tells you this.

`attrs["population_assignment"]` reports what happened:

| Key | Meaning |
| --- | --- |
| `method` | `raster_sum_resampling`. |
| `population_crs` | The coordinate system of the population raster. |
| `population_band` | The population band that was read, always `1`. |
| `footprint_band` | The footprint band that was read, starting at `1`. |
| `reprojected` | `True` when the population was reshaped from a different coordinate system. |
| `partial_coverage_allowed` | `True` when you chose to allow a footprint that reaches past the population raster. |
| `missing_population_data_allowed` | `True` when you chose to allow missing population data. |
| `source_total` | The total of the valid population counts in the source raster. |
| `covered_total` | The source population counted inside the footprint, using coverage-weighted allocation. |
| `aligned_total` | The population total after it was lined up with the footprint grid. |
| `conservation_relative_difference` | The difference between the covered and aligned totals, divided by the covered total or `1`, whichever is larger. It checks the math, not completeness or margin of error. |
| `conservation_tolerance` | The difference that was allowed. |
| `coverage_fraction` | The share of the footprint grid inside the population raster's outer edge, measured on the population raster's flat coordinate grid. |
| `coverage_complete` | `True` when the whole footprint grid sits inside that edge. |
| `data_fraction` | The share of the footprint's area with population values, measured on the population raster's flat coordinate grid. Missing data and area outside the raster count against it. It is not a share of the population. Gaps smaller than about a billionth (`1e-9`) of one population cell are treated as rounding. |
| `data_complete` | `True` when the population raster has values under the whole footprint, allowing for a very small rounding tolerance. |

The same two rules apply as for map-shape footprints. By default, the footprint raster
must sit entirely inside the population raster. Cells past its edge would come
back as `NaN`, the same as cells with no data, so the default stops instead:

```text
The footprint raster reaches outside the population raster. Only 50% of its
grid sits inside. ... By default, coverage must be complete, because cells
beyond the population raster would come back as NaN, the same as cells with
no data.
```

Use `allow_partial_coverage=True` to accept this and read the two coverage keys.
A footprint raster that is entirely outside the population raster is an error by
default, and the error lists the bounds of both. With
`allow_partial_coverage=True` it is not an error. The coverage fraction is `0.0`,
the data fraction is `0.0`, both "complete" keys are `False`, and every cell
comes back without a population value. If the population raster has no
values anywhere under the footprint grid, you get a `MissingPopulationDataError`,
unless you pass `allow_missing_population_data=True`.

Population outside the footprint is not part of the covered total, and
neither are population no-data cells. Cells that really record zero people come
back as `0`. Cells with no population data under them at all come back as `NaN`.
So a truly empty place and a place with no data stay apart.

Data support is measured on the population raster's own cells, not on the lined-up
output. Sum resampling adds up whatever values a footprint cell overlaps, and it
treats the rest as nothing. So an output cell that was only half covered by real
data can still look like an ordinary number. `data_fraction` in
`attrs["population_assignment"]` tells you when that happened. The usual cause
is a footprint grid that is coarser than the population grid.

Every valid population value must be a finite, non-negative **count per cell**.
Finite means not infinite and not `NaN`. Cells you have marked as no-data,
including with a `NaN` marker, are allowed. The package treats them as missing,
not as zero. Rasters marked as density (people per area) are rejected. The
package will not quietly treat them as counts.

When you give the package a file path, it opens and closes the file for each
step. A footprint can also be an open Rasterio reader. If you give it one, you
own that reader and the package never closes it. The result does not need the
reader after the call returns. A population
raster is never accepted as an open reader, only as a path, a catalog choice or
a `pe.PopulationGrid`, so the package always knows which file it is checking.

### Calling many times

Each call has a small fixed cost: about 12 milliseconds for one shape on the
LandScan world file, most of it spent on table handling, not on counting
people. One call with many shapes costs far less per shape (about 0.6
milliseconds each for 1,000 shapes). So the best way to process many shapes is
to put them in one table and make one call.

If your shapes arrive one at a time, make a `pe.PopulationGrid` once and pass
it as `population` every time. It opens the file and checks every cell one
time. A file path is checked once and remembered. The grid also saves a few
milliseconds on each call by not reopening the file. An open Rasterio reader is
not accepted as `population`: the package could not tell whether the file behind
it had been swapped, and would have to read every cell again on every call,
which takes seconds on a world file. Pass the reader's path instead.

```python
import population_exposure as pe

with pe.PopulationGrid("landscan-global-2024.tif") as grid:
    for footprint in footprints:
        exposed = pe.assign_population(footprint, grid)
```

Close the grid when you finish (the `with` block does it). Do not replace the
file while the grid is open. Every result is finished before the call returns,
so raster results remain usable after the grid closes. A grid takes a file path
or a catalog choice, not an open reader.

### World grids and the date line

The date line (180 degrees, where -180 and 180 are the same place) matters when
the footprint grid covers the whole world.

- **A grid whose outer edge matches the world's edge works as normal.** A world
  grid of 0.5 degree cells from -180 to 180 degrees gives exact totals, and
  nothing is split.
- **A grid whose cells are centered on multiples of the cell size sticks out
  past the edge.** Climate grids such as ERA5 are like this: the first column
  is centered on -180 degrees, so half of it lies west of the world. By
  default, the package stops with a `PartialCoverageError` that says how far
  the grid reaches past the edge.
- **With `allow_partial_coverage=True`, it runs, and it says what it left out.**
  The first column holds only the people on the raster's side of the edge. A
  grid that stops short of 180 degrees leaves out the people in the sliver
  after its last column. `coverage_fraction` in `attrs["population_assignment"]`
  records the share of the grid that sits inside the raster. The package does
  not fold the two ends of the date line into one column.

To add people to a grid that is centered on multiples of its cell size, use
`pe.sum_population_to_grid()` (see below). By default it folds the date line
into one cell, and the total does not change.

## Bring your own population raster

If you already have a good local dataset, use a one-band GeoTIFF of finite,
non-negative population counts. Write down its source or release, its reference
year, and whether it counts residents or ambient (daily average) population. For
map-shape footprints, pass the file path directly:

```python
import geopandas as gpd

import population_exposure as pe

footprint = gpd.read_file("flood-zones.geojson")
exposed = pe.assign_population(footprint, "population-counts.tif")
```

The result keeps your original shapes and coordinate system. When a population
cell crosses a polygon's boundary, the package counts only the share of the
cell that the polygon covers. So totals can include fractions of a person. Your
raster must use the same coordinate system as the footprint, and it must reach past
every polygon. If it does not, you get an error that explains how to fix it by
hand and which option to turn on instead. The raster's no-data marker matters
too. The package treats no-data as a missing answer, never as zero people.

(plot-the-grid-points)=

## Plot the grid points

This code creates the globe shown on the homepage. Coastlines come from
Natural Earth's public-domain 1:110m data.

```python
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np

longitude, latitude = np.meshgrid(
    np.radians(np.arange(-180, 180, 5)),
    np.radians(np.arange(-85, 90, 5)),
)
x = np.cos(latitude) * np.cos(longitude)
y = np.cos(latitude) * np.sin(longitude)
z = np.sin(latitude)

surface_lon, surface_lat = np.meshgrid(
    np.linspace(-np.pi, np.pi, 100),
    np.linspace(-np.pi / 2, np.pi / 2, 50),
)
fig, ax = plt.subplots(
    figsize=(5, 5), subplot_kw={"projection": "3d", "computed_zorder": False}
)
ax.plot_surface(
    np.cos(surface_lat) * np.cos(surface_lon),
    np.cos(surface_lat) * np.sin(surface_lon),
    np.sin(surface_lat),
    color="#f4f6f7",
    edgecolor="none",
    shade=False,
    zorder=1,
)

# Draw only the coastlines on the side facing the viewer.
coastlines = (
    gpd.read_file(
        "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_coastline.zip"
    )
    .geometry.explode(index_parts=False)
    .segmentize(1)
)
for coast in coastlines:
    coords = np.radians(np.asarray(coast.coords))
    coast_x = np.cos(coords[:, 1]) * np.cos(coords[:, 0])
    coast_y = np.cos(coords[:, 1]) * np.sin(coords[:, 0])
    coast_z = np.sin(coords[:, 1])
    front = coast_x * np.cos(np.radians(20)) + coast_z * np.sin(np.radians(20)) > 0
    ax.plot(
        np.where(front, coast_x, np.nan),
        np.where(front, coast_y, np.nan),
        np.where(front, coast_z, np.nan),
        color="#8ba4b5",
        linewidth=0.5,
        zorder=2,
    )

# Only draw the points on the side facing the viewer.
visible = x * np.cos(np.radians(20)) + z * np.sin(np.radians(20)) > 0
ax.scatter(
    x[visible],
    y[visible],
    z[visible],
    color="#175a96",
    s=2,
    linewidths=0,
    depthshade=False,
    zorder=3,
)
ax.set_proj_type("ortho")
ax.view_init(elev=20, azim=0)
ax.set_box_aspect((1, 1, 1), zoom=1.8)
ax.set_axis_off()
plt.savefig("grid-points.png", dpi=150, bbox_inches="tight", pad_inches=0)
```

## Plot the population globe

After running the quarter-degree population example on the homepage, this
code plots its `population` table. Coastlines come from Natural Earth. Gray
areas have no population data. Some abrupt changes follow country borders in
the source data, including in Egypt's Western Desert.

```python
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

cells = np.full((721, 1440), np.nan)
columns = (np.rint(population.longitude.to_numpy() * 4).astype(int) + 720) % 1440
rows = 360 - np.rint(population.latitude.to_numpy() * 4).astype(int)
cells[rows, columns] = population.population.to_numpy()

elevation = np.radians(20)
axis = (np.arange(1600) + 0.5) * 2 / 1600 - 1
u, v = np.meshgrid(axis, axis)
inside = u**2 + v**2 < 1
depth = np.sqrt(np.maximum(0, 1 - u**2 - v**2))
x = depth * np.cos(elevation) - v * np.sin(elevation)
y = u
z = depth * np.sin(elevation) + v * np.cos(elevation)
longitude = np.degrees(np.arctan2(y, x))
latitude = np.degrees(np.arcsin(np.clip(z, -1, 1)))
lon_index = (np.rint(longitude * 4).astype(int) + 720) % 1440
lat_index = 360 - np.rint(latitude * 4).astype(int)
people = cells[lat_index, lon_index]

cmap = LinearSegmentedColormap.from_list(
    "population", ["#ffeda0", "#fd8d3c", "#bd0026"]
)
norm = LogNorm(vmin=1, vmax=10_000_001, clip=True)
rgba = cmap(norm(np.nan_to_num(people, nan=0) + 1))
rgba[np.isnan(people)] = (244 / 255, 246 / 255, 247 / 255, 1)
rgba[~inside, 3] = 0

fig = plt.figure(figsize=(5.77, 6.25))
ax = fig.add_axes((0.04, 0.105, 0.92, 0.85))
ax.imshow(rgba, origin="lower", extent=(-1, 1, -1, 1), interpolation="nearest")
coastlines = (
    gpd.read_file(
        "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_coastline.zip"
    )
    .geometry.explode(index_parts=False)
    .segmentize(1)
)
for coast in coastlines:
    coords = np.radians(np.asarray(coast.coords))
    coast_x = np.cos(coords[:, 1]) * np.cos(coords[:, 0])
    coast_y = np.cos(coords[:, 1]) * np.sin(coords[:, 0])
    coast_z = np.sin(coords[:, 1])
    front = coast_x * np.cos(elevation) + coast_z * np.sin(elevation) > 0
    ax.plot(
        np.where(front, coast_y, np.nan),
        np.where(
            front, -coast_x * np.sin(elevation) + coast_z * np.cos(elevation), np.nan
        ),
        color="#8ba4b5",
        linewidth=0.5,
    )
ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
ax.set_axis_off()

color_ax = fig.add_axes((0.27, 0.065, 0.46, 0.015))
bar = fig.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax, orientation="horizontal"
)
bar.set_ticks([1, 101, 10_001, 1_000_001, 10_000_001])
bar.set_ticklabels(["0", "100", "10k", "1m", "10m+"])
bar.ax.tick_params(labelsize=8, length=2)
bar.set_label("Estimated people per cell", fontsize=9, labelpad=2)
plt.savefig("worldpop-quarter-degree.png", dpi=300, facecolor="white")
```

## Sum population onto a grid

A population raster often has much smaller cells than you want to map. For
example, the LandScan file has cells about one kilometer wide, and a map or a
model may want quarter-degree cells instead. `sum_population_to_grid()` adds up
the people in each larger cell. A small cell that straddles two larger cells is
split between them in proportion to how much of it each one covers, so the
grand total does not change. The shares are measured on the flat grid of
longitude and latitude degrees, not on the ground. Degree-wide cells are
smaller on the ground near the poles, so this is a share of the grid, not of
the physical surface area. Weighting by true ground area is not supported:
the raster must be in longitude and latitude degrees, and a raster in an
equal-area or other projected system is refused.

```python
import population_exposure as pe

cells = pe.sum_population_to_grid("landscan-global-2024.tif", cell_size=0.25)
cells.head()
```

The result has one row per cell, from north to south. Within a row, the cells
run from the smallest longitude to the largest:

- `longitude` and `latitude` are the center of the cell.
- `population` is the number of people in the cell.
- `data_fraction` is the share of the cell's area that has population data. It is measured over the part of the cell that lies inside the raster, so a cell at the edge, such as one centered on a pole, is not marked down for the part that sticks out past the edge.

Some things matter when you compare the result with another grid:

- The cells are centered on multiples of the cell size, so the 0.25 degree cell
  at longitude 0.0 and latitude 0.0 covers -0.125 to 0.125.
- On a world raster, the column of cells on the date line is one column. Half of
  it is past the raster's western edge, so that half is filled from the raster's
  eastern end, because 180 degrees east and 180 degrees west are the same line.
  A raster that runs once round the globe from some other starting longitude,
  such as 0 to 360 degrees, works the same way, with the column on Greenwich. Which numbers the columns get is the next section.
- Cells next to the poles are cut off at the raster, so they are shorter.
- A cell with no population data is `NaN`, never zero. Pass `fill_value=0.0` if
  you want zeros. Check `data_fraction` to find cells that are only partly
  covered by data.

### Choosing the longitude range

To join the grid to another table, the longitudes in both tables must be the
same numbers. Data providers do not agree on them, and the disagreement is
about the date line. The line at 180 degrees east is the same line as 180 degrees
west, so the column of cells on it can be called -180 or 180. Some data skips
negative numbers and counts east from 0 all the way round to 360.

`longitude_range` picks the range of numbers the longitudes run through. These
are the three choices, with 0.25 degree cells:

| Choice | First column | Last column | Date line column | New York (74 degrees west) |
| --- | --- | --- | --- | --- |
| `STARTS_AT_MINUS_180` (the default) | -180.0 | 179.75 | -180.0 | -74.0 |
| `ENDS_AT_180` | -179.75 | 180.0 | 180.0 | -74.0 |
| `STARTS_AT_ZERO` | 0.0 | 359.75 | 180.0 | 286.0 |

Greenwich is 0.0 in all three, and a place east of Greenwich, such as Tokyo at
139.75, has the same number in all three. The choices differ only for places
west of Greenwich and for the date line column. Each choice uses every number in
its range once, so the grid has the same cells whichever you pick, and no
people move. Only the numbers change.

To pick one, look at the smallest and largest longitude in the table you want to
join to:

```python
climate["longitude"].agg(["min", "max"])
```

| Smallest | Largest | Choice | Where you see it |
| --- | --- | --- | --- |
| -180.0 | 179.75 | `STARTS_AT_MINUS_180` | ECMWF open forecast data |
| -179.75 | 180.0 | `ENDS_AT_180` | ERA5 after its longitudes above 180 are lowered by 360, as ECMWF's own instructions describe |
| 0.0 | 359.75 | `STARTS_AT_ZERO` | ERA5 as downloaded from the Copernicus Climate Data Store |

With 1 degree cells the numbers are whole degrees instead: -180 to 179, then
-179 to 180, then 0 to 359.

### A note on decimal cell sizes

The join matches longitudes and latitudes exactly, so both tables need the very
same numbers. For a cell size of 0.25, they always are: 0.25 can be stored
exactly, and a longitude such as 285.75 is the same however it was written. For
a size like 0.1, a computer cannot store the numbers exactly, and the same place
can be written several ways. Take 285.9 degrees, the cell at 2,859 cells east of
0:

| How it was written | The number you get |
| --- | --- |
| 2859 cells times 0.1, or `np.arange(0, 360, 0.1)` | 285.90000000000003 |
| `np.linspace(0, 359.9, 3600)`, or typed in as 285.9 | 285.9 |
| Saved in a file as 32-bit numbers | 285.8999938964844 |

`sum_population_to_grid()` names every column as a whole number of cells times
the cell size, the first row of this table, which is what `np.arange` gives. If
your table was built another way, the join stops with an error that says how many
rows found no match. Rebuild the longitudes in your table the same way, for
example with `np.rint(longitude / 0.1) * 0.1`, before you join.

```python
import population_exposure as pe

cells = pe.sum_population_to_grid(
    "landscan-global-2024.tif",
    cell_size=0.25,
    longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
)
```

You can also pass the choice as text, such as `longitude_range="starts_at_zero"`.

If the numbers do not match, the join stops with an error, and it says how many
rows found no match. A table that runs from -180 to 179.75 joined to a grid
that runs from 0 to 359.75, for example, fails on every row west of Greenwich, which
is half of them.

The raster is read a few rows of cells at a time (`rows_per_chunk`), so a world
file never has to be loaded whole. The function raises an error if the people
in the grid do not match the people in the raster.

## Recipe: people in each square, and inside one outline

A common job is to start with a table of grid squares, add the people who live
in each square, and then add the people who live in each square *and* inside
one country's outline. The numbers below are made up so you can check every
step. The world has 1 degree cells with 10 people in each, so it holds
360 × 180 × 10 = 648,000 people. The squares are 2 degrees wide, and the
outline is a box from 76.5 to 70.5 degrees west and from 37.5 to 43.5 degrees
north, which holds 6 × 6 cells, or 360 people.

```python
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.transform import from_origin

import population_exposure as pe

# A made-up world of 1 degree cells with 10 people in every cell.
with rasterio.open(
    "toy-world.tif",
    "w",
    driver="GTiff",
    height=180,
    width=360,
    count=1,
    dtype="int32",
    crs="EPSG:4326",
    transform=from_origin(-180, 90, 1, 1),
    nodata=-1,
) as out:
    out.write(np.full((180, 360), 10, dtype="int32"), 1)

# Step 1. A table of 2 degree squares, like a climate table.
people = pe.sum_population_to_grid("toy-world.tif", cell_size=2.0)
squares = people[["longitude", "latitude"]].copy()
squares["heat_days"] = 12.0

# Step 2. Add the people in each square.
squares = pe.assign_population(squares, people)
print(f"{len(squares):,} squares, {squares['population'].sum():,.0f} people")

# Step 3. Add the people inside one outline.
outline = shapely.box(-76.5, 37.5, -70.5, 43.5)
half = 1.0
shapes = gpd.GeoDataFrame(
    squares[["longitude", "latitude"]],
    geometry=[
        shapely.box(lon - half, lat - half, lon + half, lat + half)
        for lon, lat in zip(squares["longitude"], squares["latitude"])
    ],
    crs="EPSG:4326",
)
pieces = shapes[shapes.intersects(outline)].clip(outline).explode(index_parts=False)
pieces = pieces[pieces.geom_type == "Polygon"]
pieces = pe.assign_population(pieces, "toy-world.tif")
inside = (
    pieces.groupby(["longitude", "latitude"])["population"]
    .sum()
    .rename("people_inside")
    .reset_index()
)
squares = squares.merge(
    inside, on=["longitude", "latitude"], how="left", validate="1:1"
)
squares["people_inside"] = squares["people_inside"].fillna(0.0)

# Step 4. Check the numbers.
print(f"People inside the outline: {squares['people_inside'].sum():,.0f}")
whole = squares[squares["people_inside"] == squares["population"]]
print(whole[whole["people_inside"] > 0].shape[0], "squares are wholly inside")
cut = squares[
    (squares["people_inside"] > 0) & (squares["people_inside"] < squares["population"])
]
print(len(cut), "squares are cut by the border")
```

It prints:

```text
16,380 squares, 648,000 people
People inside the outline: 360
4 squares are wholly inside
12 squares are cut by the border
```

What each step does, and what to check:

1. **The squares.** `sum_population_to_grid()` makes one row for each square
   in the world: 91 rows of latitude by 180 columns of longitude, or 16,380
   squares. Use its `longitude` and `latitude` as the table, or join the people
   to a table you already have.
2. **People in each square.** `assign_population()` matches squares by their
   center. The people in all squares add up to the raster's total, 648,000. If
   they do not, a square found the wrong match or none.
3. **People inside the outline.** A border square holds people on both sides
   of the line, so the square's total cannot tell you how many are inside. Cut
   each square at the outline, count the people in each piece, and add the
   pieces back up by square. Clipping can leave a line or a point where a square only touches the
   outline, even inside a shape that also has a polygon. The library only
   accepts shapes with area, so the recipe splits each result into its parts
   and keeps the polygons.
4. **Checks.** The people inside add up to 360, which is the 6 × 6 cells of the
   outline. A square wholly inside has the same number in both columns. A square
   the border cuts has fewer in `people_inside`. For example, the square centered
   at 76 degrees west and 44 degrees north has 40 people, and the part of it
   inside the outline has 7.5: 1.5 cells wide by 0.5 cells tall is 0.75 of a
   cell, or 7.5 people.

Three things to watch with a real world grid:

- **Squares near the date line.** The recipe is for outlines more than one
  square away from the date line. By default, the column of squares on the line
  is centered on -180, but the raster holds that column in two halves, one at
  each end. A box drawn around -180 reaches only the half at the western end, so
  an outline near 180 degrees east would find no people. Count such an outline
  as two pieces, one on each side of the line.
- **The longitude range.** The squares' shapes must use the same numbers as the
  raster and your outline, which run from -180 to 180. If you choose
  `longitude_range="starts_at_zero"`, the square at 76 degrees west is labeled
  284, and a box built from 284 reaches nowhere near the outline. Build the
  shapes from the default numbers, and keep your table's own `longitude` for
  the final merge. Pick the range that matches your table, as in "Choosing the
  longitude range" above.
- **The square's shape.** A square is its center plus or minus half its width.
  If your table gives only centers, build the shapes the way the recipe does, so
  the pieces line up with the squares.
