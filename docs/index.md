# population-exposure

Estimate how many people are in any given area

## What it does

This open-source Python library calculates the population of vector shapes, raster bands and gridded cells using established scientific techniques.

```{raw} html
<style>
  /* Where the bars stack under the globe, fit the frame to a round globe plus
     the bars, so there is no empty band above it. */
  .globe-frame { height: 780px; width: 100%; }
  @media (max-width: 900px) {
    .globe-frame { height: min(780px, calc(100vw + 200px)); }
  }
</style>
<div class="globe-frame">
  <iframe
    src="heat-columns.html"
    title="A rotating globe of columns showing where people live, colored by peak heat stress each day from July 19 to 25, 2024, with the share of people at each level"
    loading="lazy"
    style="width: 100%; height: 100%; border: 0; display: block;"
  ></iframe>
</div>
```

## Installation

The population-exposure library requires Python 3.12 or above. You can install
it directly from the [Python Package Index](https://pypi.org/project/population-exposure/):

```console
pip install population-exposure
```

## Quick start

```python
import geopandas as gpd

import population_exposure as pe

# Open a dataframe with a geometry column.
footprints = gpd.read_file("footprints.geojson")

# Add population estimates from a supported dataset.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")

# Format and show the results
exposed.set_index("name")[["population"]]
```

| name | population |
| --- | ---: |
| A | 1234.0 |
| B | 5678.0 |

## Population data sources

The library provides data from the sources below for a variety of years. Use
the source shorthand and a year to select a dataset. The first use may require
a large download. Some sources require a key or token to access.

```python
# Add population estimates using the shorthand.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")
```

The complete list of supported sources:

| Name | Slug | Years | Source |
| --- | --- | --- | --- |
| [WorldPop Global](https://hub.worldpop.org/geodata/listing?id=64) | `worldpop-global-1km` | 2000-2020, yearly | WorldPop and CIESIN |
| [GHS-POP](https://data.jrc.ec.europa.eu/dataset/2ff68a52-5b5b-4a22-8f40-c41da8332cfe) | `ghsl-r2023a-mollweide-1km` | 1975-2020, every five years | European Commission Joint Research Centre |
| [Gridded Population of the World](https://sedac.ciesin.columbia.edu/data/set/gpw-v4-population-count-rev11) | `gpwv4-r11-count` | 2000, 2005, 2010, 2015, 2020 | CIESIN, Columbia University and NASA SEDAC |
| [LandScan Global](https://landscan.ornl.gov/) | `landscan-global` | 2000-2024, yearly; 2026 | Oak Ridge National Laboratory |

You can use your own population data by passing a population-count GeoTIFF
path to `assign_population()`.

```python
# Add population estimates from a local file.
exposed = pe.assign_population(footprints, "/path/to/your/population.tif")
```

## Vector geometry footprints

The assignment function accepts [vector maps](https://datacarpentry.github.io/organization-geospatial/02-intro-vector-data.html) as [GeoPandas DataFrames](https://geopandas.org/en/stable/docs/reference/api/geopandas.GeoDataFrame.html#geopandas.GeoDataFrame) with a geometry column.

```python
# This example uses a local file of boundaries for the 48 contiguous US states.
footprints = gpd.read_file("states.geojson")
```

That starts as a set of polygons that we will mesh against the population data layer.

```{image} images/us-states-outline.png
:alt: Outlines of the 48 contiguous US states.
:width: 100%
```

That's passed into the assignment function with the slug for one of our population sources.

```python
# Here we add 2020 population estimates from LandScan.
exposed = pe.assign_population(footprints, "landscan-global:2020")
```

That returns a DataFrame with a population column estimating each polygon.

| NAME | population |
| --- | ---: |
| Alabama | 4,876,282 |
| Arizona | 7,262,793 |

You can then plot it using the classic [choropleth](https://en.wikipedia.org/wiki/Choropleth_map) technique.

```{image} images/us-states-population.png
:alt: LandScan 2020 population estimates for the 48 contiguous U.S. states.
:width: 100%
```

## Raster footprints

### From a GeoTIFF

The assignment function accepts [raster](https://desktop.arcgis.com/en/arcmap/latest/manage-data/raster-and-images/what-is-raster-data.htm) footprints with bands of quantitative data as GeoTIFF files.

```python
# You provide the path to the file
footprints = "louisiana-flood-depth.tif"
```

This simulated example shows fictional flood depths in Louisiana.

```{image} images/louisiana-flood-depth.png
:alt: Simulated flood depths across Louisiana, with a scale in inches.
:width: 100%
```

Then assign population as you would with another footprint

```python
# We're using the WorldPop 2020 data here again
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")
```

When you submit a raster, `assign_population()` returns an xarray Dataset with the footprint
value and population estimate for each cell.

| y | x | footprint | population |
| ---: | ---: | ---: | ---: |
| 30.514031 | -90.042212 | 6.033700 | 61.284262 |
| 30.514031 | -90.032134 | 6.077549 | 62.530259 |
| 30.514031 | -90.022056 | 6.117492 | 56.438269 |
| 30.514031 | -90.011978 | 6.153363 | 42.858398 |
| 30.514031 | -90.001901 | 6.184999 | 31.883557 |

You can then inspect and filter the Dataset like any other.

```python
# Here we filter to areas with more than six inches of flooding
affected = exposed.population.where(exposed.footprint > 6)
```

```{image} images/louisiana-population.png
:alt: WorldPop 2020 population estimates for Louisiana, with those in the simulated flood area in orange.
:width: 100%
```

### From xarray

Some raster datasets, like climate and weather data, often arrive as an xarray `DataArray`, for example
from a NetCDF or GRIB file. You can pass these layers straight in, with no need to save a GeoTIFF first.

```python
import xarray as xr
from rasterio.crs import CRS

# Read one layer from your file, here we reduce the daily high from an hourly file
# The array must have exactly two dimensions, named `y` and `x`, `latitude` and `longitude`, or `lat` and `lon`.
footprints = xr.open_dataset("heat.nc")["utci"].sel(time="2024-07-22").max("time")

# Say which map system the coordinates use. The package never guesses it.
footprints = footprints.assign_coords(
    spatial_ref=xr.DataArray(0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()})
)

# Estimate the population like any other footprint
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")
```

Some global grids run from 0 to 360 degrees of longitude, while population rasters run from -180 to 180.
Passed straight in, such a grid hangs half off the population raster and is refused unless you allow partial
coverage. For a regional slice, renumber the longitudes first:

```python
footprints = footprints.assign_coords(
    longitude=(footprints.longitude + 180) % 360 - 180
)
footprints = footprints.sortby("longitude")
```

The raster route does not wrap cells around the date line, so the edge
columns of a whole-globe grid hang off the population raster. For a whole-globe
grid, use `sum_population_to_grid()` with
`longitude_range=pe.LongitudeRange.STARTS_AT_ZERO` and merge it with a table of
your cells using pandas, as shown in the next section.

## Custom gridded footprints

Some global data sources are distributed as a grid with values spaced at equal steps of longitude and latitude.

This example uses 5-degree steps so the dots are easy to see.

```python
import numpy as np

longitude = np.arange(-180, 180, 5)
latitude = np.arange(-85, 90, 5)
grid = np.meshgrid(longitude, latitude)
```

```{image} images/grid-points.png
:alt: Evenly spaced longitude and latitude points on a globe.
:width: 100%
```

You can add up population estimates for each grid cell with
`sum_population_to_grid()`. The `cell_size` option sets the width and height in
degrees. This example uses quarter-degree cells:

```python
population = pe.sum_population_to_grid(
    "worldpop-global-1km:2020",
    cell_size=0.25,
    # ECMWF's tables count longitude from 0 to 360, not -180 to 180.
    longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
)
```

```{image} images/worldpop-quarter-degree.png
:alt: WorldPop 2020 population estimates in quarter-degree cells on a globe.
:width: 100%
```

The result always covers the whole globe, with cell centers on whole multiples
of `cell_size`, so it lines up with a table of climate cells that uses the same
centers. Add the people with an ordinary pandas merge on longitude and latitude.

```python
import pandas as pd

# Read your quarter-degree UTCI data.
footprints = pd.read_csv("utci-grid.csv")

# Add population estimates to each cell.
exposed = footprints.merge(
    population,
    on=["longitude", "latitude"],
    how="left",
    validate="one_to_one",
    indicator=True,
)

# Make sure every cell found a match.
if not (exposed["_merge"] == "both").all():
    raise ValueError("Some cells did not find a match.")
```

```{sidebar} Why check the merge?
A merge gives `NaN` to a cell it cannot find, which looks the same as a cell
with no population data. A table with longitudes written in a different range,
such as 0 to 360 against -180 to 180, would quietly turn into missing data. So
would a grid with different cell centers, such as 0.125, 0.375 and so on against
0, 0.25 and so on.
```

This example could group and count the people in each of the UTCI heat-stress categories:

| category | people | percent |
| --- | ---: | ---: |
| Below 26 | 546,254,800 | 6.9 |
| 26-32 | 1,664,368,518 | 20.9 |
| 32-38 | 2,854,922,706 | 35.8 |
| 38-46 | 2,534,302,415 | 31.8 |
| 46 and above | 369,784,742 | 4.6 |

Which could then be filtered to the highest category and plotted on the map.

```{image} images/worldpop-extreme-heat.png
:alt: Estimated residential population in cells with peak UTCI at or above 46 degrees Celsius on July 22, 2024.
:width: 100%
```

### People by continent and heat band

The table above adds up every cell in the world. To split it by region, you
need to know how many people in each cell belong to each region, and a
region's border cuts through cells and through population pixels. Handing each
cell to whichever continent it sits in goes wrong at coasts and straits such as
the Bosporus, Suez and Panama. `assign_population_by_cell()` works pixel by
pixel. Each fine population pixel gives a shape the share of its people that
matches the share of the pixel the shape covers, and those people are then
added to the grid cell the pixel sits in. So a shape that covers half a cell
gets the people in its half, not half of the cell's people. You name the grid
and it does the cutting.

This example uses [Natural Earth](https://www.naturalearthdata.com/)'s 1:50
million country outlines, which are public domain, joined into continents. The
outline file is kept in `scripts/data/`.

```python
import geopandas as gpd
import pandas as pd

countries = gpd.read_file("ne_50m_admin_0_countries.zip")
# WorldPop has no Antarctica, and "Seven seas (open ocean)" holds scattered
# islands such as the Maldives, so leave both out.
left_out = ["Antarctica", "Seven seas (open ocean)"]
countries = countries[~countries["CONTINENT"].isin(left_out)]
continents = countries.dissolve(by="CONTINENT").reset_index()

# One row per continent and quarter-degree cell, with the people in that cell.
by_cell = pe.assign_population_by_cell(
    continents,
    "worldpop-global-1km:2020",
    grid=0.25,
    longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
    antimeridian="split",
    allow_partial_coverage=True,
)

# Add the continent's name and the UTCI for each cell, then add up the people.
by_cell = by_cell.join(continents["CONTINENT"])
heat = by_cell.merge(footprints, on=["longitude", "latitude"], validate="many_to_one")
bands = pd.cut(heat["utci_max_c"], [-100, 26, 32, 38, 46, 100], right=False)
heat.groupby(["CONTINENT", bands], observed=True)["population"].sum().unstack()
```

Here `footprints` is the table of UTCI cells read earlier, and the settings match it:
`grid=0.25` with `STARTS_AT_ZERO` gives the same cell centers.
`antimeridian="split"` is needed because Russia and Fiji cross the 180° line in
the outlines. `allow_partial_coverage=True` lets through a few outlines that
stick out a hair past the edge of the WorldPop raster. This run leaves out
Antarctica and the open-ocean islands.

People in millions, by the highest UTCI on July 22, 2024:

| continent | below 26 | 26-32 | 32-38 | 38-46 | 46 and above | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Africa | 76 | 417 | 626 | 191 | 39 | 1,348 |
| Asia | 69 | 618 | 1,464 | 2,168 | 317 | 4,636 |
| Europe | 229 | 242 | 225 | 58 | 0 | 754 |
| North America | 16 | 156 | 353 | 74 | 12 | 610 |
| Oceania | 27 | 7 | 2 | 0 | 0 | 36 |
| South America | 118 | 175 | 125 | 28 | 0 | 446 |

Two things to keep in mind:

- Natural Earth counts all of Russia as Europe, so the people of Siberia are in
  the Europe row.
- Only people inside the outlines are counted. Pixels over the sea, and some
  small islands, fall outside. The six continents add up to about 7.83 billion
  people, about 138 million (1.7%) fewer than the worldwide table above.

### Longitude ranges

The `longitude_range` option sets how the cells are numbered. Pick the one your
table uses. The people counted do not change. With quarter-degree cells:

| Option | Longitudes run | Date line column |
| --- | --- | ---: |
| `STARTS_AT_MINUS_180` (default) | -180.0 to 179.75 | -180.0 |
| `ENDS_AT_180` | -179.75 to 180.0 | 180.0 |
| `STARTS_AT_ZERO` | 0.0 to 359.75 | 180.0 |

```{toctree}
:hidden:

api
agents
```

## Input options

| Option | Description |
| --- | --- |
| `footprint` | The area to count people in: a GeoDataFrame, a path to a GeoTIFF, an open Rasterio reader, or a two-dimensional xarray `DataArray`. |
| `population` | A population GeoTIFF path, a `PopulationGrid`, or a catalog choice such as `"worldpop-global-1km:2020"`. |
| `population_column` | Name of the population column or raster variable to add. Defaults to `"population"`. |
| `antimeridian` | `"error"` (default) rejects vector shapes that cross the 180° line. `"split"` fixes them for the calculation only. |
| `allow_overlaps` | `True` allows vector polygons that overlap each other. With the default `False`, neighbors that only share an edge do not count as overlapping, and `allow_reprojection` converts them so they still meet exactly. With `True`, each shape is converted on its own. |
| `allow_reprojection` | `True` converts to a matching coordinate system instead of raising an error. Vector and raster footprints only. |
| `allow_partial_coverage` | `True` allows a footprint that reaches outside the population raster and reports how much was covered. |
| `allow_missing_population_data` | `True` allows footprints with no population values anywhere under them. The result is `NaN`, not zero. |
| `footprint_band` | Band number to use, starting at 1, for a raster footprint with more than one band. |
| `conservation_tolerance` | How far the two raster totals may differ, as a share of the total. Raster footprints only. Defaults to `1e-6`, or `1e-3` with reprojection. |

## Links

- [API reference](api.md)
- [Guide for AI coding agents](agents.md)
- {ref}`Data credits <data-credits>`
- [Source code](https://github.com/palewire/population-exposure)
- [Issue tracker](https://github.com/palewire/population-exposure/issues)
- [Changelog](https://github.com/palewire/population-exposure/blob/main/CHANGELOG.md)
- [PyPI](https://pypi.org/project/population-exposure/)

## About

[Ben Welsh](https://palewi.re/who-is-ben-welsh/) and
[Casey Miller](https://www.reuters.com/authors/casey-miller/) released this
module in December 2026 as a spin-off of the
[Reuters Climate Monitor](https://www.reuters.com/graphics/CLIMATE-AUTOMATED/MONITOR/akpeykqqapr/).

The rotating globe uses [MapLibre](https://maplibre.org/) and
[deck.gl](https://deck.gl/). Map tiles are from
[OpenFreeMap](https://openfreemap.org/) with
[© OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
