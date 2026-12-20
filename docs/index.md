# population-exposure

Estimate how many people are in any given area

## What it does

This open-source Python library calculates the population of vector shapes, raster bands and gridded cells using established scientific techniques.

```{raw} html
<div style="width: 100%; height: 780px;">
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
# Here we add 2020 population estimates from WorldPop.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")
```

That returns a DataFrame with a population column estimating each polygon.

| NAME | population |
| --- | ---: |
| Alabama | 5,192,629 |
| Arizona | 8,106,820 |

You can then plot it using the classic [choropleth](https://en.wikipedia.org/wiki/Choropleth_map) technique.

```{image} images/us-states-population.png
:alt: WorldPop 2020 residential population estimates for the 48 contiguous U.S. states.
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

Climate and weather data often arrives as an xarray `DataArray`, for example
from a NetCDF or GRIB file. You can pass one layer straight in, with no need to
save a GeoTIFF first. It gives the same result as the same grid saved as a
GeoTIFF, so the flood grid above could have been passed this way too.

```python
import xarray as xr
from rasterio.crs import CRS

# Read one layer from your file, and keep each cell's highest value of one
# day. Selecting a date from hourly data keeps all 24 hours, so reduce them to
# one grid.
heat = xr.open_dataset("heat.nc")["utci"].sel(time="2024-07-22").max("time")

# Say which map system the coordinates use. The package never guesses it.
heat = heat.assign_coords(
    spatial_ref=xr.DataArray(0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()})
)

exposed = pe.assign_population(heat, "worldpop-global-1km:2020")
```

With [rioxarray](https://corteva.github.io/rioxarray/) installed,
`heat.rio.write_crs("EPSG:4326")` adds the same `spatial_ref` coordinate.

The rules are strict, so nothing is guessed:

- The array must have exactly two dimensions, named `y` and `x`, `latitude`
  and `longitude`, or `lat` and `lon`. Choose one step of any other dimension,
  such as time, first.
- It needs a `spatial_ref` coordinate that holds its map system.
- The cell centers must be evenly spaced, with `x` growing from left to right
  and `y` shrinking from top to bottom, so north is at the top.
- `NaN` means no data, and so does the value in a `_FillValue` attribute, as
  in a GeoTIFF. `footprint_band` does not apply.

A raster result's `footprint` layer can go straight back in as the footprint of
another call. A whole `Dataset` is refused, because it is unclear which layer
is the footprint.

Many global grids, including ECMWF's, run from 0 to 360 degrees of longitude,
while population rasters run from -180 to 180. Passed straight in, such a grid
hangs half off the population raster and is refused unless you allow partial
coverage. The raster path also does not wrap cells around the date line. For a
regional slice, renumber the longitudes first:

```python
heat = heat.assign_coords(longitude=(heat.longitude + 180) % 360 - 180)
heat = heat.sortby("longitude")
```

For a whole-globe grid, use `sum_population_to_grid()` with
`longitude_range=pe.LongitudeRange.STARTS_AT_ZERO` and merge it with a table of
your cells using pandas, as shown in the next section.

## Gridded footprints

It's common for some data sources, such as climate and weather data, to be
distributed as a grid with values spaced out by equal steps of longitude and
latitude.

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
centers, such as ECMWF's. Add the people with an ordinary pandas merge on
longitude and latitude.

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

# Select the highest heat-stress category: 46°C and above.
extreme = exposed.loc[exposed["utci_max_c"] >= 46]
```

```{sidebar} Why check the merge?
A merge gives `NaN` to a cell it cannot find, which looks the same as a cell
with no population data. A table with longitudes written in a different range,
such as 0 to 360 against -180 to 180, would quietly turn into missing data. So
would a grid with different cell centers, such as 0.125, 0.375 and so on against
0, 0.25 and so on.
```

Count the people in each of the standard UTCI heat-stress categories:

```python
import numpy as np

bins = [-np.inf, 26, 32, 38, 46, np.inf]
labels = ["Below 26", "26-32", "32-38", "38-46", "46 and above"]
exposed["category"] = pd.cut(exposed["utci_max_c"], bins, labels=labels, right=False)

summary = (
    exposed.groupby("category", observed=False)["population"].sum().to_frame("people")
)
summary["percent"] = (100 * summary["people"] / summary["people"].sum()).round(1)
print(summary.round({"people": 0}).to_string(formatters={"people": "{:,.0f}".format}))
```

| category | people | percent |
| --- | ---: | ---: |
| Below 26 | 546,254,800 | 6.9 |
| 26-32 | 1,664,368,518 | 20.9 |
| 32-38 | 2,854,922,706 | 35.8 |
| 38-46 | 2,534,302,415 | 31.8 |
| 46 and above | 369,784,742 | 4.6 |

```{image} images/worldpop-extreme-heat.png
:alt: Estimated residential population in cells with peak UTCI at or above 46 degrees Celsius on July 22, 2024.
:width: 100%
```

```{toctree}
:hidden:

api
```

## Input options

| Option | Description |
| --- | --- |
| `footprint` | The area to count people in: a GeoDataFrame, a path to a GeoTIFF, an open Rasterio reader, or a two-dimensional xarray `DataArray`. |
| `population` | A population GeoTIFF path, a `PopulationGrid`, or a catalog choice such as `"worldpop-global-1km:2020"`. |
| `population_column` | Name of the population column or raster variable to add. Defaults to `"population"`. |
| `antimeridian` | `"error"` (default) rejects vector shapes that cross the 180° line. `"split"` fixes them for the calculation only. |
| `allow_overlaps` | `True` allows vector polygons that overlap each other. |
| `allow_reprojection` | `True` converts to a matching coordinate system instead of raising an error. Vector and raster footprints only. |
| `allow_partial_coverage` | `True` allows a footprint that reaches outside the population raster and reports how much was covered. |
| `allow_missing_population_data` | `True` allows footprints with no population values anywhere under them. The result is `NaN`, not zero. |
| `footprint_band` | Band number to use, starting at 1, for a raster footprint with more than one band. |
| `conservation_tolerance` | How far the two raster totals may differ, as a share of the total. Raster footprints only. Defaults to `1e-6`, or `1e-3` with reprojection. |

## Links

- [API reference](api.md)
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
