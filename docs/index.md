# population-exposure

Estimate how many people are in any given area

## What it does

This open-source Python library calculates the population of vector shapes and
raster cells using established scientific techniques.

```python
import geopandas as gpd

import population_exposure as pe

# Open a dataframe with a geometry column.
footprints = gpd.read_file("footprints.geojson")

# Add population estimates from a supported dataset.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")

# Format and show the results
exposed.set_index("name")[["population"]].head(2).map("{:,}".format)
```

| name | population |
| --- | ---: |
| A | 1,234.0 |
| B | 5,678.0 |

## Installation

The population-exposure library requires Python 3.12 or above. You can install
it directly from the [Python Package Index](https://pypi.org/project/population-exposure/):

```console
pip install population-exposure
```

## Population data sources

The library provides data from the sources below for a variety of years. Use
the source shorthand and a year to select a dataset. The first use may require
a large download. Some sources require a key or token to access.

```python
# Add population estimates using the shorthand.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")
```

Or download the data once and reuse the saved file to avoid waiting for
another download:

```python
# Download the WorldPop data.
population = pe.populations.download("worldpop-global-1km:2020")

# Add population estimates to the footprints.
exposed = pe.assign_population(footprints, population)
```

The complete list of supported sources:

| Name | Slug | Years | Source |
| --- | --- | --- | --- |
| [WorldPop Global](https://hub.worldpop.org/geodata/listing?id=64) | `worldpop-global-1km` | 2000-2020, yearly | WorldPop and CIESIN |
| [GHS-POP](https://data.jrc.ec.europa.eu/dataset/2ff68a52-5b5b-4a22-8f40-c41da8332cfe) | `ghsl-r2023a-mollweide-1km` | 1975-2020, every five years | European Commission Joint Research Centre |
| [Gridded Population of the World](https://sedac.ciesin.columbia.edu/data/set/gpw-v4-population-count-rev11) | `gpwv4-r11-count` | 2000, 2005, 2010, 2015, 2020 | CIESIN, Columbia University and NASA SEDAC |
| [LandScan Global](https://landscan.ornl.gov/) | `landscan-global` | 2000-2024, yearly; 2026 | Oak Ridge National Laboratory |

WorldPop estimates where people live. LandScan estimates the average number
present over a day, not who was there at a particular moment. Use
`populations.info()` for details about a source.

You can use your own population data by passing a population-count GeoTIFF
path to `assign_population()`.

```python
# Add population estimates from a local file.
exposed = pe.assign_population(footprints, "/path/to/your/population.tif")
```

## Vector geometry footprints

The assignment function accepts GeoPandas dataframes with a geometry column.
This example uses a local file of boundaries for the 48 contiguous states.

```python
# Open the state boundaries.
footprints = gpd.read_file("states.geojson")
```

```{image} images/us-states-outline.png
:alt: Outlines of the 48 contiguous U.S. states.
:width: 577px
```

```python
# Add population estimates from WorldPop.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")
```

```{image} images/us-states-population.png
:alt: WorldPop 2020 residential population estimates for the 48 contiguous U.S. states.
:width: 577px
```

## Raster band footprints

The assignment function accepts raster footprints with bands of quantitative
data as GeoTIFF files.

```python
# The path to a raster data file.
footprints = "louisiana-flood-depth.tif"

# Add population estimates from WorldPop.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")
```

This simulated example shows fictional flood depths in Louisiana.

![Simulated flood depths across Louisiana, with a scale in inches.](images/louisiana-flood-depth.png)

For a GeoTIFF, `assign_population()` returns an xarray Dataset with the footprint
value and population estimate for each cell. This example highlights cells
where the simulated flood exceeds six inches:

```python
affected = exposed.population.where(exposed.footprint > 6)
```

![WorldPop 2020 population estimates, with those in the simulated flood area in blue.](images/louisiana-population.png)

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

![Evenly spaced longitude and latitude points on a globe.](images/grid-points.png)

You can add up population estimates for each grid cell with
`sum_population_to_grid()`. The `cell_size` option sets the width and height in
degrees. This example uses quarter-degree cells:

```python
population = pe.sum_population_to_grid("worldpop-global-1km:2020", cell_size=0.25)
```

```{image} images/worldpop-quarter-degree.png
:alt: WorldPop 2020 population estimates in quarter-degree cells on a globe.
:width: 577px
```

The result always covers the whole globe, so it lines up with a table of
climate cells with no steps in between. Put the two together using the same
assignment as vectors and rasters.

```python
import pandas as pd

# Read your quarter-degree UTCI data.
footprints = pd.read_csv("utci-grid.csv")

# Add population estimates to the footprint.
exposed = pe.assign_population(
    footprints, population, allow_missing_population_data=True
)

# Select the highest heat-stress category: 46°C and above.
extreme = exposed.loc[exposed["utci_max_c"] >= 46]
```

Missing is not zero. Cells with no population data at all, such as open ocean
or places the source does not reach, come back as `NaN`, with a
`population_data_fraction` of 0. A real zero stays `0`. Without
`allow_missing_population_data=True`, `assign_population()` raises
`MissingPopulationDataError` if a footprint row lands on a `NaN` cell, so you
choose what to do about it. Sums and averages skip `NaN`, so people counts are
unchanged. The `population_data_fraction` and `population_data_complete`
columns are copied onto the result, and `exposed.attrs` records the source and
the grid.

```{image} images/worldpop-extreme-heat.png
:alt: Estimated residential population in cells with peak UTCI at or above 46 degrees Celsius on July 22, 2024.
:width: 577px
```

```{toctree}
:hidden:

api
```

## Input options

```{eval-rst}
.. autofunction:: population_exposure.assign_population
   :no-index:
```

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
