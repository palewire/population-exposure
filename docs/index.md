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

To run the plots below, also install Matplotlib with `pip install matplotlib`.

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

You can use your own population data by passing a population-count GeoTIFF
path to `assign_population()`.

```python
# Add population estimates from a local file.
exposed = pe.assign_population(footprints, "/path/to/your/population.tif")
```

## Vector geometry footprints

The assignment function accepts GeoPandas dataframes with a geometry column.
This example uses a local file of state boundaries with a `name` column.

```python
# Open the state boundaries.
footprints = gpd.read_file("states.geojson")

# Add population estimates from WorldPop.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")

# Format and show the five most populous states.
(
    exposed.sort_values("population", ascending=False)
    .loc[:, ["name", "population"]]
    .set_index("name")
    .head(5)
    .round({"population": -3})
    .map("{:,.0f}".format)
)
```

| name | population |
| --- | ---: |
| California | 41,194,000 |
| Texas | 30,917,000 |
| Florida | 22,284,000 |
| New York | 19,762,000 |
| Illinois | 13,398,000 |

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
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Select population where flood depths exceed six inches.
affected = exposed.population.where(exposed.footprint > 6)

# Plot all population estimates in gray.
exposed.population.plot(
    cmap=LinearSegmentedColormap.from_list("population", ["#e5e5e5", "#999999"]),
    robust=True,
    add_labels=False,
    add_colorbar=False,
)

# Highlight the selected population estimates in blue.
affected.plot(
    cmap=LinearSegmentedColormap.from_list("flooded", ["#c6dbef", "#08306b"]),
    robust=True,
    add_labels=False,
    add_colorbar=False,
)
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

The map shows WorldPop's 2020 estimates. Light gray means there is no population
data. The color scale uses increasingly larger steps.

![WorldPop 2020 population estimates in quarter-degree cells on a globe.](images/worldpop-quarter-degree.png)

Open and plot a simulated climate grid
({download}`download the sample generator <examples/generate_climate.py>`):

```python
import pandas as pd

# Open climate data in quarter-degree cells.
footprints = pd.read_csv("climate.csv")

# Plot simulated temperatures on a world map.
temperatures = footprints.pivot(
    index="latitude", columns="longitude", values="temperature"
)
fig, ax = plt.subplots(subplot_kw={"projection": "mollweide"})
image = ax.pcolormesh(
    np.radians(temperatures.columns),
    np.radians(temperatures.index),
    temperatures,
    cmap="Blues",
    shading="nearest",
)
ax.grid(color="white", alpha=0.4)
ax.tick_params(labelbottom=False, labelleft=False)
fig.colorbar(
    image,
    ax=ax,
    orientation="horizontal",
    label="Simulated temperature (°C)",
    shrink=0.55,
    pad=0.08,
)
plt.show()
```

![Simulated temperatures on a quarter-degree world grid.](images/simulated-climate.png)

```python
# Add population estimates to the climate data.
exposed = pe.assign_population(footprints, population)
```

The tables must use the same quarter-degree cell centers and matching
`longitude` and `latitude` values.

## More information

- [Assignment and data coverage](assignment.md)
- [Rasters and grids](rasters-and-grids.md)
- [Reporting your results](reporting.md)
- [API reference](api.md)

```{toctree}
:hidden:

assignment
rasters-and-grids
reporting
api
```

## Links

[Source code](https://github.com/palewire/population-exposure) ·
[Issue tracker](https://github.com/palewire/population-exposure/issues) ·
[Changelog](https://github.com/palewire/population-exposure/blob/main/CHANGELOG.md) ·
[PyPI](https://pypi.org/project/population-exposure/) ·
[Agent guide (raw Markdown)](https://raw.githubusercontent.com/palewire/population-exposure/main/AGENT_USAGE.md)

Ben Welsh and Casey Miller released `population-exposure` in 2026 after
developing it for the [Reuters Climate Monitor](https://www.reuters.com/graphics/CLIMATE-AUTOMATED/MONITOR/akpeykqqapr/).
GitHub Copilot, an AI-powered text generator, helped draft this documentation.
