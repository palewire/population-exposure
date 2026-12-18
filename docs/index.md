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

# Show the results
exposed[["name", "population"]].head(2)
```

| | name | population |
| --- | --- | ---: |
| 0 | A | 1234.0 |
| 1 | B | 5678.0 |

## Installation

The population-exposure library requires Python 3.11 or above. You can install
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

```python
# Open the state boundaries from the U.S. Census Bureau.
footprints = (
    gpd.read_file(
        "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip"
    )
    .query("STUSPS not in ['DC', 'PR']")
    .rename(columns={"NAME": "name"})
    .to_crs("EPSG:4326")
)

# Add population estimates from WorldPop.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")

# Show the five most populous states.
(
    exposed.sort_values("population", ascending=False)
    .loc[:, ["name", "population"]]
    .head(5)
    .round({"population": -3})
    .astype({"population": int})
)
```

WorldPop's 2020 estimates of residents, rounded to the nearest 1,000 people:

| | name | population |
| --- | --- | ---: |
| 1 | California | 41194000 |
| 0 | Texas | 30917000 |
| 12 | Florida | 22284000 |
| 10 | New York | 19762000 |
| 13 | Illinois | 13398000 |

## Raster band footprints

The assignment function accepts raster footprints with bands of quantitative
data as GeoTIFF files.

```python
import matplotlib.pyplot as plt
import rasterio

# The path to a raster data file.
footprints = "louisiana-flood-depth.tif"

# Plotted here is a simulated example.
with rasterio.open(footprints) as raster:
    depth = raster.read(1, masked=True)

plt.colorbar(
    plt.imshow(depth, cmap="Blues", vmin=0),
    label="Flood depth (inches)",
)
plt.show()
```

![Simulated flood depths across Louisiana, with a scale in inches.](images/louisiana-flood-depth.png)

For a GeoTIFF, `assign_population()` estimates the population in each cell.

```python
# Add population estimates from WorldPop.
exposed = pe.assign_population(footprints, "worldpop-global-1km:2020")

# Read the depths and population estimates.
depth, population = exposed.read()

# Add up the population in cells above six inches.
population[(depth > 6).filled(False)].sum()
```

Plot the population and highlight cells where the simulated flood exceeds six
inches:

```python
from matplotlib.colors import LinearSegmentedColormap

flooded = (exposed.footprint > 6) & exposed.population.notnull()

exposed.population.plot(
    cmap=LinearSegmentedColormap.from_list("population", ["#e5e5e5", "#999999"]),
    robust=True,
    add_labels=False,
    cbar_kwargs={"label": "Estimated people per cell"},
)
plt.pcolormesh(
    exposed.x,
    exposed.y,
    flooded.where(flooded),
    cmap="Blues",
    vmin=0,
    vmax=1,
    alpha=0.6,
)
plt.axis("off")
plt.title("Estimated population")
plt.show()
```

![WorldPop 2020 population estimates with simulated flooding highlighted.](images/louisiana-population.png)

Blue marks the simulated flood. White areas have no population estimate. The
darkest shade includes cells above the top of the scale.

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
