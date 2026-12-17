# population-exposure

Estimate how many people are in any given area

[![CI](https://github.com/palewire/population-exposure/actions/workflows/ci.yml/badge.svg)](https://github.com/palewire/population-exposure/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/population-exposure.svg)](https://pypi.org/project/population-exposure/)
[![Python](https://img.shields.io/pypi/pyversions/population-exposure.svg)](https://pypi.org/project/population-exposure/)
[![License](https://img.shields.io/pypi/l/population-exposure.svg)](https://github.com/palewire/population-exposure/blob/main/LICENSE)

`population-exposure` adds population counts to your footprint data. The
footprint is the area you want a population count for, such as a storm's path,
an alert zone or a county. It can be a table of grid cells, a set of map shapes
(polygons), or a raster, which is a map made of a grid of square cells.

## Install

```sh
pip install population-exposure
```

Python 3.12 or newer is required.

## Quick start

```python
import geopandas as gpd

import population_exposure as pe

population_selection = "worldpop-global-1km:2020"
url = "zip+https://www.nhc.noaa.gov/gis/best_track/al092024_best_track.zip"
winds = gpd.read_file(url, layer="AL092024_windswath")
hurricane_force = winds[winds["RADII"] == 64].dissolve()
exposed = pe.assign_population(hurricane_force, population_selection)
print(
    f"{population_selection} residential baseline: {exposed['population'].sum():,.1f}"
)
```

This counts the people living inside the area hurricane-force winds crossed
during 2024 Hurricane Helene, using a 2020 WorldPop baseline. If there is no
checked copy of that population file, Python warns before it downloads one. Say
which population source and year you used when you report a result.

## Documentation

Read the [full documentation](https://palewi.re/docs/population-exposure/) for
examples with map shapes and rasters, guidance on population sources and
missing data, and a reference for every function.

## Project

[Source code](https://github.com/palewire/population-exposure) ·
[Issue tracker](https://github.com/palewire/population-exposure/issues) ·
[Contributing](https://github.com/palewire/population-exposure/blob/main/CONTRIBUTING.md) ·
[Code of conduct](https://github.com/palewire/population-exposure/blob/main/CODE_OF_CONDUCT.md) ·
[Changelog](https://github.com/palewire/population-exposure/blob/main/CHANGELOG.md) ·
[MIT License](https://github.com/palewire/population-exposure/blob/main/LICENSE)
