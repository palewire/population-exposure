# population-exposure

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

Python 3.11 or newer is required.

## Quick start

```python
import pandas as pd

import population_exposure as pe

population_source = "illustrative counts"
population_year = "not applicable"
footprint = pd.DataFrame({"cell": ["A", "B"], "risk": ["high", "low"]})
population = pd.DataFrame({"cell": ["A", "B"], "population": [100, 200]})

exposed = pe.assign_population(footprint, population, cell_columns="cell")
print(f"{population_source} ({population_year}):")
print(exposed)
```

This tiny table is made up. It has no real population source or year. For a
real story, use a documented source and say which year it describes.

## Documentation

Read the [full documentation](https://palewi.re/docs/population-exposure/) for
step-by-step examples with map shapes and rasters, the list of population
sources, and a reference for every function.

## Project

[Source code](https://github.com/palewire/population-exposure) ·
[Issue tracker](https://github.com/palewire/population-exposure/issues) ·
[Contributing](https://github.com/palewire/population-exposure/blob/main/CONTRIBUTING.md) ·
[Code of conduct](https://github.com/palewire/population-exposure/blob/main/CODE_OF_CONDUCT.md) ·
[Changelog](https://github.com/palewire/population-exposure/blob/main/CHANGELOG.md) ·
[MIT License](https://github.com/palewire/population-exposure/blob/main/LICENSE)
