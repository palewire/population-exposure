# API reference

The public API is kept small on purpose.

```{eval-rst}
.. autofunction:: population_exposure.assign_population

.. autofunction:: population_exposure.assign_population_by_cell

.. autoclass:: population_exposure.PopulationGrid
   :members: close, closed

.. autofunction:: population_exposure.sum_population_to_grid

.. autoclass:: population_exposure.LongitudeRange

.. autoexception:: population_exposure.CrsMismatchError

.. autoexception:: population_exposure.MissingPopulationDataError

.. autoexception:: population_exposure.PartialCoverageError

.. automodule:: population_exposure.populations
   :members: list, info, download, register, SourceInfo, SelectionInfo, LandScanPrimaryUse, LandScanSector
   :undoc-members:
```

(data-credits)=
## Data credits

The rotating globe combines daily peak UTCI calculated from
[ERA5](https://doi.org/10.24381/cds.adbb2d47) weather data for July 19 to 25,
2024 (UTC) with [LandScan Global 2024 ambient population estimates](https://doi.org/10.48690/1532445) from Oak Ridge National
Laboratory. The heat map and heat-stress table on the home page combine daily peak UTCI
for July 22, 2024 (UTC) with [WorldPop and CIESIN's 2020 residential population estimates](https://doi.org/10.5258/SOTON/WP00647).
ERA5 is from the Copernicus Climate Change Service and ECMWF. ERA5, WorldPop
and LandScan Global 2024 are available under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/).
The population estimates were summed into quarter-degree cells for the heat map
and the globe's bars, and into half-degree cells for the globe's columns.
The state maps use [LandScan Global 2020 ambient population estimates](https://landscan.ornl.gov/)
from Oak Ridge National Laboratory, available under the same license, and
[2023 U.S. Census Bureau state boundaries](https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip).
