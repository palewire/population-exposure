# API reference

The public API is kept small on purpose.

```{eval-rst}
.. autofunction:: population_exposure.assign_population

.. autoclass:: population_exposure.PopulationGrid
   :members: close, closed

.. autofunction:: population_exposure.sum_population_to_grid

.. autoclass:: population_exposure.LongitudeRange

.. autoclass:: population_exposure.RasterAssignment
   :members: read, iter_blocks

.. autoexception:: population_exposure.CrsMismatchError

.. autoexception:: population_exposure.MissingPopulationDataError

.. autoexception:: population_exposure.PartialCoverageError

.. automodule:: population_exposure.populations
   :members: list, info, download, register, SourceInfo, SelectionInfo, LandScanPrimaryUse, LandScanSector
   :undoc-members:
```
