"""Assign population values to footprint rows, features, and raster cells."""

from population_exposure import populations
from population_exposure._errors import (
    CrsMismatchError,
    MissingPopulationDataError,
    PartialCoverageError,
)
from population_exposure.assignment import assign_population
from population_exposure.by_cell import assign_population_by_cell
from population_exposure.grid import PopulationGrid
from population_exposure.grid_sum import LongitudeRange, sum_population_to_grid

__all__ = [
    "CrsMismatchError",
    "LongitudeRange",
    "MissingPopulationDataError",
    "PartialCoverageError",
    "PopulationGrid",
    "assign_population",
    "assign_population_by_cell",
    "populations",
    "sum_population_to_grid",
]
