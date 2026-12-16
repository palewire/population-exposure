"""Assign population values to footprint rows, features, and raster cells."""

from population_exposure import populations
from population_exposure._errors import (
    CrsMismatchError,
    MissingPopulationDataError,
    PartialCoverageError,
)
from population_exposure.assignment import assign_population
from population_exposure.grid import PopulationGrid
from population_exposure.grid_sum import LongitudeLabels, sum_population_to_grid
from population_exposure.raster import RasterAssignment

__all__ = [
    "CrsMismatchError",
    "LongitudeLabels",
    "MissingPopulationDataError",
    "PartialCoverageError",
    "PopulationGrid",
    "RasterAssignment",
    "assign_population",
    "populations",
    "sum_population_to_grid",
]
