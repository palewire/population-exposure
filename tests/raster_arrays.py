"""Helpers for reading the arrays out of a raster result in tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xarray as xr


def raster_arrays(
    result: xr.Dataset,
    population_column: str = "population",
) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    """Return the footprint and population of a raster result as masked arrays.

    Cells that hold ``NaN`` in the Dataset are masked, so tests can check
    which cells have no data.

    Args:
        result: A raster result from ``assign_population``.
        population_column: The name of the population variable.

    Returns:
        tuple[numpy.ma.MaskedArray, numpy.ma.MaskedArray]: The footprint values
        and the population values, with no-data cells masked.

    Examples:
        >>> import xarray as xr
        >>> result = xr.Dataset(
        ...     {
        ...         "footprint": (("y", "x"), [[1.0, np.nan]]),
        ...         "population": (("y", "x"), [[5.0, np.nan]]),
        ...     }
        ... )
        >>> footprint, population = raster_arrays(result)
        >>> population.mask.tolist()
        [[False, True]]
    """
    return (
        np.ma.masked_invalid(result["footprint"].to_numpy()),
        np.ma.masked_invalid(result[population_column].to_numpy()),
    )
