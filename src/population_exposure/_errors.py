"""Errors raised when footprint and population inputs cannot be safely combined."""

from __future__ import annotations


class CrsMismatchError(ValueError):
    """Raised when footprint and population coordinate systems do not match.

    A coordinate system (also called a CRS) is the map system that gives
    coordinates their meaning. By default, the footprint and the population must
    use the same one. This error is a kind of ``ValueError``, so code that
    catches ``ValueError`` also catches it.

    Examples:
        >>> import population_exposure as pe
        >>> issubclass(pe.CrsMismatchError, ValueError)
        True
    """


class PartialCoverageError(ValueError):
    """Raised when a footprint lies outside the population raster's outline.

    By default, vector features and footprint rasters must sit entirely inside the
    outer edge of the population raster. This is about where the population
    raster reaches, not about whether it has values there. This error is a kind
    of ``ValueError``, so code that catches ``ValueError`` also catches it.

    Examples:
        >>> import population_exposure as pe
        >>> issubclass(pe.PartialCoverageError, ValueError)
        True
    """


class MissingPopulationDataError(ValueError):
    """Raised when the population raster has no values where a footprint sits.

    A no-data cell means the source has nothing to say about a place. It does
    not mean zero people live there, so the package will not report a count of
    zero. This error is a kind of ``ValueError``, so code that catches
    ``ValueError`` also catches it.

    Examples:
        >>> import population_exposure as pe
        >>> issubclass(pe.MissingPopulationDataError, ValueError)
        True
    """
