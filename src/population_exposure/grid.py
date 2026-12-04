"""A population raster that is opened and checked once, then used many times."""

from __future__ import annotations

import sys
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from os import PathLike
from typing import TYPE_CHECKING, TypeAlias

from population_exposure.raster import RasterSource, open_raster

if TYPE_CHECKING:
    from types import TracebackType

    from population_exposure.populations._api import ResolvedPopulation


class PopulationGrid:
    """A population raster that is opened and checked one time.

    Each call to ``assign_population`` with a file path opens the file again
    and repeats the quick checks. A call with an open Rasterio reader also reads
    every cell, because the file behind a reader you opened could have been
    swapped. A ``PopulationGrid`` does that work once, when you make it, and
    keeps the file open. Pass it as ``population`` to ``assign_population``
    as many times as you like. Results are the same as with the file path.

    Close it when you are done, or use it in a ``with`` block. A closed grid
    raises the same error as a closed reader. Do not replace the file while
    the grid is open.

    A raster footprint gives back a ``RasterAssignment`` that keeps using the
    grid's open reader. Keep the grid open until you have finished calling
    ``read()`` or ``iter_blocks()`` on every raster result, not just until the
    ``assign_population`` calls return.

    Args:
        population: A population-count GeoTIFF path, or a catalog choice such
            as ``"worldpop-global-1km:2020"``.

    Raises:
        TypeError: If ``population`` is an open reader or another type. Pass a
            reader straight to ``assign_population`` instead.
        ValueError: If the file cannot be opened, or it is not a valid
            population raster.

    Examples:
        >>> with PopulationGrid("population.tif") as grid:  # doctest: +SKIP
        ...     for footprint in footprints:
        ...         assign_population(footprint, grid)
    """

    def __init__(self, population: str | PathLike[str]) -> None:
        """Open the raster and check it.

        Args:
            population: A population-count GeoTIFF path, or a catalog choice.

        Raises:
            TypeError: If ``population`` is not a path or text.

        Note:
            A file that cannot be opened or is not a valid population raster
            raises ``ValueError``, the same as ``assign_population`` does.

        Examples:
            >>> PopulationGrid("population.tif")  # doctest: +SKIP
            PopulationGrid('population.tif')
        """
        from population_exposure._validation_cache import PopulationCheck
        from population_exposure.populations._api import (
            metadata_for_reader,
            resolve_for_assignment,
        )
        from population_exposure.raster import normalize_raster_source

        if not isinstance(population, (str, PathLike)):
            raise TypeError(
                "PopulationGrid needs a GeoTIFF path or a catalog choice. "
                "Pass an open reader straight to assign_population instead."
            )
        resolved = resolve_for_assignment(population)
        source = normalize_raster_source(resolved.source, parameter="population")
        check = PopulationCheck()
        seen = check.identify(resolved)
        self._stack = ExitStack()
        try:
            reader = self._stack.enter_context(
                open_raster(source, parameter="population")
            )
            total = check.total(reader, resolved, seen)
            metadata = metadata_for_reader(resolved, reader, total=total)
        except Exception:
            # Tell the open file about the error, so it can turn a read
            # failure into the same plain ValueError a file path gives.
            self._stack.__exit__(*sys.exc_info())
            raise
        except BaseException:
            # A stop request such as Ctrl-C only closes the file. It is not
            # turned into another error.
            self._stack.close()
            raise
        self._name = str(population)
        self._resolved: ResolvedPopulation = replace(
            resolved, source=reader, metadata=metadata, known_total=total
        )

    @property
    def resolved(self) -> ResolvedPopulation:
        """The open raster and its saved facts, for the assignment code.

        Returns:
            The raster and facts that ``assign_population`` uses. The facts
            are a fresh copy each time, so changing the ``attrs`` of one
            result never changes the grid or another result.

        Examples:
            >>> PopulationGrid("population.tif").resolved  # doctest: +SKIP
            ResolvedPopulation(...)
        """
        return replace(self._resolved, metadata=deepcopy(self._resolved.metadata))

    @property
    def closed(self) -> bool:
        """Whether the grid has been closed.

        Returns:
            True after ``close``.

        Examples:
            >>> PopulationGrid("population.tif").closed  # doctest: +SKIP
            False
        """
        source = self._resolved.source
        return bool(getattr(source, "closed", True))

    def close(self) -> None:
        """Close the file. Closing twice is fine.

        Returns:
            None.

        Examples:
            >>> PopulationGrid("population.tif").close()  # doctest: +SKIP
        """
        self._stack.close()

    def __enter__(self) -> PopulationGrid:
        """Start a ``with`` block.

        Returns:
            This grid.

        Examples:
            >>> with PopulationGrid("population.tif") as grid:  # doctest: +SKIP
            ...     grid.closed
            False
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """End a ``with`` block and close the file.

        Args:
            exc_type: The error type, if the block failed.
            exc: The error, if the block failed.
            traceback: The error's traceback, if the block failed.

        Returns:
            None. Errors from the block are not hidden.

        Examples:
            >>> PopulationGrid("population.tif").__exit__(
            ...     None, None, None
            ... )  # doctest: +SKIP
        """
        self.close()

    def __repr__(self) -> str:
        """Show the source and whether the grid is open.

        Returns:
            Text such as ``PopulationGrid('population.tif')``.

        Examples:
            >>> repr(PopulationGrid("population.tif"))  # doctest: +SKIP
            "PopulationGrid('population.tif')"
        """
        state = ", closed" if self.closed else ""
        return f"PopulationGrid({self._name!r}{state})"


PopulationSource: TypeAlias = RasterSource | PopulationGrid
"""Anything ``assign_population`` accepts for ``population`` with a raster."""
