"""Measure the population under vector footprint shapes with exactextract.

Shapes are rounded to a grid far finer than a population cell before they are
measured, to work around an exactextract bug: it can mark whole cells inside a
shape as outside when the outline nearly touches itself
(https://github.com/isciences/exactextract/issues/200).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from exactextract import exact_extract

from population_exposure._coverage import MAX_CELLS_IN_MEMORY
from population_exposure._crs import cell_size
from population_exposure._vector_checks import _ROW_ID

if TYPE_CHECKING:
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True, slots=True)
class FineGrid:
    """A grid far finer than one population cell, that shapes are rounded to.

    Rounding with GEOS joins a corner that lies within a grid step of another
    side of the same outline onto that side. That is the kind of near-touch
    that makes exactextract miss whole cells. Each point moves by less than one
    step, so the area changes by a negligible amount.

    Attributes:
        step: The distance between grid lines, in the population raster's
            units.
        SHARE: How much finer than one cell the grid is. The step is the power
            of ten at or below this share of a cell, so for LandScan's
            30-arc-second cells it is 1e-9 degrees, about a tenth of a
            millimeter.

    Examples:
        >>> FineGrid.for_cell(1 / 120)
        FineGrid(step=1e-09)
    """

    step: float
    SHARE: ClassVar[float] = 1e-6

    @classmethod
    def for_cell(cls, cell: float) -> FineGrid:
        """Make the grid for a population raster with cells of a given size.

        Args:
            cell: The shorter side of one population cell.

        Returns:
            FineGrid: A grid whose step is the power of ten at or below a
            millionth of ``cell``.

        Examples:
            >>> FineGrid.for_cell(1.0).step
            1e-06
        """
        return cls(10.0 ** math.floor(math.log10(cell * cls.SHARE)))

    def round(self, shapes: list[BaseGeometry]) -> list[BaseGeometry]:
        """Round shapes to the grid.

        A shape that rounds away to nothing, because it is far smaller than the
        grid, keeps its original outline.

        Args:
            shapes: The shapes, in the population raster's units.

        Returns:
            list[shapely.geometry.base.BaseGeometry]: The rounded shapes, in the
            same order.

        Examples:
            >>> from shapely.geometry import box
            >>> grid = FineGrid(1e-9)
            >>> grid.round([box(0.1 + 1e-12, 0, 1, 1)])[0].bounds
            (0.1, 0.0, 1.0, 1.0)
            >>> tiny = box(0, 0, 1e-12, 1e-12)
            >>> grid.round([tiny])[0] is tiny
            True
        """
        originals = np.asarray(shapes, dtype=object)
        rounded = shapely.set_precision(originals, self.step)
        vanished = shapely.is_empty(rounded) & ~shapely.is_empty(originals)
        return list(np.where(vanished, originals, rounded))

    def sliver_area(self, shapes: list[BaseGeometry]) -> np.ndarray:
        """Return the most area rounding can add to or take from each shape.

        Each point moves by less than one step, so the change fits in a strip
        one step wide along the outline.

        Args:
            shapes: The shapes as drawn.

        Returns:
            numpy.ndarray: One area for each shape, in the raster's squared
            units.

        Examples:
            >>> from shapely.geometry import box
            >>> FineGrid(1e-6).sliver_area([box(0, 0, 1, 1)])
            array([4.e-06])
        """
        return shapely.length(np.asarray(shapes, dtype=object)) * self.step


@dataclass(frozen=True, slots=True)
class Measurement:
    """exactextract's results for each shape, and the shape each came from.

    Attributes:
        summary: The ``sum`` and ``count`` for each shape, with its footprint
            row in the ``_ROW_ID`` column.
        shapes: The shapes the results were measured from, in footprint order.
            Most are rounded. A few may be the shapes as drawn.

    Examples:
        >>> from shapely.geometry import box
        >>> table = pd.DataFrame({_ROW_ID: [0], "sum": [1.0], "count": [1.0]})
        >>> Measurement(table, [box(0, 0, 1, 1)]).valid_cells().tolist()
        [1.0]
    """

    summary: pd.DataFrame
    shapes: list[BaseGeometry]

    def valid_cells(self) -> np.ndarray:
        """Return the count of cells with data under each shape, in row order.

        Returns:
            numpy.ndarray: One count for each footprint row. A row exactextract
            left out counts as zero.

        Examples:
            >>> table = pd.DataFrame({_ROW_ID: [1], "sum": [2.0], "count": [3.0]})
            >>> Measurement(table, [None, None]).valid_cells().tolist()
            [0.0, 3.0]
        """
        counts = self.summary.set_index(_ROW_ID)["count"]
        ordered = counts.reindex(range(len(self.shapes)))
        return np.nan_to_num(ordered.to_numpy(dtype=float, na_value=np.nan))

    def replace(self, rows: np.ndarray, again: Measurement) -> Measurement:
        """Swap in new results for some rows.

        Args:
            rows: The footprint rows that were measured again.
            again: Their new results, with the shapes they came from, in the
                same order as ``rows``.

        Returns:
            Measurement: The results with those rows replaced.

        Examples:
            >>> from shapely.geometry import box
            >>> first = Measurement(
            ...     pd.DataFrame({_ROW_ID: [0], "sum": [1.0], "count": [1.0]}),
            ...     [box(0, 0, 1, 1)],
            ... )
            >>> second = Measurement(
            ...     pd.DataFrame({_ROW_ID: [0], "sum": [2.0], "count": [1.0]}),
            ...     [box(0, 0, 2, 1)],
            ... )
            >>> first.replace(np.array([0]), second).summary["sum"].tolist()
            [2.0]
        """
        kept = cast("pd.DataFrame", self.summary.loc[~self.summary[_ROW_ID].isin(rows)])
        shapes = list(self.shapes)
        for row, shape in zip(rows, again.shapes, strict=True):
            shapes[row] = shape
        return Measurement(pd.concat([kept, again.summary], ignore_index=True), shapes)


@dataclass(frozen=True, slots=True)
class PopulationMeasurer:
    """Measure the population under shapes on one population raster.

    Attributes:
        population: The open population raster.
        grid: The fine grid shapes are rounded to before they are measured.

    Examples:
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     measurer = PopulationMeasurer.for_raster(raster)
        ...     measurer.measure([box(0, 0, 1, 1)]).summary["sum"].tolist()
        [1.0]
    """

    population: DatasetReader
    grid: FineGrid

    @classmethod
    def for_raster(cls, population: DatasetReader) -> PopulationMeasurer:
        """Make a measurer with the fine grid that suits the raster's cells.

        Args:
            population: The open population raster.

        Returns:
            PopulationMeasurer: The measurer.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     PopulationMeasurer.for_raster(raster).grid
            FineGrid(step=1e-06)
        """
        return cls(population, FineGrid.for_cell(cell_size(population)))

    def measure(self, shapes: list[BaseGeometry]) -> Measurement:
        """Round the shapes, measure them, and fix any rounding slivers.

        Rounding moves each edge by less than one grid step, so it can add or
        take away at most a sliver that wide along the outline. A shape that
        only just reached a cell with data could lose it, and a shape over
        only no-data cells, with an edge on a cell edge that is off the grid,
        could gain a sliver of the next cell. Any rounded shape whose cells
        with data add up to no more than that sliver is measured again as
        drawn.

        Args:
            shapes: The footprint shapes, in footprint order and the raster's
                coordinate system.

        Returns:
            Measurement: The results for every shape.

        Examples:
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     measured = PopulationMeasurer.for_raster(raster).measure(
            ...         [box(0, 0, 1, 1)]
            ...     )
            >>> measured.valid_cells().tolist()  # doctest: +SKIP
            [1.0]
        """
        rounded = self.grid.round(shapes)
        first = self._extract(rounded, np.arange(len(shapes)))
        retry = np.flatnonzero(self._may_be_sliver(first, shapes))
        if retry.size == 0:
            return first
        again = self._extract([shapes[i] for i in retry], retry)
        return first.replace(retry, again)

    def _may_be_sliver(
        self, rounded: Measurement, originals: list[BaseGeometry]
    ) -> np.ndarray:
        """Find shapes whose data could come or go with rounding alone.

        Args:
            rounded: The results for the rounded shapes.
            originals: The shapes as drawn.

        Returns:
            numpy.ndarray: True for each shape that rounding changed and whose
            cells with data cover no more than the rounding sliver.

        Examples:
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> shapes = [box(0, 0, 1, 1)]
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     measurer = PopulationMeasurer.for_raster(raster)
            ...     first = measurer._extract(shapes, np.array([0]))
            ...     measurer._may_be_sliver(first, shapes).tolist()
            [False]
        """
        cell_area = abs(self.population.transform.determinant)
        sliver_cells = self.grid.sliver_area(originals) / cell_area
        changed = ~shapely.equals_exact(
            np.asarray(rounded.shapes, dtype=object),
            np.asarray(originals, dtype=object),
            0.0,
        )
        return changed & (rounded.valid_cells() <= sliver_cells)

    def _extract(self, shapes: list[BaseGeometry], rows: np.ndarray) -> Measurement:
        """Run exactextract on shapes.

        Args:
            shapes: The shapes to measure, in the raster's coordinate system.
            rows: The footprint row each shape belongs to.

        Returns:
            Measurement: exactextract's ``sum`` and ``count`` for each shape.

        Examples:
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     measurer = PopulationMeasurer.for_raster(raster)
            ...     measurer._extract([box(0, 0, 1, 1)], np.array([0])).shapes
            [<POLYGON ((1 0, 1 1, 0 1, 0 0, 1 0))>]
        """
        frame = gpd.GeoDataFrame(
            {_ROW_ID: rows.astype(np.int64)},
            geometry=shapes,
            crs=self.population.crs,
        )
        summary = cast(
            "pd.DataFrame",
            exact_extract(
                self.population,
                frame,
                ["sum", "count"],
                include_cols=_ROW_ID,
                output="pandas",
                strategy="feature-sequential",
                max_cells_in_memory=MAX_CELLS_IN_MEMORY,
            ),
        )
        return Measurement(summary, list(shapes))
