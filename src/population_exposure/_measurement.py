"""Measure the population under vector footprint shapes with exactextract.

exactextract can mark whole cells inside a shape as outside when the outline
nearly touches itself, such as a zero-width spike left by merging shapes
(https://github.com/isciences/exactextract/issues/200). Rounding such a shape
to a grid far finer than a population cell removes the near-touch. Only shapes
that rounding repairs are rounded. Every other shape is measured as drawn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import geopandas as gpd
import numpy as np
import shapely
from exactextract import exact_extract

from population_exposure._coverage import MAX_CELLS_IN_MEMORY, MaskedPopulationSource
from population_exposure._crs import cell_size
from population_exposure._vector_checks import _ROW_ID

if TYPE_CHECKING:
    import pandas as pd
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True, slots=True)
class FineGrid:
    """A grid far finer than one population cell, used to repair outlines.

    Rounding with GEOS joins a corner that lies within a grid step of another
    side of the same outline onto that side, and drops a spike with no width.
    That is the kind of near-touch that makes exactextract miss whole cells.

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

    def repair(self, shapes: list[BaseGeometry]) -> list[BaseGeometry]:
        """Round the shapes whose outline rounding changes, and keep the rest.

        A shape is replaced by its rounded copy only when rounding changes how
        many points its outline has, as when it removes a spike or joins a
        corner onto a side. A shape that keeps the same points is returned as
        drawn, so rounding cannot add or take away a sliver of its area. So is
        a shape that would round away to nothing, or that GEOS cannot round.

        Args:
            shapes: The shapes, in the population raster's units.

        Returns:
            list[shapely.geometry.base.BaseGeometry]: The shapes in the same
            order, repaired where needed.

        Examples:
            >>> from shapely.geometry import Polygon, box
            >>> grid = FineGrid(1e-9)
            >>> plain = box(0.1 + 1e-12, 0, 1, 1)
            >>> grid.repair([plain])[0] is plain
            True
            >>> nearly_doubled = Polygon([(0, 0), (1, 0), (1, 1e-13), (1, 1), (0, 1)])
            >>> repaired = grid.repair([nearly_doubled])[0]
            >>> len(repaired.exterior.coords), repaired.area
            (5, 1.0)
        """
        drawn = np.asarray(shapes, dtype=object)
        rounded = self._rounded(drawn)
        repaired = (
            shapely.get_num_coordinates(rounded) != shapely.get_num_coordinates(drawn)
        ) & ~shapely.is_empty(rounded)
        return list(np.where(repaired, rounded, drawn))

    def _rounded(self, drawn: np.ndarray) -> np.ndarray:
        """Round shapes to the grid, keeping any shape GEOS cannot round.

        GEOS raises an error for some invalid outlines, such as a ring that
        doubles back on itself. One such shape must not stop the rest, so the
        shapes are then rounded one at a time.

        Args:
            drawn: The shapes, as an array.

        Returns:
            numpy.ndarray: The rounded shapes, with the shape as drawn wherever
            rounding failed.

        Examples:
            >>> from shapely.geometry import Polygon
            >>> folded = Polygon(
            ...     [(0, 0), (2, 0), (2, 1), (1, 1), (1, 3), (1, 1), (0, 1)]
            ... )
            >>> FineGrid(1e-9)._rounded(np.array([folded]))[0] is folded
            True
        """
        try:
            return shapely.set_precision(drawn, self.step)
        except shapely.errors.GEOSException:
            return np.array([self._rounded_one(shape) for shape in drawn], dtype=object)

    def _rounded_one(self, shape: BaseGeometry) -> BaseGeometry:
        """Round one shape to the grid, or keep it as drawn if GEOS cannot.

        Args:
            shape: The shape.

        Returns:
            shapely.geometry.base.BaseGeometry: The rounded shape, or ``shape``
            itself.

        Examples:
            >>> from shapely.geometry import box
            >>> FineGrid(0.5)._rounded_one(box(0, 0, 1.1, 1)).bounds
            (0.0, 0.0, 1.0, 1.0)
        """
        try:
            return cast("BaseGeometry", shapely.set_precision(shape, self.step))
        except shapely.errors.GEOSException:
            return shape


@dataclass(frozen=True, slots=True)
class Measurement:
    """exactextract's results for each shape, and the shape each came from.

    Attributes:
        summary: The ``sum`` and ``count`` for each shape, with its footprint
            row in the ``_ROW_ID`` column.
        shapes: The shapes the results were measured from, in footprint order.
            Most are the shapes as drawn. A few may be repaired.

    Examples:
        >>> import pandas as pd
        >>> from shapely.geometry import box
        >>> table = pd.DataFrame({_ROW_ID: [0], "sum": [1.0], "count": [1.0]})
        >>> Measurement(table, [box(0, 0, 1, 1)]).shapes[0].area
        1.0
    """

    summary: pd.DataFrame
    shapes: list[BaseGeometry]


@dataclass(frozen=True, slots=True)
class PopulationMeasurer:
    """Measure the population under shapes on one population raster.

    Attributes:
        population: The open population raster.
        grid: The fine grid used to repair outlines before they are measured.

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
        """Repair the shapes that need it, then add up the population under each.

        Args:
            shapes: The footprint shapes, in footprint order and the raster's
                coordinate system.

        Returns:
            Measurement: exactextract's ``sum`` and ``count`` for every shape,
            and the shapes they were measured from.

        Examples:
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     measured = PopulationMeasurer.for_raster(raster).measure(
            ...         [box(0, 0, 1, 1)]
            ...     )
            >>> measured.summary["count"].tolist()  # doctest: +SKIP
            [1.0]
        """
        repaired = self.grid.repair(shapes)
        frame = gpd.GeoDataFrame(
            {_ROW_ID: np.arange(len(repaired), dtype=np.int64)},
            geometry=repaired,
            crs=self.population.crs,
        )
        summary = cast(
            "pd.DataFrame",
            exact_extract(
                MaskedPopulationSource(self.population),
                frame,
                ["sum", "count"],
                include_cols=_ROW_ID,
                output="pandas",
                strategy="feature-sequential",
                max_cells_in_memory=MAX_CELLS_IN_MEMORY,
            ),
        )
        return Measurement(summary, repaired)
