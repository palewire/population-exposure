"""Read a population raster, block by block, on the cells of a footprint grid."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import numpy as np
import shapely
from exactextract import exact_extract
from pyproj import CRS as PYPROJ_CRS
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds
from rasterio.windows import transform as window_transform

from population_exposure._coverage import MAX_CELLS_IN_MEMORY, MaskedPopulationSource
from population_exposure._crs import (
    GeometryTransformer,
    LongitudeCircle,
    as_crs,
    cell_size,
)
from population_exposure._errors import CrsMismatchError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    import pandas as pd
    from affine import Affine
    from rasterio import CRS
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

_DEFAULT_BLOCK_SHAPE = (256, 256)
# Keep polygon construction and extraction results small, irrespective of the
# layout of the input file. exactextract separately limits source reads.
_CELLWISE_BLOCK_SHAPE = (32, 32)
# Keep both individual cells and the entire outline within this fraction
# of a source cell side when approximating curved boundaries.
_REPROJECT_CELL_FRACTION = 1e-6
_CELL_ID = "cell_id"
# Allowed error, as a share of a population cell, when judging grid alignment.
_ALIGNMENT_TOLERANCE = 1e-6
_WGS84 = PYPROJ_CRS.from_epsg(4326)
_WEB_MERCATOR = PYPROJ_CRS.from_epsg(3857)

# Reading in blocks smaller than this costs more in set-up than it saves. A file
# stored one row at a time (such as GPW) would otherwise get millions of blocks.
_SMALLEST_BLOCK_SHAPE = (64, 64)
# The most population cells one warped view may reach over. GDAL holds every
# source cell under a view in memory while it adds them up, so a block of coarse
# footprint cells over a fine population file is cut in half until it fits. On
# world files this kept peak memory near 5 GB, against 24 GB without a limit,
# and was no slower. Smaller limits saved more memory but took up to twice as
# long, because each view has its own set-up cost (measured in #158).
_MOST_SOURCE_CELLS = 4096 * 4096


@dataclass(frozen=True, slots=True)
class BlockGrid:
    """A grid of cells and the size of the blocks it is read in.

    Attributes:
        shape: The grid shape as rows and columns.
        block_shape: The size of each block, as rows and columns.

    Examples:
        >>> BlockGrid((5, 5), (3, 3)).block_shape
        (3, 3)
    """

    shape: tuple[int, int]
    block_shape: tuple[int, int]

    @classmethod
    def for_source(
        cls,
        source_block_shape: tuple[int, int],
        shape: tuple[int, int],
    ) -> BlockGrid:
        """Choose the size of the blocks of cells to read at a time.

        Very large source blocks are capped, so each read stays small. Very
        small ones, such as the one-row blocks of a file stored row by row, are
        raised, because each block costs a fixed amount of set-up time.

        Args:
            source_block_shape: The block size of the source, as rows and
                columns.
            shape: The grid shape as rows and columns.

        Returns:
            A grid whose blocks are from 64 to 256 in each direction, and never
            larger than the grid.

        Examples:
            >>> BlockGrid.for_source((1024, 1024), (500, 100)).block_shape
            (256, 100)
            >>> BlockGrid.for_source((1, 43200), (21600, 43200)).block_shape
            (64, 256)
        """
        rows = max(source_block_shape[0], _SMALLEST_BLOCK_SHAPE[0])
        columns = max(source_block_shape[1], _SMALLEST_BLOCK_SHAPE[1])
        return cls(
            shape,
            (
                min(rows, _DEFAULT_BLOCK_SHAPE[0], shape[0]),
                min(columns, _DEFAULT_BLOCK_SHAPE[1], shape[1]),
            ),
        )

    def windows(self) -> Iterator[Window]:
        """Yield blocks of cells from top to bottom and from left to right.

        Yields:
            One block of cells. Blocks at the edges may be smaller.

        Examples:
            >>> len(list(BlockGrid((5, 5), (3, 3)).windows()))
            4
        """
        height, width = self.shape
        block_height, block_width = self.block_shape
        for row in range(0, height, block_height):
            for column in range(0, width, block_width):
                yield Window.from_slices(
                    (row, min(row + block_height, height)),
                    (column, min(column + block_width, width)),
                )


def grids_are_aligned(population: Affine, footprint: Affine) -> bool:
    """Tell whether footprint cells are whole blocks of population cells.

    GDAL's sum resampling is exact only when each footprint cell covers a whole
    number of population cells and starts on a population cell edge. On any
    other grid, including shifted grids and much finer footprint cells, it can
    give wrong counts for individual cells even when the total is right.

    Args:
        population: The transform of the population raster.
        footprint: The transform of the footprint raster, in the same coordinate
            system.

    Returns:
        True if, on both axes, the footprint cell size is a whole multiple of
        the population cell size and the footprint origin sits on a population
        cell edge, within a tiny rounding tolerance.

    Examples:
        >>> from affine import Affine
        >>> population = Affine(1.0, 0, 0, 0, -1.0, 10)
        >>> grids_are_aligned(population, Affine(2.0, 0, 4, 0, -2.0, 8))
        True
        >>> grids_are_aligned(population, Affine(2.0, 0, 4.5, 0, -2.0, 8))
        False
        >>> grids_are_aligned(population, Affine(0.5, 0, 4, 0, -0.5, 8))
        False
    """
    for size, origin, pop_size, pop_origin in (
        (footprint.a, footprint.c, population.a, population.c),
        (footprint.e, footprint.f, population.e, population.f),
    ):
        ratio = size / pop_size
        offset = (origin - pop_origin) / pop_size
        if ratio < 1 - _ALIGNMENT_TOLERANCE:
            return False
        if abs(ratio - round(ratio)) > _ALIGNMENT_TOLERANCE:
            return False
        if abs(offset - round(offset)) > _ALIGNMENT_TOLERANCE:
            return False
    return True


# The most population cells, along each side, that one block of a shifted
# footprint grid reads at a time.
_SHIFTED_SOURCE_SIDE = 2048


@dataclass(frozen=True, slots=True)
class ShiftedPopulation:
    """Exact counts for a footprint grid that does not line up with the population.

    Both grids share a coordinate system and are north-up, so the share of a
    population cell inside a footprint cell is its share of the cell's width
    times its share of the cell's height. Each block of footprint cells is then
    two small matrix products over the population cells under it. The result is
    the same as measuring every footprint cell with exactextract, far faster.

    Attributes:
        population: The open population raster, with no explicit mask.
        transform: The transform of the north-up footprint grid.
    """

    population: DatasetReader
    transform: Affine

    def read_grid(self, shape: tuple[int, int]) -> np.ndarray:
        """Assign counts to every footprint cell, one block at a time.

        Args:
            shape: The footprint grid shape as rows and columns.

        Returns:
            A float64 array of counts on the footprint grid. Cells that touch no
            population cell with data hold ``NaN``.

        Raises:
            ValueError: If a computed count is negative or is not a finite number.

        Examples:
            >>> ShiftedPopulation(raster, transform).read_grid((4, 4))  # doctest: +SKIP
        """
        values = np.full(shape, np.nan, dtype="float64")
        population = self.population.transform
        rows_per_cell = abs(self.transform.e / population.e)
        columns_per_cell = abs(self.transform.a / population.a)
        # Leave room for partial source pixels at the edges of an ordinary block.
        budget = _SHIFTED_SOURCE_SIDE - 1
        block = (
            max(1, min(256, int(budget / max(rows_per_cell, 1e-9)))),
            max(1, min(256, int(budget / max(columns_per_cell, 1e-9)))),
        )
        for window in BlockGrid(shape, block).windows():
            (row_start, row_stop), (col_start, col_stop) = (
                (int(start), int(stop)) for start, stop in window.toranges()
            )
            values[row_start:row_stop, col_start:col_stop] = self.read(
                (row_start, row_stop), (col_start, col_stop)
            )
        supported = values[np.isfinite(values)]
        if (supported < 0).any() or np.isinf(values).any():
            raise ValueError(
                "Population on the footprint grid has negative or non-finite values."
            )
        return values

    def read(self, rows: tuple[int, int], columns: tuple[int, int]) -> np.ndarray:
        """Count the people in one block of footprint cells.

        Args:
            rows: The first and one-past-last footprint rows of the block.
            columns: The first and one-past-last footprint columns of the block.

        Returns:
            The block's counts, with ``NaN`` where no population cell with data
            overlaps a footprint cell.

        Examples:
            >>> ShiftedPopulation(raster, transform).read(
            ...     (0, 2), (0, 3)
            ... ).shape  # doctest: +SKIP
            (2, 3)
        """
        population = self.population.transform
        # Footprint edges come from absolute indices, so blocks share edges.
        x_edges = (
            self.transform.c + np.arange(columns[0], columns[1] + 1) * self.transform.a
        )
        y_edges = self.transform.f + np.arange(rows[0], rows[1] + 1) * self.transform.e
        # Convert to population pixel coordinates. These increase with the
        # column and row indices, including on the north-up (negative y) axis.
        x = (x_edges - population.c) / population.a
        y = (y_edges - population.f) / population.e
        x_first = max(0, int(np.floor(x[0])))
        x_last = min(self.population.width, int(np.ceil(x[-1])))
        y_first = max(0, int(np.floor(y[0])))
        y_last = min(self.population.height, int(np.ceil(y[-1])))
        shape = (rows[1] - rows[0], columns[1] - columns[0])
        if x_last <= x_first or y_last <= y_first:
            return np.full(shape, np.nan)

        total = np.zeros(shape)
        supported = np.zeros(shape, dtype=bool)
        # Even a single footprint cell can cross many source tiles. Build
        # weights and read counts only for one tile at a time.
        for top in range(y_first, y_last, _SHIFTED_SOURCE_SIDE):
            bottom = min(top + _SHIFTED_SOURCE_SIDE, y_last)
            y_weights = self.shares(y, top, bottom)
            for left in range(x_first, x_last, _SHIFTED_SOURCE_SIDE):
                right = min(left + _SHIFTED_SOURCE_SIDE, x_last)
                x_weights = self.shares(x, left, right)
                window = Window.from_slices((top, bottom), (left, right))
                band = self.population.read(1, window=window, masked=True)
                valid = ~np.ma.getmaskarray(band) & np.isfinite(band.data)
                counts = np.where(valid, band.data, 0)
                total += y_weights @ counts @ x_weights.T
                supported |= (y_weights @ valid @ x_weights.T) > 0
        return np.where(supported, total, np.nan)

    @staticmethod
    def shares(edges: np.ndarray, first: int, last: int) -> np.ndarray:
        """Return each footprint cell's share of the population cells along one axis.

        Args:
            edges: The footprint edges along the axis, in population pixel
                coordinates and in increasing order.
            first: The first index of the current population window.
            last: The one-past-last index of the current population window.

        Returns:
            A matrix with one row per footprint cell and one column per
            source cell in the window, holding the overlap fractions.

        Examples:
            >>> ShiftedPopulation.shares(np.array([0.5, 1.5]), 0, 2).tolist()
            [[0.5, 0.5]]
        """
        cells = np.arange(first, last, dtype="float64")
        overlap = np.minimum(edges[1:, None], cells[None, :] + 1) - np.maximum(
            edges[:-1, None], cells[None, :]
        )
        return np.clip(overlap, 0.0, None)


@dataclass(frozen=True, slots=True)
class AlignedPopulation:
    """A population raster seen on the cells of a footprint grid.

    Attributes:
        population: The open population raster.
        crs: The footprint coordinate system.
        transform: The transform of the whole footprint grid, which places its
            cells on the map.
    """

    population: DatasetReader
    crs: CRS
    transform: Affine

    @contextmanager
    def view(self, window: Window) -> Generator[WarpedVRT]:
        """Yield a view of the population raster on one block of the footprint grid.

        The view is virtual. Nothing is copied to disk. Values are worked out
        as they are read. Each view covers one small block, so memory use
        stays small on large grids. Bigger views were measured and were not
        faster. A block of coarse footprint cells is cut smaller first, by
        ``pieces``, so no view reaches over too much of the population file. The GDAL inside Rasterio 1.4.x also lost part of the last
        source column when one large view was warped in a single step. The
        package now requires Rasterio 1.5, which fixes that. Block windows
        hold whole numbers, so their sizes are converted with ``int``.

        Args:
            window: The block of footprint cells the view should cover.

        Yields:
            A reader that shows the population on the cells of the block.

        Examples:
            >>> aligned.view(Window(0, 0, 10, 10))  # doctest: +SKIP
        """
        with WarpedVRT(
            self.population,
            crs=self.crs,
            transform=window_transform(window, self.transform),
            height=int(window.height),
            width=int(window.width),
            src_nodata=self.population.nodata,
            nodata=np.nan,
            resampling=Resampling.sum,
            dtype="float64",
            warp_mem_limit=64,
        ) as view:
            yield view

    def source_cells(self, window: Window) -> float:
        """Estimate how many population cells a block of footprint cells reaches over.

        The footprint and population grid share a coordinate system. Clip
        the block to the population raster, then measure it in population cells.

        Args:
            window: A block of footprint cells.

        Returns:
            About how many population cells sit under the block. Zero if the
            block is entirely off the population raster.

        Examples:
            >>> aligned.source_cells(Window(0, 0, 10, 10))  # doctest: +SKIP
            400.0
        """
        left, bottom, right, top = window_bounds(window, self.transform)
        edges = self.population.bounds
        width = min(right, edges.right) - max(left, edges.left)
        height = min(top, edges.top) - max(bottom, edges.bottom)
        if not (np.isfinite(width) and np.isfinite(height)):  # pragma: no cover
            return float(self.population.width * self.population.height)
        if width <= 0 or height <= 0:
            return 0.0
        cell_width, cell_height = (float(size) for size in self.population.res)
        return float(width / cell_width) * float(height / cell_height)

    def pieces(self, window: Window) -> Iterator[Window]:
        """Cut a block into halves until each one reaches over few enough population cells.

        Each cut halves the longer side. A single footprint cell is never cut,
        even if it covers more population cells than the limit.

        Args:
            window: A block of footprint cells.

        Yields:
            Blocks that together cover the window, each reaching over at most
            ``_MOST_SOURCE_CELLS`` population cells, except single cells.

        Examples:
            >>> len(list(aligned.pieces(Window(0, 0, 10, 10))))  # doctest: +SKIP
            1
        """
        height, width = int(window.height), int(window.width)
        if (height == 1 and width == 1) or self.source_cells(
            window
        ) <= _MOST_SOURCE_CELLS:
            yield window
            return
        row, column = int(window.row_off), int(window.col_off)
        if height >= width:
            half = height // 2
            first = Window.from_slices((row, row + half), (column, column + width))
            second = Window.from_slices(
                (row + half, row + height), (column, column + width)
            )
        else:
            half = width // 2
            first = Window.from_slices((row, row + height), (column, column + half))
            second = Window.from_slices(
                (row, row + height), (column + half, column + width)
            )
        yield from self.pieces(first)
        yield from self.pieces(second)

    def read(self, window: Window) -> np.ma.MaskedArray:
        """Read the population values on one block of cells.

        Args:
            window: The block of footprint cells.

        Returns:
            The values, with cells that have no data masked.

        Examples:
            >>> aligned.read(Window(0, 0, 10, 10))  # doctest: +SKIP
        """
        with self.view(window) as view:
            return view.read(1, masked=True)

    def read_grid(self, grid: BlockGrid) -> np.ndarray:
        """Read the population on every cell of the footprint grid, one block at a time.

        Each block is warped once and copied into one array that covers the
        whole grid, so the result can be kept without warping again.

        Args:
            grid: The footprint grid and its block size.

        Returns:
            A float64 array with the shape of the footprint grid. Cells with no
            data hold ``NaN``.

        Raises:
            ValueError: If the population on the footprint grid has values that
                are negative or not real numbers.

        Examples:
            >>> aligned.read_grid(BlockGrid((10, 10), (5, 5))).shape  # doctest: +SKIP
            (10, 10)
        """
        values = np.full(grid.shape, np.nan, dtype="float64")
        for window in (
            piece for block in grid.windows() for piece in self.pieces(block)
        ):
            block = self.read(window)
            valid = np.asarray(block.compressed(), dtype=float)
            if not np.isfinite(valid).all():  # pragma: no cover
                raise ValueError(
                    "Population on the footprint grid has values that are not "
                    "real numbers, other than no-data."
                )
            if (valid < 0).any():  # pragma: no cover
                raise ValueError(
                    "Population on the footprint grid has negative values."
                )
            (row_start, row_stop), (col_start, col_stop) = (
                (int(low), int(high)) for low, high in window.toranges()
            )
            values[row_start:row_stop, col_start:col_stop] = np.ma.filled(
                block.astype("float64"), np.nan
            )
        return values


@dataclass(frozen=True, slots=True)
class CellwisePopulation:
    """Read counts by measuring overlap on the population grid.

    Attributes:
        population: The open population raster.
        crs: The footprint coordinate system.
        transform: The transform of the north-up footprint grid.
    """

    population: DatasetReader
    crs: CRS
    transform: Affine

    def read_grid(self, shape: tuple[int, int], *, reprojecting: bool) -> np.ndarray:
        """Assign counts in batches of footprint cells.

        Args:
            shape: The footprint grid shape as rows and columns.
            reprojecting: Whether the footprint cells need coordinate conversion.

        Returns:
            A float64 array of counts on the footprint grid. Cells with no
            population data hold ``NaN``.

        Examples:
            >>> cellwise.read_grid((10, 10), reprojecting=True).shape  # doctest: +SKIP
            (10, 10)
        """
        values = np.full(shape, np.nan, dtype="float64")
        source = MaskedPopulationSource(self.population)
        converter = self.converter(for_cells=True) if reprojecting else None
        for window in BlockGrid(shape, _CELLWISE_BLOCK_SHAPE).windows():
            (row_start, row_stop), (col_start, col_stop) = (
                (int(start), int(stop)) for start, stop in window.toranges()
            )
            values[row_start:row_stop, col_start:col_stop] = self.read(
                window, source, converter
            )
        return values

    def read(
        self,
        window: Window,
        source: MaskedPopulationSource,
        converter: GeometryTransformer | None,
    ) -> np.ndarray:
        """Extract weighted source counts under each footprint cell.

        Args:
            window: The block of footprint cells.
            source: The population reader that passes along masked cells.
            converter: The converter from footprint to population coordinates, or
                None if the grids already share coordinates.

        Returns:
            Population totals in the footprint block's shape, with ``NaN``
            wherever no source cells with values touched the cell's interior.

        Raises:
            ValueError: If a computed count is negative or is not a finite number.
            CrsMismatchError: If a converted polygon is invalid.

        Examples:
            >>> cellwise.read(
            ...     Window(0, 0, 3, 2), source, converter
            ... ).shape  # doctest: +SKIP
            (2, 3)
        """
        (row_start, row_stop), (col_start, col_stop) = (
            (int(start), int(stop)) for start, stop in window.toranges()
        )
        rows, columns = np.meshgrid(
            np.arange(row_start, row_stop),
            np.arange(col_start, col_stop),
            indexing="ij",
        )
        # Compute both sides from absolute grid indices so shared cell edges
        # use the same coordinates, including at the edges of batches.
        transform = self.transform
        west = transform.c + columns.ravel() * transform.a
        east = transform.c + (columns.ravel() + 1) * transform.a
        north = transform.f + rows.ravel() * transform.e
        south = transform.f + (rows.ravel() + 1) * transform.e
        if converter is None:
            cells = shapely.box(west, south, east, north)
        else:
            rings = np.stack(
                (
                    np.column_stack((west, north)),
                    np.column_stack((east, north)),
                    np.column_stack((east, south)),
                    np.column_stack((west, south)),
                    np.column_stack((west, north)),
                ),
                axis=1,
            )
            cells = converter.transform_rectangles(rings)
            if not shapely.is_valid(cells).all():
                raise CrsMismatchError(
                    "The converted footprint contains an invalid cell. Convert "
                    "the footprint to the population CRS before assigning population."
                )
        features = gpd.GeoDataFrame(
            {_CELL_ID: np.arange(rows.size)},
            geometry=cells,
            crs=self.population.crs,
        )
        summary = (
            cast(
                "pd.DataFrame",
                exact_extract(
                    source,
                    features,
                    ["sum", "count"],
                    include_cols=_CELL_ID,
                    output="pandas",
                    strategy="raster-sequential",
                    max_cells_in_memory=MAX_CELLS_IN_MEMORY,
                ),
            )
            .set_index(_CELL_ID)
            .reindex(features[_CELL_ID])
        )
        supported = summary["count"].to_numpy(dtype="float64") > 0
        totals = summary["sum"].to_numpy(dtype="float64")
        valid = totals[supported]
        if not np.isfinite(valid).all() or (valid < 0).any():
            raise ValueError(
                "Population on the footprint grid has negative or non-finite values."
            )
        return np.where(supported, totals, np.nan).reshape(rows.shape)

    def converter(self, *, for_cells: bool = False) -> GeometryTransformer:
        """Create the converter used for the individual cells and the outline.

        Args:
            for_cells: True to avoid subdividing straight Web Mercator cell edges.

        Returns:
            A converter that approximates curved boundaries on the population grid.

        Examples:
            >>> alignment.converter().tolerance  # doctest: +SKIP
            1e-06
        """
        size = cell_size(self.population)
        source = as_crs(self.crs, parameter="source")
        target = as_crs(self.population.crs, parameter="target")
        # These two CRSs share straight meridians and parallels. Midpoint
        # checks still detect a jump across the edge of the projection.
        straight_cells = for_cells and (
            (source == _WGS84 and target == _WEB_MERCATOR)
            or (source == _WEB_MERCATOR and target == _WGS84)
        )
        return GeometryTransformer(
            Transformer.from_crs(source, target, always_xy=True),
            _REPROJECT_CELL_FRACTION * size,
            LongitudeCircle.from_crs(target, parameter="target"),
            max_segment_length=None if straight_cells else size,
            measure_from_segment=True,
        )

    def outline(self, footprint: BaseGeometry) -> BaseGeometry:
        """Draw the outline of the full footprint on the population grid.

        Args:
            footprint: The entire footprint polygon in the footprint CRS.

        Returns:
            The converted outline, with points added where edges curve.

        Raises:
            CrsMismatchError: If the converted outline is invalid.

        Examples:
            >>> from shapely.geometry import box
            >>> alignment.outline(box(0, 0, 1, 1)).geom_type  # doctest: +SKIP
            'Polygon'
        """
        converted = self.converter().transform(footprint)
        if not converted.is_valid:
            raise CrsMismatchError(
                "The converted footprint has an invalid outline. Convert "
                "the footprint to the population CRS before assigning population."
            )
        return converted
