"""Read a population raster, block by block, on the cells of a footprint grid."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from rasterio.enums import Resampling
from rasterio.errors import CRSError
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds
from rasterio.windows import transform as window_transform

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from affine import Affine
    from rasterio import CRS
    from rasterio.io import DatasetReader

_DEFAULT_BLOCK_SHAPE = (256, 256)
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

        The block's edges are moved into the population coordinate system and
        cut to the population raster, then measured in population cells.

        Args:
            window: A block of footprint cells.

        Returns:
            About how many population cells sit under the block. Zero if the
            block is entirely off the population raster. Infinity is never
            returned: if the edges cannot be moved into the population
            coordinate system, the whole population raster is counted.

        Examples:
            >>> aligned.source_cells(Window(0, 0, 10, 10))  # doctest: +SKIP
            400.0
        """
        left, bottom, right, top = window_bounds(window, self.transform)
        if self.population.crs != self.crs:
            try:
                left, bottom, right, top = transform_bounds(
                    self.crs,
                    self.population.crs,
                    left,
                    bottom,
                    right,
                    top,
                    densify_pts=21,
                )
            except CRSError:  # pragma: no cover
                return float(self.population.width * self.population.height)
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
