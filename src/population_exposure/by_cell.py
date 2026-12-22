"""Break each footprint's population down by the grid cells it covers.

A common job is to share the weather in each grid cell, such as heat or rain,
among the regions it touches. That needs the people in each region and each
grid cell. This module cuts each footprint along the cell edges of
``sum_population_to_grid``, or of a grid the caller passes in, and counts each
piece the way ``assign_population`` counts a footprint. So a footprint's rows
add up to its ``assign_population`` total, and the labels merge exactly with
the grid table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from os import PathLike
from typing import TYPE_CHECKING, Literal, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from exactextract import exact_extract
from exactextract.feature import Feature, FeatureSource
from rasterio.io import DatasetReader

from population_exposure._assignment_kinds import AssignmentOptions
from population_exposure._coverage import (
    MAX_CELLS_IN_MEMORY,
    MaskedPopulationSource,
    RasterCoverage,
)
from population_exposure._crs import AntimeridianSplitter
from population_exposure._data_array import (
    _SPACING_TOLERANCE,
    _axis,
    _grid_dimensions,
    _read_crs,
    _stored_transform,
    _transform,
)
from population_exposure._errors import PartialCoverageError
from population_exposure._geodesic import SurfaceCoverage
from population_exposure._vector_checks import (
    _ROW_ID,
    COVERAGE_COMPLETE_COLUMN,
    COVERAGE_FRACTION_COLUMN,
    DATA_COMPLETE_COLUMN,
    DATA_FRACTION_COLUMN,
    FeatureAudit,
)
from population_exposure.grid_sum import (
    _GRID_MEMORY_BUDGET,
    GridOptions,
    LongitudeRange,
    _CellLayout,
)
from population_exposure.vector import _PreparedFootprints

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator, Mapping

    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

# The pieces of a footprint must add up to its area on the grid to within this
# share of that area. Cutting keeps every bit of area, so a bigger gap means
# something went wrong.
_SELF_CHECK_TOLERANCE = 1e-6

# Read the raster once, block by block, and measure every piece on each
# block. With many small pieces this is several times quicker than reading
# the raster again for each piece.
_STRATEGY = "raster-sequential"
# About how many bytes laying out one column or row of cells takes, counting
# the working copies made along the way.
_BYTES_PER_AXIS_CELL = 64


class _PieceFeature(Feature):
    """One piece, handed to exactextract as well-known binary (WKB).

    Attributes:
        number: The piece's position, returned as its ``_ROW_ID``.
        wkb: The piece's shape as WKB.
    """

    number: int
    wkb: bytes

    def __init__(self, number: int, wkb: bytes) -> None:
        """Remember the piece.

        Args:
            number: The piece's position.
            wkb: The piece's shape as WKB.

        Examples:
            >>> _PieceFeature(3, shapely.to_wkb(shapely.box(0, 0, 1, 1))).number
            3
        """
        Feature.__init__(self)
        self.number = number
        self.wkb = wkb

    def geometry(self) -> bytes:
        """Return the shape.

        Returns:
            bytes: The shape as WKB.

        Examples:
            >>> _PieceFeature(0, b"wkb").geometry()
            b'wkb'
        """
        return self.wkb

    def get(self, name: str) -> int:
        """Return the piece's position, the only field it has.

        Args:
            name: The field name, always ``_ROW_ID``.

        Returns:
            int: The piece's position.

        Examples:
            >>> _PieceFeature(3, b"wkb").get(_ROW_ID)
            3
        """
        return self.number

    def fields(self) -> list[str]:
        """List the piece's fields.

        Returns:
            list[str]: Just ``_ROW_ID``.

        Examples:
            >>> _PieceFeature(3, b"wkb").fields() == [_ROW_ID]
            True
        """
        return [_ROW_ID]


class _PieceSource(FeatureSource):
    """Hand pieces to exactextract as WKB.

    GeoPandas hands each shape over as GeoJSON built in Python, which takes
    most of the time when there are many small pieces. WKB is made for all
    the pieces at once.

    Attributes:
        wkbs: Each piece's shape as WKB.
        wkt: The coordinate system, as WKT.
    """

    wkbs: np.ndarray
    wkt: str

    def __init__(self, shapes: np.ndarray, wkt: str) -> None:
        """Turn the pieces into WKB.

        Args:
            shapes: The pieces.
            wkt: Their coordinate system, as WKT.

        Examples:
            >>> _PieceSource(np.array([shapely.box(0, 0, 1, 1)]), "").count()
            1
        """
        super().__init__()
        self.wkbs = shapely.to_wkb(shapes)
        self.wkt = wkt

    def count(self) -> int:
        """Count the pieces.

        Returns:
            int: The number of pieces.

        Examples:
            >>> _PieceSource(np.array([]), "").count()
            0
        """
        return len(self.wkbs)

    def __iter__(self) -> Iterator[_PieceFeature]:
        """Hand over the pieces in order.

        Yields:
            _PieceFeature: Each piece, numbered from 0.

        Examples:
            >>> [
            ...     f.number
            ...     for f in _PieceSource(np.array([shapely.box(0, 0, 1, 1)]), "")
            ... ]
            [0]
        """
        for number, wkb in enumerate(self.wkbs):
            yield _PieceFeature(number, wkb)

    def srs_wkt(self) -> str:
        """Return the coordinate system.

        Returns:
            str: The coordinate system, as WKT.

        Examples:
            >>> _PieceSource(np.array([]), "WKT").srs_wkt()
            'WKT'
        """
        return self.wkt


@dataclass(frozen=True, slots=True)
class _Edges:
    """The cell edges along one direction of the grid, in increasing order.

    Attributes:
        edges: Every edge, from the smallest to the largest. Stretch ``i`` runs
            from ``edges[i]`` to ``edges[i + 1]``.
        cell: The cell column or row of each stretch, or -1 for a stretch that
            belongs to no cell, such as the gap between the two ends of a
            regional grid that wraps around the date line.
    """

    edges: np.ndarray
    cell: np.ndarray

    @classmethod
    def build(
        cls,
        low: np.ndarray,
        high: np.ndarray,
        cell: np.ndarray,
        *,
        start: float,
        stop: float,
    ) -> _Edges:
        """Line up the stretches of cells, cut to the population raster.

        Args:
            low: Where each stretch of cell begins.
            high: Where each stretch ends. Stretches must not overlap, apart
                from rounding.
            cell: The cell each stretch belongs to.
            start: The raster's low edge in this direction.
            stop: The raster's high edge.

        Returns:
            _Edges: The stretches in order, with any gaps between them marked.

        Examples:
            >>> edges = _Edges.build(
            ...     np.array([2.0, 0.0]),
            ...     np.array([3.0, 1.0]),
            ...     np.array([1, 0]),
            ...     start=0.5,
            ...     stop=4.0,
            ... )
            >>> edges.edges.tolist(), edges.cell.tolist()
            ([0.5, 1.0, 2.0, 3.0], [0, -1, 1])
        """
        low = np.clip(np.asarray(low, dtype="float64"), start, stop)
        high = np.clip(np.asarray(high, dtype="float64"), start, stop)
        keep = high > low
        if not keep.any():
            return cls(np.array([start, stop]), np.array([-1]))
        order = np.argsort(low[keep], kind="stable")
        low, high, cell = low[keep][order], high[keep][order], cell[keep][order]
        edges = [float(low[0])]
        cells: list[int] = []
        for position, end in enumerate(high):
            cells.append(int(cell[position]))
            following = low[position + 1] if position + 1 < len(low) else end
            # Stretches that meet, give or take rounding, share one edge.
            if following - end > 1e-9:
                edges.append(float(end))
                cells.append(-1)
            edges.append(float(following))
        return cls(np.array(edges), np.array(cells, dtype=np.int64))

    def span(self, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the stretches that reach from ``low`` to ``high``.

        Args:
            low: The low end of each range.
            high: The high end of each range.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: The first stretch of each
            range, and one past its last stretch. Each range gets at least one.

        Examples:
            >>> edges = _Edges(np.array([0.0, 1.0, 2.0, 3.0]), np.array([0, 1, 2]))
            >>> first, stop = edges.span(np.array([1.0, 0.5]), np.array([2.0, 2.5]))
            >>> first.tolist(), stop.tolist()
            ([1, 0], [2, 3])
        """
        count = len(self.cell)
        first = np.clip(
            np.searchsorted(self.edges, low, side="right") - 1, 0, count - 1
        )
        stop = np.clip(np.searchsorted(self.edges, high, side="left"), first + 1, count)
        return first, stop


@dataclass(frozen=True, slots=True)
class CellGrid:
    """The grid cells that footprints are broken down into.

    Attributes:
        x_name: The name of the column that labels the cell columns.
        y_name: The name of the column that labels the cell rows.
        x_labels: The label of each cell column, from the smallest to the largest.
        y_labels: The label of each cell row, from north to south.
        x_low: Where each stretch of cell column begins, in raster units.
        x_high: Where each stretch of cell column ends.
        x_cell: The cell column of each stretch.
        y_low: Where each cell row begins.
        y_high: Where each cell row ends.
        details: What goes in the result's ``population_grid`` attribute.
    """

    x_name: Hashable
    y_name: Hashable
    x_labels: np.ndarray
    y_labels: np.ndarray
    x_low: np.ndarray
    x_high: np.ndarray
    x_cell: np.ndarray
    y_low: np.ndarray
    y_high: np.ndarray
    details: Mapping[str, object]

    @classmethod
    def from_cell_size(cls, raster: DatasetReader, options: GridOptions) -> CellGrid:
        """Lay out the same grid that ``sum_population_to_grid`` builds.

        The edges and labels come from the same code, so the two tables
        merge with an exact match.

        Args:
            raster: The open population raster, in longitude and latitude.
            options: The cell size and longitude range.

        Returns:
            CellGrid: The grid, with the date-line column split into its two
            stretches, one at each end of the raster.

        Raises:
            ValueError: If the cells are too small to lay out around the world
                within the memory budget.

        Note:
            The grid layout raises ``ValueError`` for a raster that is not in
            longitude and latitude degrees with Greenwich as its prime
            meridian, as ``sum_population_to_grid`` does.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     CellGrid.from_cell_size(raster, GridOptions(cell_size=0.25))
        """
        # The layout covers every column and row around the world, however
        # small the footprints, so very small cells would run out of memory.
        cells_around = 360.0 / options.cell_size + 180.0 / options.cell_size
        if cells_around * _BYTES_PER_AXIS_CELL > _GRID_MEMORY_BUDGET:
            raise ValueError(
                f"A grid of {options.cell_size:g}-degree cells is too fine to lay "
                "out around the whole world within the 1 GiB memory budget. Use a "
                "larger number, or pass a DataArray grid that covers only the "
                "area you need."
            )
        layout = _CellLayout.for_raster(raster, options)
        west, _, east, _ = layout.raster_bounds
        lows, highs, cells = cls._wrap(layout.longitudes.edges, west=west, east=east)
        return cls(
            x_name="longitude",
            y_name="latitude",
            x_labels=layout.longitudes.centers,
            y_labels=layout.latitudes.centers,
            x_low=lows,
            x_high=highs,
            x_cell=cells,
            y_low=layout.latitudes.edges[:, 0],
            y_high=layout.latitudes.edges[:, 1],
            details={
                "cell_size": options.cell_size,
                "longitude_range": options.longitude_range.value,
            },
        )

    @classmethod
    def from_data_array(cls, raster: DatasetReader, array: xr.DataArray) -> CellGrid:
        """Lay out the grid of an xarray ``DataArray``, such as a day of weather.

        Only the array's layout is used, never its values. The cell edges come
        from the grid's checked origin and cell size, read the way
        ``assign_population`` reads a DataArray footprint. The labels are the
        array's own coordinate values, so the result merges with the array's
        table without rounding.

        Args:
            raster: The open population raster, in longitude and latitude.
            array: A two-dimensional DataArray with a ``spatial_ref``
                coordinate and evenly spaced centers, ``x`` growing and ``y``
                shrinking, as ``assign_population`` requires of a DataArray
                footprint.

        Returns:
            CellGrid: The grid, with each column moved onto the raster's range
            of longitudes.

        Raises:
            ValueError: If the array breaks one of the rules above, is not in
                the population raster's coordinate system, or spans more than
                one full turn of longitude.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     CellGrid.from_data_array(raster, era5.isel(time=0))
        """
        # The same rules as sum_population_to_grid: longitude and latitude in
        # degrees, Greenwich as the prime meridian, and north at the top.
        _CellLayout.for_raster(raster, GridOptions(cell_size=360.0))
        try:
            y_name, x_name = _grid_dimensions(array)
            crs = _read_crs(array)
            x_axis = _axis(array, x_name)
            y_axis = _axis(array, y_name)
            for axis, grows in ((x_axis, True), (y_axis, False)):
                step = axis.step()
                if step is not None and step != 0 and (step < 0) == grows:
                    raise ValueError(
                        f"The grid DataArray's {x_name!r} values must grow from "
                        f"west to east and its {y_name!r} values must shrink from "
                        "north to south. Sort it first, for example with "
                        f"grid.sortby({str(x_name)!r}).sortby({str(y_name)!r}, "
                        "ascending=False)."
                    )
            # A grid with one row or one column gets its cell size from the
            # GeoTransform stored with it, as a DataArray footprint does.
            transform = _transform(x_axis, y_axis, _stored_transform(array))
        except ValueError as error:
            # The DataArray checks talk about a footprint, so say "grid".
            message = (
                str(error)
                .replace("footprint DataArray", "grid DataArray")
                .replace("A raster footprint", "A grid")
                .replace("footprint.", "grid.")
                .replace("footprint = footprint", "grid = grid")
            )
            raise ValueError(message) from error
        x_step, y_step = float(transform.a), float(transform.e)
        if crs != raster.crs:
            raise ValueError(
                "The grid DataArray must use the population raster's coordinate "
                f"system, {raster.crs.to_string()}, but it uses "
                f"{crs.to_string()}."
            )
        # The edges come from the checked origin and cell size, not from the
        # centers, which float32 storage can round by more than the allowance
        # at the raster's edge.
        x_edges = transform.c + np.arange(len(x_axis.centers) + 1) * x_step
        y_edges = transform.f + np.arange(len(y_axis.centers) + 1) * y_step
        # Coordinates stored as float32 can make a whole-world grid look a hair
        # wider or narrower than 360 degrees. Within the spacing check's own
        # allowance, it is one full turn, so end it exactly one turn after it
        # starts. Otherwise a narrow one would leave a sliver at the seam.
        # Centers rounded in storage can also shift the worked-out span by
        # about one storage step at each end, as the spacing check allows.
        allowance = _SPACING_TOLERANCE * abs(x_step) + 2 * x_axis.rounding
        overshoot = x_edges[-1] - x_edges[0] - 360.0
        if overshoot > allowance:
            raise ValueError(
                "The grid DataArray spans more than 360 degrees of longitude, so "
                "some of its cells would cover the same ground."
            )
        if abs(overshoot) <= allowance:
            x_edges[-1] = x_edges[0] + 360.0
        west, _, east, _ = raster.bounds
        lows, highs, cells = cls._wrap(
            np.column_stack([x_edges[:-1], x_edges[1:]]), west=west, east=east
        )
        return cls(
            x_name=x_name,
            y_name=y_name,
            x_labels=array.coords[x_name].to_numpy(),
            y_labels=array.coords[y_name].to_numpy(),
            x_low=lows,
            x_high=highs,
            x_cell=cells,
            y_low=y_edges[1:],
            y_high=y_edges[:-1],
            details={
                "x_dimension": x_name,
                "y_dimension": y_name,
                "cell_width": x_step,
                "cell_height": -y_step,
            },
        )

    @staticmethod
    def _wrap(
        edges: np.ndarray, *, west: float, east: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Move cell columns onto the raster's range of longitudes.

        Each column is moved by whole turns so it starts within one turn east
        of the raster's west edge. A column that then runs past the end of that
        turn is split, and its eastern part is moved back to the west edge.
        The column that ends at the end of the turn keeps any tiny overhang of
        the raster past it, which comes from rounding.

        Args:
            edges: The west and east edge of every column, in degrees.
            west: The raster's west edge.
            east: The raster's east edge.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: The start, end
            and column number of each stretch.

        Examples:
            >>> lows, highs, cells = CellGrid._wrap(
            ...     np.array([[179.5, 180.5], [-179.5, 179.5]]),
            ...     west=-180.0,
            ...     east=180.0,
            ... )
            >>> lows.tolist(), highs.tolist(), cells.tolist()
            ([179.5, -179.5, -180.0], [180.0, 179.5, -179.5], [0, 1, 0])
        """
        seam = west + 360.0
        low = edges[:, 0].astype("float64")
        span = np.minimum(edges[:, 1] - low, 360.0)
        low = low - 360.0 * np.floor((low - west) / 360.0)
        high = low + span
        column = np.arange(len(edges), dtype=np.int64)
        crosses = high > seam + 1e-9
        lows = np.concatenate([low, np.full(int(crosses.sum()), west)])
        highs = np.concatenate([np.where(crosses, seam, high), high[crosses] - 360.0])
        cells = np.concatenate([column, column[crosses]])
        highs = np.where(
            np.isclose(highs, seam, rtol=0.0, atol=1e-9), max(seam, east), highs
        )
        keep = highs > lows
        return lows[keep], highs[keep], cells[keep]

    def outline(self) -> BaseGeometry:
        """Return the area the grid covers, in the population raster's units.

        Returns:
            BaseGeometry: A rectangle, or two when the grid wraps around the
            end of the raster's range of longitudes.

        Examples:
            >>> grid.outline().bounds  # doctest: +SKIP
            (-180.0, -90.0, 180.0, 90.0)
        """
        # Join columns that touch into one stretch first, so a fine grid gives
        # one or two rectangles, not one per column.
        order = np.argsort(self.x_low, kind="stable")
        lows, highs = self.x_low[order], self.x_high[order]
        reach = np.maximum.accumulate(highs)
        starts = np.flatnonzero(np.r_[True, lows[1:] > reach[:-1] + 1e-9])
        boxes = shapely.box(
            lows[starts],
            self.y_low.min(),
            np.maximum.reduceat(highs, starts),
            self.y_high.max(),
        )
        outline: BaseGeometry = shapely.union_all(boxes)
        return outline


@dataclass(frozen=True, slots=True)
class _Pieces:
    """Footprints cut along the cell edges, with one piece per footprint and cell.

    Attributes:
        owner: The footprint row each piece came from.
        row: The cell row of each piece, counting from the north.
        column: The cell column of each piece, counting from the smallest label.
        shapes: The pieces, in the population raster's coordinate system.
    """

    owner: np.ndarray
    row: np.ndarray
    column: np.ndarray
    shapes: np.ndarray

    @classmethod
    def cut(
        cls, geometries: np.ndarray, grid: CellGrid, raster: DatasetReader
    ) -> _Pieces:
        """Cut each footprint along the cell edges until each piece fits one cell.

        Each shape is cut in two at the middle cell edge of the cells it
        reaches, again and again, so a shape over ``n`` cells takes about
        ``log2(n)`` rounds of cuts. Only the part of each shape on both the
        grid and the population raster is kept.

        Args:
            geometries: One shape per footprint row, on the population grid.
            grid: The grid cells.
            raster: The open population raster.

        Returns:
            _Pieces: The pieces, in footprint order, then from north to south,
            then from the smallest label to the largest.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     _Pieces.cut(np.array([box(0, 0, 1, 1)]), grid, raster)
        """
        west, south, east, north = raster.bounds
        across = _Edges.build(
            grid.x_low, grid.x_high, grid.x_cell, start=west, stop=east
        )
        down = _Edges.build(
            grid.y_low,
            grid.y_high,
            np.arange(len(grid.y_labels)),
            start=south,
            stop=north,
        )
        owner = np.arange(len(geometries), dtype=np.int64)
        # The stretches each piece may reach: first and stop along x, then y.
        reach = np.tile([0, len(across.cell), 0, len(down.cell)], (len(owner), 1))
        shapes = cls._clip(geometries, reach, across, down)
        found: list[tuple[np.ndarray, np.ndarray]] = []
        while len(shapes):
            keep = shapely.area(shapes) > 0
            owner, shapes, reach = owner[keep], shapes[keep], reach[keep]
            # Leave out the stretches a piece does not reach.
            bounds = shapely.bounds(shapes).reshape(-1, 4)
            for axis, edges in ((0, across), (2, down)):
                first, stop = edges.span(bounds[:, axis // 2], bounds[:, axis // 2 + 2])
                reach[:, axis] = np.maximum(reach[:, axis], first)
                reach[:, axis + 1] = np.maximum(
                    np.minimum(reach[:, axis + 1], stop), reach[:, axis] + 1
                )
            size = reach[:, [1, 3]] - reach[:, [0, 2]]
            done = (size == 1).all(axis=1)
            found.append(
                (np.column_stack([owner, reach[:, [2, 0]]])[done], shapes[done])
            )
            owner, shapes, reach, size = (
                owner[~done],
                shapes[~done],
                reach[~done],
                size[~done],
            )
            # Cut the longer way, at the middle edge, into a low and a high half.
            axis = np.where(size[:, 0] >= size[:, 1], 0, 2)
            rows = np.arange(len(owner))
            middle = (reach[rows, axis] + reach[rows, axis + 1]) // 2
            low, high = reach.copy(), reach.copy()
            low[rows, axis + 1] = middle
            high[rows, axis] = middle
            owner = np.concatenate([owner, owner])
            reach = np.concatenate([low, high])
            shapes = cls._clip(np.concatenate([shapes, shapes]), reach, across, down)
        where = np.concatenate(
            [np.empty((0, 3), dtype=np.int64)] + [f[0] for f in found]
        )
        pieces = np.concatenate([np.empty(0, dtype=object)] + [f[1] for f in found])
        owner, row, column = (
            where[:, 0],
            down.cell[where[:, 1]],
            across.cell[where[:, 2]],
        )
        keep = (row >= 0) & (column >= 0)
        return cls._tidy(owner[keep], row[keep], column[keep], pieces[keep])

    @staticmethod
    def _clip(
        shapes: np.ndarray, reach: np.ndarray, across: _Edges, down: _Edges
    ) -> np.ndarray:
        """Cut each shape to the rectangle of stretches it may reach.

        Args:
            shapes: The shapes.
            reach: The first and stop stretch along x, then along y, for each
                shape.
            across: The edges along x.
            down: The edges along y.

        Returns:
            numpy.ndarray: The cut shapes, which may be empty.

        Examples:
            >>> edges = _Edges(np.array([0.0, 1.0, 2.0]), np.array([0, 1]))
            >>> cut = _Pieces._clip(
            ...     np.array([shapely.box(0, 0, 2, 2)]),
            ...     np.array([[1, 2, 0, 2]]),
            ...     edges,
            ...     edges,
            ... )
            >>> cut[0].bounds
            (1.0, 0.0, 2.0, 2.0)
        """
        x, y = across.edges, down.edges
        clipped = np.empty(len(shapes), dtype=object)
        clipped[:] = [
            shapely.clip_by_rect(shape, x[x0], y[y0], x[x1], y[y1])
            for shape, (x0, x1, y0, y1) in zip(shapes, reach, strict=True)
        ]
        return clipped

    @classmethod
    def _tidy(
        cls, owner: np.ndarray, row: np.ndarray, column: np.ndarray, shapes: np.ndarray
    ) -> _Pieces:
        """Repair the pieces, join the ones in the same cell, and put them in order.

        Cutting can leave a piece that is not a valid shape, so those are
        repaired and only their polygon parts kept. A cell column that wraps
        around the end of the raster gets a piece at each end, and those two
        become one piece.

        Args:
            owner: The footprint row of each piece.
            row: The cell row of each piece.
            column: The cell column of each piece.
            shapes: The pieces.

        Returns:
            _Pieces: One piece per footprint and cell, in footprint order, then
            row, then column.

        Examples:
            >>> pieces = _Pieces._tidy(
            ...     np.array([0, 0]),
            ...     np.array([0, 0]),
            ...     np.array([1, 1]),
            ...     np.array([shapely.box(0, 0, 1, 1), shapely.box(5, 0, 6, 1)]),
            ... )
            >>> pieces.shapes[0].geom_type, pieces.shapes[0].area
            ('MultiPolygon', 2.0)
        """
        polygons = np.isin(shapely.get_type_id(shapes), [3, 6])
        for position in np.flatnonzero(~polygons | ~shapely.is_valid(shapes)):
            shapes[position] = shapely.MultiPolygon(
                AntimeridianSplitter._polygonal_parts(
                    shapely.make_valid(shapes[position])
                )
            )
        keep = shapely.area(shapes) > 0
        order = np.lexsort((column[keep], row[keep], owner[keep]))
        key = np.column_stack([owner, row, column])[keep][order]
        shapes = shapes[keep][order]
        new = np.ones(len(key), dtype=bool)
        new[1:] = (np.diff(key, axis=0) != 0).any(axis=1)
        starts = np.flatnonzero(new)
        stops = np.append(starts[1:], len(key))[: len(starts)]
        for first, stop in zip(starts, stops, strict=True):
            if stop - first > 1:
                shapes[first] = shapely.MultiPolygon(
                    list(shapely.get_parts(shapes[first:stop]))
                )
        return cls(key[starts, 0], key[starts, 1], key[starts, 2], shapes[starts])

    def check_area(self, expected: np.ndarray, pixel_area: float) -> None:
        """Make sure each footprint's pieces add up to its area on the grid.

        Args:
            expected: Each footprint's area on both the grid and the raster.
            pixel_area: The area of one population pixel.

        Raises:
            RuntimeError: If a footprint's pieces differ from its area by more
                than ``_SELF_CHECK_TOLERANCE`` of that area, or of a pixel for
                a footprint smaller than a pixel.

        Examples:
            >>> pieces = _Pieces._tidy(
            ...     np.array([0]),
            ...     np.array([0]),
            ...     np.array([0]),
            ...     np.array([shapely.box(0, 0, 1, 1)]),
            ... )
            >>> pieces.check_area(np.array([1.0]), 1.0)
        """
        added = np.bincount(
            self.owner, weights=shapely.area(self.shapes), minlength=len(expected)
        )
        allowed = _SELF_CHECK_TOLERANCE * np.maximum(expected, pixel_area)
        wrong = np.flatnonzero(np.abs(added - expected) > allowed)
        if len(wrong):
            first = int(wrong[0])
            raise RuntimeError(
                "The pieces of a footprint do not add up to its area: row "
                f"position {first} has {added[first]:.12g} in its pieces but "
                f"{expected[first]:.12g} in total. Please report this as a bug."
            )

    def measure(self, raster: DatasetReader) -> tuple[np.ndarray, np.ndarray]:
        """Count each piece the way ``assign_population`` counts a footprint.

        Args:
            raster: The open population raster.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: Each piece's population, or
            ``NaN`` where it has no pixels with data, and its count of pixels
            with data, in whole and partial pixels.

        Examples:
            >>> pieces.measure(raster)  # doctest: +SKIP
            (array([10.]), array([1.]))
        """
        if not len(self.shapes):
            return np.zeros(0), np.zeros(0)
        summary = exact_extract(
            MaskedPopulationSource(raster),
            _PieceSource(self.shapes, raster.crs.to_wkt()),
            ["sum", "count"],
            include_cols=_ROW_ID,
            output="pandas",
            strategy=_STRATEGY,
            max_cells_in_memory=MAX_CELLS_IN_MEMORY,
        )
        return FeatureAudit.ordered_totals(
            cast("pd.DataFrame", summary),
            expected_rows=len(self.shapes),
            spatial_coverage=np.ones(len(self.shapes)),
        )


def _inside_grid(
    geometries: np.ndarray, outline: BaseGeometry, raster: DatasetReader
) -> np.ndarray:
    """Say which footprints lie inside a grid that may cover part of the globe.

    Args:
        geometries: One shape per footprint, on the population grid.
        outline: The area the grid covers.
        raster: The open population raster.

    Returns:
        numpy.ndarray: True for each footprint with some area inside the grid
        and none outside it, apart from the gap the population raster allows
        at its edges.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _inside_grid(np.array([box(0, 0, 3, 1)]), box(2, 0, 3, 1), raster)
        array([False])
    """
    gap = RasterCoverage(raster).gap_distance()
    allowed = shapely.buffer(outline, gap, join_style="mitre")
    within = np.asarray(shapely.covers(allowed, geometries), dtype=bool)
    return within & (shapely.area(shapely.intersection(geometries, outline)) > 0)


def _require_footprint_shapes(footprint: object) -> gpd.GeoDataFrame:
    """Make sure the footprint is a GeoDataFrame, and say what to do if not.

    Args:
        footprint: The footprint given to ``assign_population_by_cell``.

    Returns:
        geopandas.GeoDataFrame: The same footprint.

    Raises:
        TypeError: If the footprint is a raster, a plain table, or anything
            else that is not a GeoDataFrame.
        ValueError: If two footprint rows share an index label, so their rows
            in the result could not be told apart.

    Examples:
        >>> _require_footprint_shapes(xr.DataArray([[1.0]]))
        Traceback (most recent call last):
        ...
        TypeError: assign_population_by_cell needs map shapes, but the footprint is already a grid. Use assign_population to add population to its cells, or sum_population_to_grid to build a table of people per grid cell.
    """
    if isinstance(footprint, gpd.GeoDataFrame):
        if not footprint.index.is_unique:
            repeated = footprint.index[footprint.index.duplicated()].unique()[:5]
            raise ValueError(
                "Each footprint row needs its own index label, because the "
                "result labels every row with it. These labels repeat: "
                f"{', '.join(repr(label) for label in repeated)}. Give each row "
                "its own label, for example with footprint.reset_index(), or "
                "dissolve rows that belong together first."
            )
        return footprint
    if isinstance(footprint, (DatasetReader, xr.DataArray, xr.Dataset, str, PathLike)):
        raise TypeError(
            "assign_population_by_cell needs map shapes, but the footprint is "
            "already a grid. Use assign_population to add population to its "
            "cells, or sum_population_to_grid to build a table of people per "
            "grid cell."
        )
    if isinstance(footprint, pd.DataFrame):
        raise TypeError(
            "assign_population_by_cell does not accept a plain table. To add "
            "population to a table of grid cells, merge it with the output of "
            "sum_population_to_grid(). See the documentation for an example."
        )
    raise TypeError("footprint must be a GeoDataFrame of polygons.")


def assign_population_by_cell(
    footprint: gpd.GeoDataFrame,
    population: PopulationSource,
    *,
    grid: float | xr.DataArray,
    longitude_range: LongitudeRange | str | None = None,
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
) -> pd.DataFrame:
    """Break each footprint's population down by the grid cells it covers.

    This is ``assign_population`` for map shapes, broken down by grid cell. It
    answers "how many people in each region live in each grid cell?", which is
    what you need to share a grid of weather or climate data, such as heat or
    rain, among regions that cross cell edges. You never cut the shapes with
    the grid yourself.

    Each footprint is cut along the grid's cell edges, and each piece is
    counted the way ``assign_population`` counts a footprint: each population
    pixel adds to the piece in proportion to how much of the pixel the piece
    covers. So:

    * a footprint's rows add up to its ``assign_population`` total, to within
      about one millionth of the total, and
    * for footprints that cover an area without overlapping, the rows for one
      cell add up to that cell in ``sum_population_to_grid``, to within about
      one millionth.

    You always say which grid to use, in one of two ways:

    * ``grid=0.25``, a cell size in degrees. The cells and their
      ``longitude`` and ``latitude`` labels are exactly those of
      ``sum_population_to_grid`` with that ``cell_size`` and
      ``longitude_range``, so the result merges with a grid table, such as a
      day of weather data, without rounding.
    * ``grid=data``, one layer of the gridded data itself, such as one day of
      a weather field in an xarray ``DataArray``. Grids don't all number their
      cells the same way. ERA5 and ``sum_population_to_grid`` put cell centers
      on whole multiples of the cell size, but GPWv4's coarse grids put cell
      edges there, and many climate model grids center their half-degree cells
      on .25 and .75. Passing the data matches any of them: the cells come from
      its coordinates, and the labels are its own coordinate values under its
      own dimension names. A grid that covers only part of the globe is
      allowed. Footprint area outside it is treated like area outside the
      population raster.

    Shares are measured on the flat grid of longitude and latitude degrees,
    not on the ground.

    The options work as in ``assign_population`` for map shapes, and have the
    same defaults. The population raster must also use longitude and latitude
    in degrees, with Greenwich as its prime meridian, as for
    ``sum_population_to_grid``.

    Args:
        footprint: A GeoDataFrame of polygons. Rasters, xarray arrays and plain
            tables are refused, because they are grids already.
        population: A path to a population-count GeoTIFF, a ``PopulationGrid``,
            or a catalog choice such as ``"worldpop-global-1km:2020"``.
        grid: Required. The cells to split each footprint into, given one
            of two ways:

            * A number, such as ``0.25``: square cells that many degrees wide,
              covering the world and labeled by their centers, the same cells
              ``sum_population_to_grid`` makes.
            * Your gridded data itself, as an xarray ``DataArray``, such as a
              day of temperatures: its own cells and labels, so each row lines
              up with one of its cells. Only the layout is used, not the
              values. It needs what ``assign_population`` needs from a
              ``DataArray``: two dimensions, such as ``longitude`` and
              ``latitude``, evenly spaced, with longitude growing and latitude
              shrinking, and a ``spatial_ref`` coordinate in the population
              raster's map system. Its longitudes may run from -180 to 180 or
              from 0 to 360, and the rows keep the grid's own labels.
        longitude_range: Only for a number ``grid``. Which range of numbers
            the longitudes run through, as a ``LongitudeRange`` choice or its
            text value. See ``sum_population_to_grid``. Leave it out for
            ``STARTS_AT_MINUS_180``.
        population_column: Name of the population column.
        antimeridian: ``"error"`` to refuse shapes that cross the date line
            without being split, or ``"split"`` to fix them for the
            calculation, as in ``assign_population``.
        allow_overlaps: True to allow polygons that overlap each other.
        allow_reprojection: True to convert the footprint shapes to the
            population raster's coordinate system.
        allow_partial_coverage: True to allow footprints that reach outside
            the population raster. The two coverage columns are then added.
        allow_missing_population_data: True to allow a footprint with no
            population values anywhere under it. Its rows then hold ``NaN``.

    Returns:
        pandas.DataFrame: One row for each footprint and each grid cell it
        covers with some area, including rows with 0 people and rows with no
        population data. A footprint the raster does not reach at all has no
        rows. Rows run in footprint order, then from north to south, then from
        the smallest longitude to the largest. The columns are:

        * the index: the footprint's own index label, repeated for each of its
          cells. ``result.join(footprint.drop(columns="geometry"))`` brings
          back its other columns.
        * ``longitude`` and ``latitude``: the cell's labels. With a DataArray
          ``grid``, its own dimension names and coordinate values.
        * ``population`` (or ``population_column``): the people in the part of
          the footprint inside that cell. ``NaN`` when that part has no
          population data at all, because missing is never zero.
        * ``population_data_fraction``: the share, from 0 to 1, of that part's
          area on the population raster that has population data.
        * ``population_data_complete``: True when that share is 1.
        * ``population_coverage_fraction`` and ``population_coverage_complete``:
          only with ``allow_partial_coverage=True``. They describe the whole
          footprint, as in ``assign_population``, and are repeated on each of
          its rows.

        The table's ``attrs`` hold ``population_source``, ``population_grid``
        (the ``cell_size`` and ``longitude_range`` used, or for a DataArray
        ``grid`` its dimension names and cell sizes) and ``population_assignment``.

    Raises:
        TypeError: If the population is a table. A footprint that is not a
            GeoDataFrame, or a ``grid`` that is neither a number nor a
            DataArray, also raises ``TypeError``.
        ValueError: If ``population_column`` clashes with a label column. An
            option, a ``grid`` or a population raster that cannot be used also
            raises ``ValueError``, and so does a DataArray ``grid`` together
            with ``longitude_range``.
        PartialCoverageError: If a footprint reaches outside a DataArray
            ``grid`` and partial coverage was not allowed.

    Note:
        The same checks as ``assign_population`` can raise
        ``population_exposure.CrsMismatchError``,
        ``population_exposure.PartialCoverageError`` and
        ``population_exposure.MissingPopulationDataError``.

    Examples:
        >>> import geopandas as gpd
        >>> from shapely.geometry import box
        >>> import population_exposure as pe
        >>> regions = gpd.GeoDataFrame(
        ...     {"name": ["a"]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
        ... )
        >>> by_cell = pe.assign_population_by_cell(  # doctest: +SKIP
        ...     regions, "landscan-global:2024", grid=0.25
        ... )
        >>> by_cell.join(regions[["name"]]).head()  # doctest: +SKIP
        >>> weather = xr.open_dataarray("t2m.nc").isel(time=0)  # doctest: +SKIP
        >>> pe.assign_population_by_cell(  # doctest: +SKIP
        ...     regions, "landscan-global:2024", grid=weather
        ... )
        >>> pe.assign_population_by_cell(regions[["name"]], "world.tif", grid=0.25)
        Traceback (most recent call last):
        ...
        TypeError: assign_population_by_cell does not accept a plain table. To add population to a table of grid cells, merge it with the output of sum_population_to_grid(). See the documentation for an example.
    """
    shapes = _require_footprint_shapes(footprint)
    if isinstance(population, pd.DataFrame):
        raise TypeError("Vector footprints require a population raster, not a table.")
    options = AssignmentOptions(
        population_column=population_column,
        antimeridian=antimeridian,
        allow_overlaps=allow_overlaps,
        allow_reprojection=allow_reprojection,
        allow_partial_coverage=allow_partial_coverage,
        allow_missing_population_data=allow_missing_population_data,
    )
    grid_options = _read_grid_choice(grid, longitude_range)
    label_names = (
        {"longitude", "latitude"}
        if grid_options is not None
        else {str(name) for name in cast("xr.DataArray", grid).dims}
    )
    if population_column in label_names:
        raise ValueError(
            f"population_column cannot be {population_column!r}, because that "
            "column holds the grid cell labels."
        )

    def lay_out(raster: DatasetReader) -> CellGrid:
        """Lay out the grid cells over the population raster.

        Args:
            raster: The open population raster.

        Returns:
            CellGrid: The cells of a cell size, or of a DataArray.

        Examples:
            >>> lay_out(raster)  # doctest: +SKIP
        """
        if grid_options is not None:
            return CellGrid.from_cell_size(raster, grid_options)
        return CellGrid.from_data_array(raster, cast("xr.DataArray", grid))

    with _PreparedFootprints.open(
        shapes,
        population,
        population_column=options.population_column,
        antimeridian=options.antimeridian,
        allow_overlaps=options.allow_overlaps,
        allow_reprojection=options.allow_reprojection,
        allow_partial_coverage=options.allow_partial_coverage,
        raster_check=lay_out,
    ) as prepared:
        reader = prepared.reader
        cells = lay_out(reader)
        shapes = np.empty(len(prepared.geometries), dtype=object)
        shapes[:] = prepared.geometries
        on_grid = np.ones(len(shapes), dtype=bool)
        # A cell size grid covers the whole globe. A DataArray may not.
        if grid_options is None:
            on_grid = _inside_grid(shapes, cells.outline(), reader)
            partial = ~on_grid
            if partial.any() and not options.allow_partial_coverage:
                count = int(partial.sum())
                labels = ", ".join(
                    repr(label) for label in prepared.source.index[partial][:5]
                )
                more = f", and {count - 5} more" if count > 5 else ""
                noun = "feature reaches" if count == 1 else "features reach"
                raise PartialCoverageError(
                    f"{count} footprint {noun} outside the grid: {labels}{more}. "
                    "The people there would have no cell to go in, so by default "
                    "the grid must cover every footprint. Use a grid that covers "
                    "the footprint, clip the shapes to the grid, or allow partial "
                    "coverage with allow_partial_coverage=True. That leaves out "
                    "the area outside the grid and adds the "
                    f"{COVERAGE_FRACTION_COLUMN!r} and "
                    f"{COVERAGE_COMPLETE_COLUMN!r} columns."
                )
        # The area of each footprint on both the grid and the raster. A
        # footprint with none has nothing to count.
        region = shapely.intersection(cells.outline(), shapely.box(*reader.bounds))
        on_both = shapely.area(shapely.intersection(shapes, region))
        off_grid = on_both <= 0.0
        pieces = _Pieces.cut(shapes, cells, reader)
        pieces.check_area(on_both, abs(reader.transform.determinant))
        people, counts = pieces.measure(reader)
        data = RasterCoverage(reader).data_fractions(counts, pieces.shapes)
        prepared.audit.require_population_data(
            prepared.audit.data_fractions(
                np.bincount(pieces.owner, weights=counts, minlength=len(shapes))
            ),
            allow_missing_population_data=options.allow_missing_population_data,
            outside=prepared.outside | off_grid,
        )
        covered = prepared.covered & on_grid
        surface = None
        if options.allow_partial_coverage:
            surface = SurfaceCoverage.fractions(
                prepared.geometries,
                reader,
                reader.crs,
                covered=covered,
                outside=prepared.outside | off_grid,
                inside=None if grid_options is not None else cells.outline(),
            )
        details = {
            **prepared.assignment_details(
                allow_missing_population_data=options.allow_missing_population_data
            ),
            "method": "exactextract_coverage_by_cell",
        }
    owner = pieces.owner
    columns: dict[Hashable, np.ndarray] = {
        cells.x_name: cells.x_labels[pieces.column],
        cells.y_name: cells.y_labels[pieces.row],
        options.population_column: people,
        DATA_FRACTION_COLUMN: data,
        DATA_COMPLETE_COLUMN: data == 1.0,
    }
    if surface is not None:
        columns[COVERAGE_FRACTION_COLUMN] = surface[owner]
        columns[COVERAGE_COMPLETE_COLUMN] = covered[owner]
    result = pd.DataFrame(columns, index=prepared.source.index[owner])
    result.attrs = {
        "population_assignment": details,
        "population_source": dict(prepared.population_metadata),
        "population_grid": dict(cells.details),
    }
    return result


def _read_grid_choice(
    grid: object, longitude_range: LongitudeRange | str | None
) -> GridOptions | None:
    """Check the ``grid`` and ``longitude_range`` arguments.

    Args:
        grid: The value passed as ``grid``.
        longitude_range: The value passed as ``longitude_range``.

    Returns:
        GridOptions | None: The checked cell size and longitude range for a
        number ``grid``, or None for a DataArray ``grid``.

    Raises:
        TypeError: If ``grid`` is neither a number nor an xarray DataArray.
        ValueError: If a number ``grid`` is not a usable cell size, or a
            DataArray ``grid`` comes with a ``longitude_range``.

    Examples:
        >>> _read_grid_choice(0.25, None).longitude_range.value
        'starts_at_minus_180'
        >>> _read_grid_choice(xr.DataArray([[1.0]]), None) is None
        True
        >>> _read_grid_choice(xr.DataArray([[1.0]]), "ends_at_180")
        Traceback (most recent call last):
        ...
        ValueError: longitude_range only applies when grid is a cell size. A DataArray grid uses its own longitudes, so leave longitude_range out.
        >>> _read_grid_choice("0.25", None)
        Traceback (most recent call last):
        ...
        TypeError: grid must be a cell size in degrees, such as grid=0.25, or an xarray DataArray whose cells to use, such as one day of a weather field. Got str.
    """
    if isinstance(grid, xr.DataArray):
        if longitude_range is not None:
            raise ValueError(
                "longitude_range only applies when grid is a cell size. A "
                "DataArray grid uses its own longitudes, so leave "
                "longitude_range out."
            )
        return None
    if isinstance(grid, Real) and not isinstance(grid, bool | np.bool_):
        if not math.isfinite(float(grid)) or float(grid) <= 0:
            raise ValueError(
                "grid must be a positive cell size in degrees, such as "
                f"grid=0.25. Got {grid!r}."
            )
        return GridOptions(
            cell_size=float(grid),
            longitude_range=(
                LongitudeRange.STARTS_AT_MINUS_180
                if longitude_range is None
                else longitude_range
            ),
        )
    hint = (
        " Pass one of its layers, for example grid=data['t2m']."
        if isinstance(grid, xr.Dataset)
        else ""
    )
    raise TypeError(
        "grid must be a cell size in degrees, such as grid=0.25, or an xarray "
        "DataArray whose cells to use, such as one day of a weather field. "
        f"Got {type(grid).__name__}.{hint}"
    )
