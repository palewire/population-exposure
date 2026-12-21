"""Break each footprint's population down by the grid cells it covers.

A common job is to share the weather in each grid cell, such as heat or rain,
among the regions it touches. That needs the people in each region and each
grid cell. This module measures each footprint's share of every population
pixel once, the same way ``assign_population`` does, and sorts those shares
into the grid cells of ``sum_population_to_grid``. So a footprint's rows add up
to its ``assign_population`` total, and the labels merge exactly with the grid
table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from os import PathLike
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from exactextract import exact_extract
from rasterio.io import DatasetReader

from population_exposure._assignment_kinds import AssignmentOptions
from population_exposure._coverage import (
    DATA_COMPLETE_TOLERANCE,
    MAX_CELLS_IN_MEMORY,
    MaskedPopulationSource,
)
from population_exposure._crs import AntimeridianSplitter
from population_exposure._vector_checks import (
    COVERAGE_COMPLETE_COLUMN,
    COVERAGE_FRACTION_COLUMN,
    DATA_COMPLETE_COLUMN,
    DATA_FRACTION_COLUMN,
)
from population_exposure.grid_sum import (
    GridOptions,
    LongitudeRange,
    _CellLayout,
)
from population_exposure.vector import _PreparedVectorJob

if TYPE_CHECKING:
    from collections.abc import Mapping

    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

# A pixel edge and a cell edge closer than this share of a pixel's width are
# treated as the same line. World rasters store their pixel size with a little
# rounding: LandScan stops 1.4e-8 degrees short of 180, so its pixel edges near
# the date line drift about 2e-6 of a pixel from the quarter-degree edges they
# are meant to sit on. A sliver of 1e-5 of a pixel holds no measurable
# population, and treating it as part of its neighbor never loses anyone: the
# pixel's whole share still goes to the footprint.
_SAME_EDGE = 1e-5

# The row sums of a footprint may differ from its direct total by no more than
# this share of the total. Both come from the same pixel shares, so any larger
# gap means something went wrong.
_SELF_CHECK_TOLERANCE = 1e-9

# The largest number just below 1. It stops a share that is not complete from
# rounding up to a complete-looking 1.0.
_JUST_BELOW_ONE = float(np.nextafter(1.0, 0.0))

# Ask exactextract to keep pixels without data, marking their values as NaN,
# so each row knows how much of its area has no data.
_PIXEL_OPERATIONS = (
    "cell_id(default_value=nan)",
    "coverage(default_value=nan)",
    "values(default_value=nan)",
    "sum",
    "count",
)
_PIECE_ID = "__population_exposure_piece__"


@dataclass(frozen=True, slots=True)
class _AxisShares:
    """How the pixels along one direction of a raster fall into grid cells.

    Pixels and cells are both rectangles lined up with the axes, so each
    direction can be worked out on its own. Each pixel gets one entry for every
    cell it reaches into, with the share of its width that falls in that cell.
    Entries are stored one pixel after another, counting pixels from the low
    end of the axis.

    Attributes:
        start: Where each pixel's entries begin. Pixel ``p`` owns entries
            ``start[p]`` up to ``start[p + 1]``.
        cell: The cell of each entry.
        share: The share of the pixel's width in that cell, from 0 to 1.
        low: Where the pixel's part in that cell begins, in raster units.
        high: Where the pixel's part in that cell ends, in raster units.
        stretch: Which stretch of cell the entry falls in. A cell that wraps
            around the date line has two stretches, one at each end.
        stretch_low: Where each stretch begins.
        stretch_high: Where each stretch ends.
        whole: The cell that holds the whole pixel, or -1 when the pixel
            reaches into more than one cell or partly off the grid.
        reverse: True when the raster numbers its pixels from the high end, as
            it numbers rows from the top.
    """

    start: np.ndarray
    cell: np.ndarray
    share: np.ndarray
    low: np.ndarray
    high: np.ndarray
    stretch: np.ndarray
    stretch_low: np.ndarray
    stretch_high: np.ndarray
    whole: np.ndarray
    reverse: bool

    @classmethod
    def build(
        cls,
        edges: np.ndarray,
        stretch_low: np.ndarray,
        stretch_high: np.ndarray,
        stretch_cell: np.ndarray,
        *,
        reverse: bool = False,
    ) -> _AxisShares:
        """Work out which cells each pixel reaches into.

        Args:
            edges: The pixel edges in increasing order, one more than the
                number of pixels.
            stretch_low: Where each stretch of cell begins.
            stretch_high: Where each stretch of cell ends. Stretches must not
                overlap.
            stretch_cell: The cell each stretch belongs to.
            reverse: True when the raster numbers its pixels from the high end.

        Returns:
            _AxisShares: The entries for every pixel.

        Examples:
            >>> shares = _AxisShares.build(
            ...     np.array([0.0, 1.0, 2.0, 3.0]),
            ...     np.array([0.0, 1.5]),
            ...     np.array([1.5, 3.0]),
            ...     np.array([0, 1]),
            ... )
            >>> shares.whole.tolist()
            [0, -1, 1]
            >>> shares.share.tolist()
            [1.0, 0.5, 0.5, 1.0]
        """
        order = np.argsort(stretch_low, kind="stable")
        lows = np.asarray(stretch_low, dtype="float64")[order]
        highs = np.asarray(stretch_high, dtype="float64")[order]
        cells = np.asarray(stretch_cell, dtype=np.int64)[order]
        left = edges[:-1]
        right = edges[1:]
        width = right - left
        slack = _SAME_EDGE * width
        first = np.searchsorted(highs, left + slack, side="right")
        last = np.searchsorted(lows, right - slack, side="left") - 1
        count = np.clip(last - first + 1, 0, None)
        pixel = np.repeat(np.arange(len(width)), count)
        step = np.arange(len(pixel)) - np.repeat(np.cumsum(count) - count, count)
        stretch = first[pixel] + step
        low = np.maximum(lows[stretch], left[pixel])
        high = np.minimum(highs[stretch], right[pixel])
        share = (high - low) / width[pixel]
        keep = share > _SAME_EDGE
        pixel, stretch, low, high, share = (
            pixel[keep],
            stretch[keep],
            low[keep],
            high[keep],
            share[keep],
        )
        # A pixel that the grid covers fully gets shares that add up to exactly
        # 1, so no person is lost or added to rounding.
        totals = np.bincount(pixel, weights=share, minlength=len(width))
        full = np.abs(totals - 1.0) <= _SAME_EDGE
        share = np.where(full[pixel], share / totals[pixel], share)
        counts = np.bincount(pixel, minlength=len(width))
        start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        single = full & (counts == 1)
        whole = np.full(len(width), -1, dtype=np.int64)
        whole[single] = cells[stretch[start[:-1][single]]]
        share = np.where(single[pixel], 1.0, share)
        return cls(
            start=start,
            cell=cells[stretch],
            share=share,
            low=low,
            high=high,
            stretch=stretch,
            stretch_low=lows,
            stretch_high=highs,
            whole=whole,
            reverse=reverse,
        )

    def position(self, index: np.ndarray) -> np.ndarray:
        """Turn raster pixel numbers into the numbers used here.

        Args:
            index: Pixel numbers as the raster counts them.

        Returns:
            numpy.ndarray: The matching pixel numbers here, which count from the
            low end.

        Examples:
            >>> shares = _AxisShares.build(
            ...     np.array([0.0, 1.0, 2.0]),
            ...     np.array([0.0]),
            ...     np.array([2.0]),
            ...     np.array([0]),
            ...     reverse=True,
            ... )
            >>> shares.position(np.array([0, 1])).tolist()
            [1, 0]
        """
        if self.reverse:
            return len(self.whole) - 1 - index
        return index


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

    x_name: str
    y_name: str
    x_labels: np.ndarray
    y_labels: np.ndarray
    x_low: np.ndarray
    x_high: np.ndarray
    x_cell: np.ndarray
    y_low: np.ndarray
    y_high: np.ndarray
    details: Mapping[str, object]

    @classmethod
    def from_cell_size(
        cls,
        raster: DatasetReader,
        options: GridOptions,
    ) -> CellGrid:
        """Lay out the same grid that ``sum_population_to_grid`` builds.

        The edges and labels come from the same code, so the two tables
        merge with an exact match.

        Args:
            raster: The open population raster, in longitude and latitude.
            options: The cell size and longitude range.

        Returns:
            CellGrid: The grid, with each cell's edges moved onto the raster's
            range of longitudes. The date-line column is split into its two
            stretches, one at each end of the raster.

        Note:
            The grid layout raises ``ValueError`` for a raster that is not in
            longitude and latitude degrees with Greenwich as its prime
            meridian, as ``sum_population_to_grid`` does.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     CellGrid.from_cell_size(raster, GridOptions(cell_size=0.25))
        """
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

    @staticmethod
    def _wrap(
        edges: np.ndarray,
        *,
        west: float,
        east: float,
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
        high = edges[:, 1].astype("float64")
        span = np.minimum(high - low, 360.0)
        turns = np.floor((low - west) / 360.0)
        low = low - 360.0 * turns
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

    def axis_shares(self, raster: DatasetReader) -> tuple[_AxisShares, _AxisShares]:
        """Work out which cells each pixel column and pixel row reaches into.

        Args:
            raster: The open population raster.

        Returns:
            tuple[_AxisShares, _AxisShares]: The pixel columns, then the pixel
            rows.

        Raises:
            ValueError: If the raster is tilted, or its rows do not run from
                north to south.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     columns, rows = grid.axis_shares(raster)
        """
        transform = raster.transform
        if transform.b != 0 or transform.d != 0 or transform.a <= 0:
            raise ValueError(
                "The population raster is tilted. Only rasters with north at the "
                "top can be broken down by grid cell."
            )
        if transform.e >= 0:
            raise ValueError(
                "The population raster's rows must run from north to south."
            )
        x_edges = transform.c + np.arange(raster.width + 1) * transform.a
        y_edges = (transform.f + np.arange(raster.height + 1) * transform.e)[::-1]
        columns = _AxisShares.build(x_edges, self.x_low, self.x_high, self.x_cell)
        rows = _AxisShares.build(
            y_edges,
            self.y_low,
            self.y_high,
            np.arange(len(self.y_labels), dtype=np.int64),
            reverse=True,
        )
        return columns, rows


@dataclass(frozen=True, slots=True)
class _Pieces:
    """Footprint shapes cut into pieces small enough to measure at once.

    Attributes:
        owner: The footprint row each piece came from.
        shapes: The pieces, in the population raster's coordinate system.
        pixels: Roughly how many pixels each piece's bounding box holds.
    """

    owner: np.ndarray
    shapes: np.ndarray
    pixels: np.ndarray


@dataclass(frozen=True, slots=True)
class _Shares:
    """People and areas for each footprint and cell, before they are labeled.

    Attributes:
        keys: Footprint position times the number of cells, plus the cell
            number (row times the number of columns, plus column).
        people: The people in each.
        area: The covered area of each, in pixels.
        data_area: The covered area with population data, in pixels.
    """

    keys: np.ndarray
    people: np.ndarray
    area: np.ndarray
    data_area: np.ndarray

    @classmethod
    def add_up(cls, parts: list[_Shares]) -> _Shares:
        """Add up people and areas that share a footprint and cell.

        Args:
            parts: Shares to combine.

        Returns:
            _Shares: One entry per distinct key, in increasing order. Keys with
            no area are left out.

        Examples:
            >>> combined = _Shares.add_up(
            ...     [
            ...         _Shares(
            ...             np.array([3, 1, 3]),
            ...             np.array([1.0, 2.0, 4.0]),
            ...             np.array([0.5, 1.0, 0.5]),
            ...             np.array([0.5, 1.0, 0.5]),
            ...         )
            ...     ]
            ... )
            >>> combined.keys.tolist(), combined.people.tolist()
            ([1, 3], [2.0, 5.0])
        """
        if not parts:
            empty = np.empty(0)
            return cls(np.empty(0, dtype=np.int64), empty, empty, empty)
        keys = np.concatenate([part.keys for part in parts])
        unique, inverse = np.unique(keys, return_inverse=True)
        size = len(unique)

        def total(name: str) -> np.ndarray:
            """Add up one measure by key.

            Args:
                name: The measure.

            Returns:
                numpy.ndarray: Its total for each distinct key.

            Examples:
                >>> total("people")  # doctest: +SKIP
            """
            values = np.concatenate([getattr(part, name) for part in parts])
            return np.bincount(inverse, weights=values, minlength=size)

        area = total("area")
        keep = area > 0
        return cls(
            unique[keep],
            total("people")[keep],
            area[keep],
            total("data_area")[keep],
        )


class _CellBreakdown:
    """Measure each footprint's share of every pixel and sort it into cells.

    Each footprint is measured whole, as ``assign_population`` measures it,
    so every pixel gets exactly the same covered share. Exactextract stores
    that share with about seven digits of precision, so measuring the parts of
    a footprint one at a time and adding them up could differ slightly when
    two parts share a pixel.

    Only a footprint whose bounding box holds more than ``pixels_per_piece``
    pixels is cut up, so memory stays in check. Its parts are first gathered
    into groups that share no pixel with each other, so a shape split at the
    date line is not measured across the whole width of the globe. A group
    that is still too big is cut into bands along pixel row edges. No pixel is
    ever split between two pieces, and the pieces' rows are added back
    together.

    Attributes:
        pixels_per_piece: The most pixels a piece's bounding box may hold
            before it is cut into bands, and roughly the most pixels measured in
            one call to exactextract.

    Examples:
        >>> _CellBreakdown.pixels_per_piece
        4000000
    """

    pixels_per_piece: ClassVar[int] = 4_000_000

    def __init__(
        self,
        geometries: list[BaseGeometry],
        raster: DatasetReader,
        grid: CellGrid,
    ) -> None:
        """Remember the shapes, the raster and the grid.

        Args:
            geometries: One shape per footprint row, on the population grid.
            raster: The open population raster.
            grid: The grid cells to sort people into.

        Raises:
            ValueError: If the grid has too many cells to number them all.

        Examples:
            >>> _CellBreakdown.__init__.__name__
            '__init__'
        """
        self.geometries = geometries
        self.raster = raster
        self.grid = grid
        self.columns, self.rows = grid.axis_shares(raster)
        self.column_count = len(grid.x_labels)
        self.cell_count = self.column_count * len(grid.y_labels)
        if self.cell_count * max(len(geometries), 1) >= 2**62:
            raise ValueError(
                "The grid has too many cells to break this many footprints "
                "down by cell. Use a larger cell size."
            )
        transform = raster.transform
        self.pixel_width = float(transform.a)
        self.pixel_height = float(-transform.e)

    def measure(self) -> tuple[pd.DataFrame, np.ndarray]:
        """Measure every footprint and add up its people in each cell.

        Returns:
            tuple[pandas.DataFrame, numpy.ndarray]: One row per footprint and
            cell with ``owner``, ``row``, ``column``, ``people``, ``area`` and
            ``data_area``, in footprint order and then grid order. Areas are in
            pixels. Then each footprint's count of pixels with data, from
            exactextract, as ``assign_population`` counts it.

        Examples:
            >>> breakdown.measure()  # doctest: +SKIP
        """
        pieces = self._pieces()
        found: list[_Shares] = []
        totals = np.zeros(len(self.geometries))
        counted = np.zeros(len(self.geometries))
        for batch in self._batches(pieces):
            shares, summed, count = self._measure_batch(pieces, batch)
            found.append(shares)
            np.add.at(totals, pieces.owner[batch], summed)
            np.add.at(counted, pieces.owner[batch], count)
        shares = _Shares.add_up(found)
        cell = shares.keys % self.cell_count
        frame = pd.DataFrame(
            {
                "owner": shares.keys // self.cell_count,
                "row": cell // self.column_count,
                "column": cell % self.column_count,
                "people": shares.people,
                "area": shares.area,
                "data_area": shares.data_area,
            }
        )
        self._check_totals(frame, totals)
        return frame, counted

    def _pieces(self) -> _Pieces:
        """Keep each footprint whole, and cut only the big ones into pieces.

        Returns:
            _Pieces: The pieces, in footprint order.

        Examples:
            >>> breakdown._pieces()  # doctest: +SKIP
        """
        shapes = np.empty(len(self.geometries), dtype=object)
        shapes[:] = self.geometries
        owner = np.arange(len(shapes), dtype=np.int64)
        has_area = shapely.area(shapes) > 0
        shapes, owner = shapes[has_area], owner[has_area]
        pixels = self._box_pixels(shapes)
        if not (pixels > self.pixels_per_piece).any():
            return _Pieces(owner, shapes, pixels)
        kept_owner: list[int] = []
        kept: list[BaseGeometry] = []
        for shape, who, size in zip(shapes, owner, pixels, strict=True):
            if size <= self.pixels_per_piece:
                cut = [shape]
            else:
                cut = []
                for group in self._groups(shape):
                    small = self._box_pixels(np.array([group]))[0]
                    cut.extend(
                        [group]
                        if small <= self.pixels_per_piece
                        else self._bands(group)
                    )
            kept.extend(cut)
            kept_owner.extend([int(who)] * len(cut))
        pieces = np.empty(len(kept), dtype=object)
        pieces[:] = kept
        return _Pieces(
            np.asarray(kept_owner, dtype=np.int64), pieces, self._box_pixels(pieces)
        )

    def _groups(self, shape: BaseGeometry) -> list[BaseGeometry]:
        """Gather a footprint's polygon parts into groups that share no pixel.

        Each part's bounding box is widened to whole pixels. Parts whose boxes
        overlap may share a pixel, so they stay together and are measured as
        one shape. Parts in different groups never touch the same pixel, so
        measuring the groups one at a time gives every pixel the same covered
        share as measuring the whole footprint.

        Args:
            shape: A footprint, on the population grid.

        Returns:
            list[BaseGeometry]: The groups, each a polygon or a multipolygon,
            in the order of their first part.

        Examples:
            >>> breakdown._groups(  # doctest: +SKIP
            ...     shapely.MultiPolygon([box(0, 0, 1, 1), box(50, 0, 51, 1)])
            ... )
        """
        parts = shapely.get_parts(shape)
        parts = parts[shapely.area(parts) > 0]
        if len(parts) < 2:
            return list(parts)
        transform = self.raster.transform
        bounds = shapely.bounds(parts)
        left = np.floor((bounds[:, 0] - transform.c) / self.pixel_width)
        right = np.ceil((bounds[:, 2] - transform.c) / self.pixel_width)
        top = np.floor((transform.f - bounds[:, 3]) / self.pixel_height)
        bottom = np.ceil((transform.f - bounds[:, 1]) / self.pixel_height)
        # Boxes in pixel numbers, pulled in a little so that boxes that only
        # meet along a pixel edge, and so share no pixel, do not overlap.
        boxes = shapely.box(left + 0.25, top + 0.25, right - 0.25, bottom - 0.25)
        joined = shapely.get_parts(shapely.union_all(boxes))
        part_number, group_number = shapely.STRtree(joined).query(
            boxes, predicate="intersects"
        )
        groups: list[BaseGeometry] = []
        for number in pd.unique(group_number[np.argsort(part_number, kind="stable")]):
            members = np.sort(part_number[group_number == number])
            groups.append(
                parts[members[0]]
                if len(members) == 1
                else shapely.MultiPolygon(list(parts[members]))
            )
        return groups

    def _box_pixels(self, shapes: np.ndarray) -> np.ndarray:
        """Count roughly how many pixels each shape's bounding box holds.

        Args:
            shapes: The shapes.

        Returns:
            numpy.ndarray: One count per shape, rounded up and padded by one
            pixel on each side.

        Examples:
            >>> breakdown._box_pixels(np.array([box(0, 0, 1, 1)]))  # doctest: +SKIP
            array([9.])
        """
        if not len(shapes):
            return np.empty(0)
        bounds = shapely.bounds(shapes)
        across = np.ceil((bounds[:, 2] - bounds[:, 0]) / self.pixel_width) + 2
        down = np.ceil((bounds[:, 3] - bounds[:, 1]) / self.pixel_height) + 2
        return across * down

    def _bands(self, part: BaseGeometry) -> list[BaseGeometry]:
        """Cut one big polygon into bands along pixel row edges.

        Args:
            part: A polygon whose bounding box holds too many pixels.

        Returns:
            list[BaseGeometry]: The bands, from north to south. Bands with no
            area are left out.

        Examples:
            >>> breakdown._bands(box(0, 0, 50, 50))  # doctest: +SKIP
        """
        top_edge = float(self.raster.transform.f)
        west, south, east, north = part.bounds
        across = math.ceil((east - west) / self.pixel_width) + 2
        rows_per_band = max(1, self.pixels_per_piece // across)
        top = math.floor((top_edge - north) / self.pixel_height)
        bottom = math.ceil((top_edge - south) / self.pixel_height)
        margin = self.pixel_width
        bands: list[BaseGeometry] = []
        for first in range(top, bottom, rows_per_band):
            last = min(first + rows_per_band, bottom)
            upper = top_edge - first * self.pixel_height
            lower = top_edge - last * self.pixel_height
            if first == top:
                upper = max(upper, north) + margin
            if last == bottom:
                lower = min(lower, south) - margin
            cut = shapely.intersection(
                part, shapely.box(west - margin, lower, east + margin, upper)
            )
            polygons = AntimeridianSplitter._polygonal_parts(cut)
            if polygons:
                bands.append(shapely.MultiPolygon(polygons))
        return bands

    def _batches(self, pieces: _Pieces) -> list[np.ndarray]:
        """Group pieces so each call to exactextract reads a limited number of pixels.

        Args:
            pieces: The pieces to measure.

        Returns:
            list[numpy.ndarray]: The piece numbers in each group, in order.

        Examples:
            >>> breakdown._batches(pieces)  # doctest: +SKIP
        """
        batches: list[np.ndarray] = []
        start = 0
        running = 0.0
        for index, size in enumerate(pieces.pixels):
            if index > start and running + size > self.pixels_per_piece:
                batches.append(np.arange(start, index))
                start, running = index, 0.0
            running += float(size)
        if start < len(pieces.pixels):
            batches.append(np.arange(start, len(pieces.pixels)))
        return batches

    def _measure_batch(
        self, pieces: _Pieces, batch: np.ndarray
    ) -> tuple[_Shares, np.ndarray, np.ndarray]:
        """Measure one group of pieces and sort its pixels into cells.

        Args:
            pieces: Every piece.
            batch: The piece numbers to measure now.

        Returns:
            tuple[_Shares, numpy.ndarray, numpy.ndarray]: The people and areas
            for each footprint and cell, then each piece's direct total and
            count of pixels with data.

        Raises:
            RuntimeError: If exactextract does not return every piece once.

        Examples:
            >>> breakdown._measure_batch(pieces, np.array([0]))  # doctest: +SKIP
        """
        targets = gpd.GeoDataFrame(
            {_PIECE_ID: np.arange(len(batch), dtype=np.int64)},
            geometry=list(pieces.shapes[batch]),
            crs=self.raster.crs,
        )
        found = cast(
            "pd.DataFrame",
            exact_extract(
                MaskedPopulationSource(self.raster),
                targets,
                list(_PIXEL_OPERATIONS),
                include_cols=_PIECE_ID,
                output="pandas",
                strategy="feature-sequential",
                max_cells_in_memory=MAX_CELLS_IN_MEMORY,
            ),
        ).sort_values(_PIECE_ID, kind="stable")
        order = found[_PIECE_ID].to_numpy(dtype=np.int64)
        if not np.array_equal(order, np.arange(len(batch))):
            raise RuntimeError("Exactextract did not return every piece exactly once.")
        lengths = np.array([len(item) for item in found["cell_id"]], dtype=np.int64)
        piece = np.repeat(batch, lengths)
        summed = np.nan_to_num(found["sum"].to_numpy(dtype="float64"))
        count = np.nan_to_num(found["count"].to_numpy(dtype="float64"))
        if not lengths.sum():
            return _Shares.add_up([]), summed, count
        ids = np.concatenate(list(found["cell_id"])).astype(np.int64)
        coverage = np.concatenate(list(found["coverage"])).astype("float64")
        values = np.concatenate(list(found["values"])).astype("float64")
        owner = pieces.owner[piece]
        whole, crossing = self._sort_into_cells(pieces, piece, ids, coverage)
        found_shares = [self._add_up_dense(owner, *whole, values)]
        if crossing is not None:
            rows, columns, weights, pixel = crossing
            found_shares.append(
                self._add_up_dense(owner[pixel], rows, columns, weights, values[pixel])
            )
        return _Shares.add_up(found_shares), summed, count

    def _add_up_dense(
        self,
        owner: np.ndarray,
        row: np.ndarray,
        column: np.ndarray,
        area: np.ndarray,
        values: np.ndarray,
    ) -> _Shares:
        """Add up people and areas by footprint and cell, without sorting.

        The footprints in one group are next to each other, and their cells
        fall within a small block of rows and columns, so every footprint and
        cell can get a slot in a short array. Adding into the slots is much
        quicker than sorting millions of pixels. When the block would be too
        big, this falls back to sorting.

        Args:
            owner: The footprint position of each share.
            row: The cell row of each share.
            column: The cell column of each share.
            area: The covered area of each share, in pixels.
            values: The population value of the pixel each share came from,
                NaN where the pixel has no data.

        Returns:
            _Shares: One entry per footprint and cell with some area, in
            increasing order of footprint and then cell.

        Examples:
            >>> breakdown._add_up_dense(
            ...     owner, row, column, area, values
            ... )  # doctest: +SKIP
        """
        if not len(area):
            return _Shares.add_up([])
        missing = np.isnan(values)
        people = area * np.where(missing, 0.0, values)
        first_owner, first_row, first_column = owner.min(), row.min(), column.min()
        owners = int(owner.max() - first_owner) + 1
        rows = int(row.max() - first_row) + 1
        columns = int(column.max() - first_column) + 1
        slots = owners * rows * columns
        if slots > max(4 * len(area), 1_000_000):
            keys = owner * self.cell_count + row * self.column_count + column
            data_area = np.where(missing, 0.0, area)
            return _Shares.add_up([_Shares(keys, people, area, data_area)])
        slot = ((owner - first_owner) * rows + (row - first_row)) * columns + (
            column - first_column
        )
        added_area = np.bincount(slot, weights=area, minlength=slots)
        used = np.flatnonzero(added_area > 0)
        # Most pixels have data, so add up only the area without it.
        if missing.any():
            data_area = np.bincount(
                slot[~missing], weights=area[~missing], minlength=slots
            )[used]
        else:
            data_area = added_area[used]
        local_owner, rest = np.divmod(used, rows * columns)
        local_row, local_column = np.divmod(rest, columns)
        return _Shares(
            (local_owner + first_owner) * self.cell_count
            + (local_row + first_row) * self.column_count
            + local_column
            + first_column,
            np.bincount(slot, weights=people, minlength=slots)[used],
            added_area[used],
            data_area,
        )

    def _sort_into_cells(
        self,
        pieces: _Pieces,
        piece: np.ndarray,
        ids: np.ndarray,
        coverage: np.ndarray,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    ]:
        """Give each pixel's covered share to the cells it falls in.

        A pixel inside one cell gives all its share to that cell. A pixel that
        crosses a cell edge and lies wholly inside the footprint is shared by
        the width and height that fall on each side. A pixel that crosses a
        cell edge on the footprint's border is shared by the true area of the
        footprint on each side, because the footprint may cover more of one
        side than the other.

        Args:
            pieces: Every piece.
            piece: The piece each pixel was measured for.
            ids: Each pixel's number in the raster, row by row.
            coverage: The share of each pixel the piece covers.

        Returns:
            tuple: First, for every pixel in order, its cell row, its cell
            column and its covered share. A pixel that reaches into more than
            one cell gets a share of 0 there, with the row and column of
            another pixel, so the arrays never need to be copied out of order.
            Second, for the parts of those pixels in each cell, the cell row,
            the cell column, the covered share and the pixel's position, or
            None when every pixel sits inside one cell.

        Examples:
            >>> breakdown._sort_into_cells(
            ...     pieces, piece, ids, coverage
            ... )  # doctest: +SKIP
        """
        pixel_row, pixel_column = np.divmod(ids, self.raster.width)
        x = self.columns.position(pixel_column)
        y = self.rows.position(pixel_row)
        x_whole = self.columns.whole[x]
        y_whole = self.rows.whole[y]
        simple = (x_whole >= 0) & (y_whole >= 0)
        if simple.all():
            return (y_whole, x_whole, coverage), None
        crossing = np.flatnonzero(~simple)
        parts = self._share_crossing(
            pieces, piece, crossing, x[crossing], y[crossing], coverage[crossing]
        )
        if not simple.any():
            return (parts[0][:0], parts[1][:0], parts[2][:0]), parts
        anchor = int(np.argmax(simple))
        whole = (
            np.where(simple, y_whole, y_whole[anchor]),
            np.where(simple, x_whole, x_whole[anchor]),
            np.where(simple, coverage, 0.0),
        )
        return whole, parts

    def _share_crossing(
        self,
        pieces: _Pieces,
        piece: np.ndarray,
        crossing: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        coverage: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Share out the pixels that reach into more than one cell.

        Args:
            pieces: Every piece.
            piece: The piece each measured pixel belongs to.
            crossing: The positions of the pixels to share out.
            x: Their pixel columns, as ``_AxisShares`` numbers them.
            y: Their pixel rows, as ``_AxisShares`` numbers them.
            coverage: The share of each of those pixels the piece covers.

        Returns:
            tuple: For each part of a pixel in a cell, the cell row, the cell
            column, the covered share of a pixel, and the pixel's position.

        Examples:
            >>> breakdown._share_crossing(
            ...     pieces, piece, crossing, x, y, coverage
            ... )  # doctest: +SKIP
        """
        columns, rows = self.columns, self.rows
        across = columns.start[x + 1] - columns.start[x]
        down = rows.start[y + 1] - rows.start[y]
        parts = across * down
        which = np.repeat(np.arange(len(crossing)), parts)
        step = np.arange(len(which)) - np.repeat(np.cumsum(parts) - parts, parts)
        column_entry = columns.start[x[which]] + step % across[which]
        row_entry = rows.start[y[which]] + step // across[which]
        share = columns.share[column_entry] * rows.share[row_entry]
        weights = share * coverage[which]
        border = coverage[which] < 1.0
        if border.any():
            weights[border] = self._border_weights(
                pieces.shapes[piece[crossing[which[border]]]],
                piece[crossing[which[border]]],
                which[border],
                column_entry[border],
                row_entry[border],
                coverage,
                share[border],
            )
        return (
            rows.cell[row_entry],
            columns.cell[column_entry],
            weights,
            crossing[which],
        )

    def _border_weights(
        self,
        shapes: np.ndarray,
        piece: np.ndarray,
        pixel: np.ndarray,
        column_entry: np.ndarray,
        row_entry: np.ndarray,
        coverage: np.ndarray,
        share: np.ndarray,
    ) -> np.ndarray:
        """Measure the true area of the footprint in each part of a border pixel.

        Each part of a pixel is a rectangle, so the footprint is cut with it and
        the area measured. The areas of a pixel that sits wholly on the grid
        are then scaled to add up to exactly the share exactextract measured,
        so no person is lost or added.

        Args:
            shapes: The piece each part belongs to.
            piece: The number of that piece.
            pixel: Which pixel each part belongs to, counted among the pixels
                being shared out.
            column_entry: Each part's entry in the column shares.
            row_entry: Each part's entry in the row shares.
            coverage: The share of each pixel being shared out that its piece
                covers.
            share: Each part's share of its pixel by width and height alone.

        Returns:
            numpy.ndarray: The covered share of a pixel in each part.

        Examples:
            >>> breakdown._border_weights(  # doctest: +SKIP
            ...     shapes, piece, pixel, column_entry, row_entry, coverage, share
            ... )
        """
        pixels, owners = np.unique(pixel, return_inverse=True)
        target = coverage[pixels]
        areas = self._cut_areas(shapes, piece, column_entry, row_entry)
        measured = np.bincount(owners, weights=areas, minlength=len(pixels))
        # A pixel wholly on the grid keeps exactly the share exactextract
        # measured, which is stored with less precision than the cut areas.
        # A pixel partly off the grid keeps only the parts measured on it.
        full = np.abs(np.bincount(owners, weights=share) - 1.0) <= _SAME_EDGE
        scale = np.divide(
            target, measured, out=np.zeros_like(measured), where=measured > 0
        )
        scaled = np.where(
            measured[owners] > 0, areas * scale[owners], share * target[owners]
        )
        return np.where(full[owners], scaled, areas)

    def _cut_areas(
        self,
        shapes: np.ndarray,
        piece: np.ndarray,
        column_entry: np.ndarray,
        row_entry: np.ndarray,
    ) -> np.ndarray:
        """Measure the area of a piece inside each part of a pixel.

        To keep this quick, each piece is first cut with the cell, and the
        small result is then cut with each part's rectangle.

        Args:
            shapes: The piece each part belongs to.
            piece: The number of that piece.
            column_entry: Each part's entry in the column shares.
            row_entry: Each part's entry in the row shares.

        Returns:
            numpy.ndarray: The covered share of a pixel in each part.

        Examples:
            >>> breakdown._cut_areas(
            ...     shapes, piece, column_entry, row_entry
            ... )  # doctest: +SKIP
        """
        columns, rows = self.columns, self.rows
        column_stretch = columns.stretch[column_entry]
        row_stretch = rows.stretch[row_entry]
        group = (piece * len(columns.stretch_low) + column_stretch) * len(
            rows.stretch_low
        ) + row_stretch
        _, first, inverse = np.unique(group, return_index=True, return_inverse=True)
        cells = shapely.box(
            columns.stretch_low[column_stretch[first]],
            rows.stretch_low[row_stretch[first]],
            columns.stretch_high[column_stretch[first]],
            rows.stretch_high[row_stretch[first]],
        )
        in_cells = shapely.intersection(shapes[first], cells)
        rectangles = shapely.box(
            columns.low[column_entry],
            rows.low[row_entry],
            columns.high[column_entry],
            rows.high[row_entry],
        )
        return shapely.area(shapely.intersection(in_cells[inverse], rectangles)) / (
            self.pixel_width * self.pixel_height
        )

    def _check_totals(self, frame: pd.DataFrame, totals: np.ndarray) -> None:
        """Check that each footprint's rows add up to its direct total.

        Args:
            frame: The rows from ``measure``.
            totals: Each footprint's direct total from exactextract.

        Raises:
            RuntimeError: If any footprint's rows differ from its total by more
                than ``_SELF_CHECK_TOLERANCE`` of the total.

        Examples:
            >>> breakdown._check_totals(frame, totals)  # doctest: +SKIP
        """
        rows = np.bincount(
            frame["owner"].to_numpy(dtype=np.int64),
            weights=frame["people"].to_numpy(dtype="float64"),
            minlength=len(totals),
        )
        allowed = _SELF_CHECK_TOLERANCE * np.maximum(np.abs(totals), 1.0)
        wrong = np.flatnonzero(np.abs(rows - totals) > allowed)
        if len(wrong):
            first = int(wrong[0])
            raise RuntimeError(
                "The rows for a footprint do not add up to its direct total: "
                f"row position {first} has {rows[first]:.12g} in its rows but "
                f"{totals[first]:.12g} in total. Please report this as a bug."
            )


def _require_footprint_shapes(footprint: object) -> gpd.GeoDataFrame:
    """Make sure the footprint is a GeoDataFrame, and say what to do if not.

    Args:
        footprint: The footprint given to ``assign_population_by_cell``.

    Returns:
        geopandas.GeoDataFrame: The same footprint.

    Raises:
        TypeError: If the footprint is a raster, a plain table, or anything
            else that is not a GeoDataFrame.

    Examples:
        >>> _require_footprint_shapes(xr.DataArray([[1.0]]))
        Traceback (most recent call last):
        ...
        TypeError: assign_population_by_cell needs map shapes, but the footprint is already a grid. Use assign_population to add population to its cells, or sum_population_to_grid to build a table of people per grid cell.
    """
    if isinstance(footprint, gpd.GeoDataFrame):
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


@dataclass(frozen=True, slots=True)
class _ResultTable:
    """Turn the measured rows into the table the caller gets back.

    Attributes:
        job: The prepared footprint.
        grid: The grid cells.
        population_column: The name of the population column.
    """

    job: _PreparedVectorJob
    grid: CellGrid
    population_column: str

    def build(
        self,
        rows: pd.DataFrame,
        surface: np.ndarray | None,
        details: Mapping[str, object],
    ) -> pd.DataFrame:
        """Build the result table.

        Args:
            rows: The measured rows from ``_CellBreakdown.measure``.
            surface: Each footprint's share of real surface area covered, when
                partial coverage is allowed.
            details: The ``population_assignment`` attribute.

        Returns:
            pandas.DataFrame: The table described in
            ``assign_population_by_cell``.

        Examples:
            >>> _ResultTable(job, grid, "population").build(
            ...     rows, None, {}
            ... )  # doctest: +SKIP
        """
        owner = rows["owner"].to_numpy(dtype=np.int64)
        area = rows["area"].to_numpy(dtype="float64")
        data_area = rows["data_area"].to_numpy(dtype="float64")
        people = rows["people"].to_numpy(dtype="float64")
        missing = area - data_area
        complete = (data_area > 0) & (
            missing <= DATA_COMPLETE_TOLERANCE * np.minimum(area, 1.0)
        )
        fraction = np.where(
            complete,
            1.0,
            np.minimum(np.clip(data_area / area, 0.0, 1.0), _JUST_BELOW_ONE),
        )
        columns: dict[str, np.ndarray] = {
            self.grid.x_name: self.grid.x_labels[rows["column"].to_numpy()],
            self.grid.y_name: self.grid.y_labels[rows["row"].to_numpy()],
            self.population_column: np.where(data_area > 0, people, np.nan),
            DATA_FRACTION_COLUMN: fraction,
            DATA_COMPLETE_COLUMN: complete,
        }
        if surface is not None:
            columns[COVERAGE_FRACTION_COLUMN] = surface[owner]
            columns[COVERAGE_COMPLETE_COLUMN] = self.job.covered[owner]
        result = pd.DataFrame(columns, index=self.job.source.index[owner])
        result.attrs = {
            "population_assignment": dict(details),
            "population_source": dict(self.job.population_metadata),
            "population_grid": dict(self.grid.details),
        }
        return result


def assign_population_by_cell(
    footprint: gpd.GeoDataFrame,
    population: PopulationSource,
    *,
    cell_size: float = 0.25,
    longitude_range: LongitudeRange | str = LongitudeRange.STARTS_AT_MINUS_180,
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

    Each population pixel adds to a footprint in proportion to how much of the
    pixel the footprint covers, as in ``assign_population``. That share is then
    sorted into the grid cells of ``sum_population_to_grid``. A pixel that
    crosses a cell edge is shared between the cells by the area of the
    footprint on each side. So:

    * a footprint's rows add up to its ``assign_population`` total, to within
      about one billionth of the total, and
    * for footprints that cover an area without overlapping, the rows for one
      cell add up to that cell in ``sum_population_to_grid``.

    The ``longitude`` and ``latitude`` labels are exactly those of
    ``sum_population_to_grid`` with the same ``cell_size`` and
    ``longitude_range``, so the result merges with a grid table, such as a day
    of weather data, without rounding. Shares are measured on the flat grid of
    longitude and latitude degrees, not on the ground.

    The options work as in ``assign_population`` for map shapes, and have the
    same defaults. The population raster must also use longitude and latitude
    in degrees, with Greenwich as its prime meridian, as for
    ``sum_population_to_grid``.

    Args:
        footprint: A GeoDataFrame of polygons. Rasters, xarray arrays and plain
            tables are refused, because they are grids already.
        population: A path to a population-count GeoTIFF, a ``PopulationGrid``,
            or a catalog choice such as ``"worldpop-global-1km:2020"``.
        cell_size: Width and height of each grid cell, in degrees.
        longitude_range: Which range of numbers the longitudes run through, as
            a ``LongitudeRange`` choice or its text value. See
            ``sum_population_to_grid``.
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
        * ``longitude`` and ``latitude``: the cell's labels.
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
        (the ``cell_size`` and ``longitude_range`` used) and
        ``population_assignment``.

    Raises:
        TypeError: If the population is a table. A footprint that is not a
            GeoDataFrame also raises ``TypeError``.
        ValueError: If ``population_column`` clashes with a label column. An
            option or a population raster that cannot be used also raises
            ``ValueError``.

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
        ...     regions, "landscan-global:2024"
        ... )
        >>> by_cell.join(regions[["name"]]).head()  # doctest: +SKIP
        >>> pe.assign_population_by_cell(regions[["name"]], "world.tif")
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
    grid_options = GridOptions(cell_size=cell_size, longitude_range=longitude_range)
    if population_column in {"longitude", "latitude"}:
        raise ValueError(
            f"population_column cannot be {population_column!r}, because that "
            "column holds the grid cell labels."
        )
    with _PreparedVectorJob.open(
        shapes,
        population,
        population_column=options.population_column,
        antimeridian=options.antimeridian,
        allow_overlaps=options.allow_overlaps,
        allow_reprojection=options.allow_reprojection,
        allow_partial_coverage=options.allow_partial_coverage,
        raster_check=lambda raster: CellGrid.from_cell_size(raster, grid_options),
    ) as job:
        grid = CellGrid.from_cell_size(job.reader, grid_options)
        rows, counted = _CellBreakdown(job.geometries, job.reader, grid).measure()
        data = job.audit.data_fractions(counted)
        job.audit.require_population_data(
            data,
            allow_missing_population_data=options.allow_missing_population_data,
            outside=job.outside,
        )
        surface = job.surface_coverage() if options.allow_partial_coverage else None
        details = {
            **job.assignment_details(
                allow_missing_population_data=options.allow_missing_population_data
            ),
            "method": "exactextract_coverage_by_cell",
        }
    return _ResultTable(job, grid, options.population_column).build(
        rows, surface, details
    )
