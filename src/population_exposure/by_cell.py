"""Break each footprint's population down by the grid cells it covers.

A common job is to share the weather in each grid cell, such as heat or rain,
among the regions it touches. That needs the people in each region and each
grid cell. This module measures each footprint's share of every population
pixel the way ``assign_population`` does, and sorts those shares into the grid
cells of ``sum_population_to_grid``. So a footprint's rows add up to its
``assign_population`` total, and the labels merge exactly with the grid table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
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
    COVERAGE_COMPLETE_COLUMN,
    COVERAGE_FRACTION_COLUMN,
    DATA_COMPLETE_COLUMN,
    DATA_FRACTION_COLUMN,
)
from population_exposure.grid_sum import GridOptions, LongitudeRange, _CellLayout
from population_exposure.vector import _PreparedFootprints

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

# A pixel edge and a cell edge closer than this share of a pixel's width are
# treated as the same line. World rasters store their pixel size with a little
# rounding: LandScan stops 1.4e-8 degrees short of 180, so its pixel edges near
# the date line drift about 2e-6 of a pixel from the quarter-degree edges they
# are meant to sit on. The pixel's whole share still goes to the footprint.
_SAME_EDGE = 1e-5

# The row sums of a footprint may differ from its direct total by no more than
# this share of the total. Any larger gap means something went wrong.
_SELF_CHECK_TOLERANCE = 1e-6

# The largest number just below 1. It stops a share that is not complete from
# rounding up to a complete-looking 1.0.
_JUST_BELOW_ONE = float(np.nextafter(1.0, 0.0))

# Ask exactextract to keep pixels without data, marking their values as NaN,
# so each row knows how much of its area has no data.
_PIXEL_OPERATIONS = [
    "cell_id(default_value=nan)",
    "coverage(default_value=nan)",
    "values(default_value=nan)",
    "sum",
    "count",
]
_PIECE_ID = "__population_exposure_piece__"


def _expand(count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repeat each position ``count`` times, and number the repeats.

    Args:
        count: How many entries each position gets.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: The position of each entry, and
        its number among that position's entries, from 0.

    Examples:
        >>> which, step = _expand(np.array([2, 0, 3]))
        >>> which.tolist(), step.tolist()
        ([0, 0, 2, 2, 2], [0, 1, 0, 1, 2])
    """
    which = np.repeat(np.arange(len(count)), count)
    return which, np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)


@dataclass(frozen=True, slots=True)
class _AxisShares:
    """How the pixels along one direction of a raster fall into grid cells.

    Pixels and cells are rectangles lined up with the axes, so each direction
    is worked out on its own. Each pixel gets one entry for every cell it
    reaches into. Entries run pixel by pixel, counting from the low end.

    Attributes:
        start: Pixel ``p`` owns entries ``start[p]`` up to ``start[p + 1]``.
        cell: The cell of each entry.
        share: The share of the pixel's width in that cell, from 0 to 1. A
            pixel's shares add up to 1.
        low: Where the pixel's part in that cell begins, in raster units.
        high: Where that part ends.
    """

    start: np.ndarray
    cell: np.ndarray
    share: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def build(
        cls,
        edges: np.ndarray,
        stretch_low: np.ndarray,
        stretch_high: np.ndarray,
        stretch_cell: np.ndarray,
    ) -> _AxisShares:
        """Work out which cells each pixel reaches into.

        A sliver of a cell thinner than ``_SAME_EDGE`` of a pixel is left out,
        unless the pixel reaches the grid only by such slivers. Each pixel's
        parts on the grid share the whole pixel, so no one is lost where a
        pixel hangs past the grid's edge.

        Args:
            edges: The pixel edges in increasing order, one more than the
                number of pixels.
            stretch_low: Where each stretch of cell begins. A cell that wraps
                around the date line has two stretches, one at each end.
            stretch_high: Where each stretch ends. Stretches must not overlap.
            stretch_cell: The cell each stretch belongs to.

        Returns:
            _AxisShares: The entries for every pixel.

        Examples:
            >>> shares = _AxisShares.build(
            ...     np.array([0.0, 1.0, 2.0, 3.0]),
            ...     np.array([0.0, 1.5]),
            ...     np.array([1.5, 3.0]),
            ...     np.array([0, 1]),
            ... )
            >>> shares.cell.tolist(), shares.share.tolist()
            ([0, 0, 1, 1], [1.0, 0.5, 0.5, 1.0])
        """
        order = np.argsort(stretch_low, kind="stable")
        lows = np.asarray(stretch_low, dtype="float64")[order]
        highs = np.asarray(stretch_high, dtype="float64")[order]
        left, right = edges[:-1], edges[1:]
        first = np.searchsorted(highs, left, side="right")
        last = np.searchsorted(lows, right, side="left") - 1
        pixel, step = _expand(np.clip(last - first + 1, 0, None))
        stretch = first[pixel] + step
        low = np.maximum(lows[stretch], left[pixel])
        high = np.minimum(highs[stretch], right[pixel])
        share = (high - low) / (right - left)[pixel]
        big = share > _SAME_EDGE
        has_big = np.bincount(pixel, weights=big, minlength=len(left)) > 0
        keep = (share > 0) & (big | ~has_big[pixel])
        pixel, share = pixel[keep], share[keep]
        counts = np.bincount(pixel, minlength=len(left))
        totals = np.bincount(pixel, weights=share, minlength=len(left))
        return cls(
            start=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            cell=np.asarray(stretch_cell, dtype=np.int64)[order][stretch[keep]],
            share=share / totals[pixel],
            low=low[keep],
            high=high[keep],
        )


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

    @classmethod
    def from_data_array(cls, raster: DatasetReader, array: xr.DataArray) -> CellGrid:
        """Lay out the grid of an xarray ``DataArray``, such as a day of weather.

        Only the array's layout is used, never its values. Each cell's edges
        sit halfway between its center and its neighbors' centers, and its
        labels are the array's own coordinate values, so the result merges
        with the array's table without rounding.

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
        x_centers = x_axis.centers.astype("float64")
        x_edges = np.concatenate(
            [[x_centers[0] - x_step / 2], (x_centers[:-1] + x_centers[1:]) / 2]
            + [[x_centers[-1] + x_step / 2]]
        )
        # Coordinates stored as float32 can make a whole-world grid look a hair
        # wider or narrower than 360 degrees. Within the spacing check's own
        # allowance, it is one full turn, so end it exactly one turn after it
        # starts. Otherwise a narrow one would leave a sliver at the seam.
        allowance = _SPACING_TOLERANCE * abs(x_step)
        overshoot = x_edges[-1] - x_edges[0] - 360.0
        if overshoot > allowance:
            raise ValueError(
                "The grid DataArray spans more than 360 degrees of longitude, so "
                "some of its cells would cover the same ground."
            )
        if abs(overshoot) <= allowance:
            x_edges[-1] = x_edges[0] + 360.0
        y_centers = y_axis.centers.astype("float64")
        y_edges = np.concatenate(
            [[y_centers[0] - y_step / 2], (y_centers[:-1] + y_centers[1:]) / 2]
            + [[y_centers[-1] + y_step / 2]]
        )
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
        boxes = shapely.box(
            self.x_low, self.y_low.min(), self.x_high, self.y_high.max()
        )
        outline: BaseGeometry = shapely.union_all(boxes)
        return outline


class _CellBreakdown:
    """Measure each footprint's share of every pixel and sort it into cells.

    Exactextract measures the share of each pixel a footprint covers, as
    ``assign_population`` does. A pixel inside one cell gives all of that share
    to the cell. A pixel that a cell edge cuts is shared by the width and
    height on each side of the edge. Where the footprint's own edge also cuts
    that pixel, the footprint may cover more of one side than the other, so the
    share is split by the footprint's true area on each side instead.

    A footprint whose bounding box holds more than ``pixels_per_piece`` pixels
    is cut into square tiles along pixel edges first, so memory stays in check.

    Attributes:
        pixels_per_piece: The most pixels a piece's bounding box may hold
            before it is cut into tiles, and roughly the most pixels measured
            in one call to exactextract.

    Examples:
        >>> _CellBreakdown.pixels_per_piece
        4000000
    """

    pixels_per_piece: ClassVar[int] = 4_000_000

    def __init__(
        self, geometries: list[BaseGeometry], raster: DatasetReader, grid: CellGrid
    ) -> None:
        """Remember the shapes and the raster, and line up pixels with cells.

        Args:
            geometries: One shape per footprint row, on the population grid.
            raster: The open population raster.
            grid: The grid cells to sort people into.

        Raises:
            ValueError: If the raster's rows do not run from north to south, or
                the grid has too many cells to number them all.

        Examples:
            >>> _CellBreakdown.__init__.__name__
            '__init__'
        """
        transform = raster.transform
        if transform.a <= 0 or transform.e >= 0:
            raise ValueError(
                "The population raster's columns must run from west to east and "
                "its rows from north to south."
            )
        self.geometries = geometries
        self.raster = raster
        self.column_count = len(grid.x_labels)
        self.cell_count = self.column_count * len(grid.y_labels)
        if self.cell_count * max(len(geometries), 1) >= 2**62:
            raise ValueError(
                "The grid has too many cells to break this many footprints "
                "down by cell. Use a larger cell size."
            )
        x_edges = transform.c + np.arange(raster.width + 1) * transform.a
        y_edges = (transform.f + np.arange(raster.height + 1) * transform.e)[::-1]
        self.columns = _AxisShares.build(x_edges, grid.x_low, grid.x_high, grid.x_cell)
        self.rows = _AxisShares.build(
            y_edges, grid.y_low, grid.y_high, np.arange(len(grid.y_labels))
        )

    def measure(self) -> tuple[pd.DataFrame, np.ndarray]:
        """Measure every footprint and add up its people in each cell.

        Returns:
            tuple[pandas.DataFrame, numpy.ndarray]: One row per footprint and
            cell with ``owner``, ``row``, ``column``, ``people``, ``area`` and
            ``data_area``, in footprint order and then grid order. Areas are in
            pixels. Then each footprint's count of pixels with data, from
            exactextract, as ``assign_population`` counts it.

        Raises:
            RuntimeError: If any footprint's rows differ from its direct total
                by more than ``_SELF_CHECK_TOLERANCE`` of the total.

        Examples:
            >>> breakdown.measure()  # doctest: +SKIP
        """
        owner, shapes = self._pieces()
        size = self._box_pixels(shapes)
        batch = (np.cumsum(size) - size) // self.pixels_per_piece
        found: list[pd.DataFrame] = []
        totals = np.zeros(len(self.geometries))
        counted = np.zeros(len(self.geometries))
        for chosen in np.split(
            np.arange(len(shapes)), np.flatnonzero(np.diff(batch)) + 1
        ):
            if len(chosen):
                rows, summed, count = self._measure_batch(owner[chosen], shapes[chosen])
                found.append(rows)
                np.add.at(totals, owner[chosen], summed)
                np.add.at(counted, owner[chosen], count)
        empty = pd.DataFrame({"people": [], "area": [], "data_area": []})
        added = pd.concat(found).groupby(level=0).sum() if found else empty
        added = added[added["area"] > 0]
        key = added.index.to_numpy(dtype=np.int64)
        owners, cell = np.divmod(key, self.cell_count)
        frame = pd.DataFrame(
            {
                "owner": owners,
                "row": cell // self.column_count,
                "column": cell % self.column_count,
                "people": added["people"].to_numpy(dtype="float64"),
                "area": added["area"].to_numpy(dtype="float64"),
                "data_area": added["data_area"].to_numpy(dtype="float64"),
            }
        )
        sums = np.bincount(
            owners, weights=frame["people"].to_numpy(), minlength=len(totals)
        )
        allowed = _SELF_CHECK_TOLERANCE * np.maximum(np.abs(totals), 1.0)
        wrong = np.flatnonzero(np.abs(sums - totals) > allowed)
        if len(wrong):
            first = int(wrong[0])
            raise RuntimeError(
                "The rows for a footprint do not add up to its direct total: "
                f"row position {first} has {sums[first]:.12g} in its rows but "
                f"{totals[first]:.12g} in total. Please report this as a bug."
            )
        return frame, counted

    def _box_pixels(self, shapes: np.ndarray) -> np.ndarray:
        """Count roughly how many pixels each shape's bounding box holds.

        Args:
            shapes: The shapes.

        Returns:
            numpy.ndarray: One count per shape, padded by one pixel on each side.

        Examples:
            >>> breakdown._box_pixels(np.array([box(0, 0, 1, 1)]))  # doctest: +SKIP
            array([9.])
        """
        bounds = shapely.bounds(shapes).reshape(-1, 4)
        transform = self.raster.transform
        across = np.ceil((bounds[:, 2] - bounds[:, 0]) / transform.a) + 2
        down = np.ceil((bounds[:, 3] - bounds[:, 1]) / -transform.e) + 2
        return across * down

    def _pieces(self) -> tuple[np.ndarray, np.ndarray]:
        """Keep each footprint whole, and cut only the big ones into tiles.

        Tiles follow pixel edges, so no pixel is shared between two tiles of
        one footprint.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: The footprint row each piece
            came from, and the pieces, in footprint order.

        Examples:
            >>> breakdown._pieces()  # doctest: +SKIP
        """
        shapes = np.empty(len(self.geometries), dtype=object)
        shapes[:] = self.geometries
        owner = np.flatnonzero(shapely.area(shapes) > 0)
        shapes = shapes[owner]
        big = self._box_pixels(shapes) > self.pixels_per_piece
        if not big.any():
            return owner, shapes
        transform = self.raster.transform
        width, height = transform.a, -transform.e
        side = max(1, math.isqrt(self.pixels_per_piece))
        owners: list[int] = []
        pieces: list[BaseGeometry] = []
        for who, shape, cut in zip(owner, shapes, big, strict=True):
            tiles = [shape]
            if cut:
                west, south, east, north = shape.bounds
                columns = np.arange(
                    math.floor((west - transform.c) / width),
                    math.ceil((east - transform.c) / width) + side,
                    side,
                )
                rows = np.arange(
                    math.floor((transform.f - north) / height),
                    math.ceil((transform.f - south) / height) + side,
                    side,
                )
                x = transform.c + columns * width
                y = transform.f - rows * height
                left, top = np.meshgrid(x[:-1], y[:-1])
                right, bottom = np.meshgrid(x[1:], y[1:])
                cuts = shapely.intersection(
                    shape, shapely.box(left, bottom, right, top).ravel()
                )
                tiles = [
                    shapely.MultiPolygon(parts)
                    for parts in map(AntimeridianSplitter._polygonal_parts, cuts)
                    if parts
                ]
            pieces.extend(tiles)
            owners.extend([int(who)] * len(tiles))
        kept = np.empty(len(pieces), dtype=object)
        kept[:] = pieces
        return np.asarray(owners, dtype=np.int64), kept

    def _measure_batch(
        self, owner: np.ndarray, shapes: np.ndarray
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Measure some pieces and sort their pixel shares into cells.

        Args:
            owner: The footprint row of each piece.
            shapes: The pieces.

        Returns:
            tuple[pandas.DataFrame, numpy.ndarray, numpy.ndarray]: The
            ``people``, ``area`` and ``data_area`` for each footprint and cell,
            indexed by footprint position times the number of cells plus the
            cell number. Then each piece's direct total and count of pixels
            with data.

        Raises:
            RuntimeError: If exactextract does not return every piece once.

        Examples:
            >>> breakdown._measure_batch(owner, shapes)  # doctest: +SKIP
        """
        targets = gpd.GeoDataFrame(
            {_PIECE_ID: np.arange(len(shapes), dtype=np.int64)},
            geometry=list(shapes),
            crs=self.raster.crs,
        )
        found = cast(
            "pd.DataFrame",
            exact_extract(
                MaskedPopulationSource(self.raster),
                targets,
                _PIXEL_OPERATIONS,
                include_cols=_PIECE_ID,
                output="pandas",
                strategy="feature-sequential",
                max_cells_in_memory=MAX_CELLS_IN_MEMORY,
            ),
        ).sort_values(_PIECE_ID, kind="stable")
        if not np.array_equal(found[_PIECE_ID], np.arange(len(shapes))):
            raise RuntimeError("Exactextract did not return every piece exactly once.")
        piece = np.repeat(
            np.arange(len(shapes)), [len(item) for item in found["cell_id"]]
        )
        ids = np.concatenate(list(found["cell_id"])).astype(np.int64)
        coverage = np.concatenate(list(found["coverage"])).astype("float64")
        values = np.concatenate(list(found["values"])).astype("float64")
        which, cell, weight = self._split(ids, coverage, shapes, piece)
        missing = np.isnan(values[which])
        codes, keys = pd.factorize(owner[piece[which]] * self.cell_count + cell)
        rows = pd.DataFrame(
            {
                name: np.bincount(codes, weights=part, minlength=len(keys))
                for name, part in (
                    ("people", weight * np.where(missing, 0.0, values[which])),
                    ("area", weight),
                    ("data_area", np.where(missing, 0.0, weight)),
                )
            },
            index=keys,
        )
        summed = np.nan_to_num(found["sum"].to_numpy(dtype="float64"))
        count = np.nan_to_num(found["count"].to_numpy(dtype="float64"))
        return rows, summed, count

    def _split(
        self,
        ids: np.ndarray,
        coverage: np.ndarray,
        shapes: np.ndarray,
        piece: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Give each pixel's covered share to the cells it falls in.

        The footprint shapes were already cut to the grid, so their covered
        share lies on the grid.

        Args:
            ids: Each pixel's number in the raster, row by row.
            coverage: The share of each pixel the footprint covers.
            shapes: The footprint pieces.
            piece: The piece each pixel was measured for.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: For each part
            of a pixel in a cell, the pixel's position, the cell number (row
            times the number of columns, plus column) and the covered share of
            a pixel.

        Examples:
            >>> breakdown._split(ids, coverage, shapes, piece)  # doctest: +SKIP
        """
        columns, rows = self.columns, self.rows
        pixel_row, x = np.divmod(ids, self.raster.width)
        y = self.raster.height - 1 - pixel_row
        across = np.diff(columns.start)[x]
        parts = across * np.diff(rows.start)[y]
        # Most pixels lie in one cell and give it their whole covered share.
        # The others get one entry for each cell they reach into.
        one = np.flatnonzero(parts == 1)
        multi = np.flatnonzero(parts > 1)
        entry, step = _expand(parts[multi])
        many = multi[entry]
        column = columns.start[x[many]] + step % across[many]
        row = rows.start[y[many]] + step // across[many]
        weight = columns.share[column] * rows.share[row] * coverage[many]
        border = np.flatnonzero(coverage[many] < 1.0)
        if len(border):
            # Measure the footprint's true area in each part of a border pixel,
            # then scale the parts to add up to the share exactextract measured.
            # A footprint in a sliver too thin to measure keeps the split by
            # width and height.
            edge_column, edge_row = column[border], row[border]
            area = shapely.area(
                shapely.intersection(
                    shapes[piece[many[border]]],
                    shapely.box(
                        columns.low[edge_column],
                        rows.low[edge_row],
                        columns.high[edge_column],
                        rows.high[edge_row],
                    ),
                )
            )
            _, inverse = np.unique(many[border], return_inverse=True)
            measured = np.bincount(inverse, weights=area)[inverse]
            scale = np.divide(
                coverage[many[border]],
                measured,
                out=np.zeros_like(area),
                where=measured > 0,
            )
            weight[border] = np.where(measured > 0, area * scale, weight[border])
        column = np.concatenate([columns.start[x[one]], column])
        row = np.concatenate([rows.start[y[one]], row])
        return (
            np.concatenate([one, many]),
            rows.cell[row] * self.column_count + columns.cell[column],
            np.concatenate([coverage[one], weight]),
        )


def _cut_to_grid(
    geometries: list[BaseGeometry], grid: BaseGeometry, raster: DatasetReader
) -> tuple[np.ndarray, np.ndarray, list[BaseGeometry]]:
    """Find how each footprint sits on a grid that may cover part of the globe.

    Footprint area outside the grid gets no rows. It is reported like area
    outside the population raster.

    Args:
        geometries: One shape per footprint, on the population grid.
        grid: The area the grid covers.
        raster: The open population raster.

    Returns:
        tuple: True for each footprint inside the grid, within the gap the
        population raster allows at its edges. True for each footprint with no
        area inside both the grid and the raster. Each shape cut to the grid,
        so no pixel off the grid gets any of its people.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _cut_to_grid([box(0, 0, 3, 1)], box(2, 0, 3, 1), raster)
    """
    shapes = np.empty(len(geometries), dtype=object)
    shapes[:] = geometries
    coverage = RasterCoverage(raster)
    allowed = shapely.buffer(grid, coverage.gap_distance(), join_style="mitre")
    covered = np.asarray(shapely.covers(allowed, shapes), dtype=bool)
    reaching = np.flatnonzero(~np.asarray(shapely.covers(grid, shapes), dtype=bool))
    for position in reaching:
        parts = AntimeridianSplitter._polygonal_parts(
            shapely.intersection(shapes[position], grid)
        )
        shapes[position] = shapely.MultiPolygon(parts)
    empty = shapely.area(shapes) <= 0.0
    outside = empty.copy()
    # A footprint can touch the raster in one place and the grid in another
    # without any area inside both. Then it has nothing to count.
    outside[reaching] |= (
        shapely.area(shapely.intersection(shapes[reaching], coverage.outline())) <= 0.0
    )
    return covered & ~empty, outside, list(shapes)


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

    Each population pixel adds to a footprint in proportion to how much of the
    pixel the footprint covers, as in ``assign_population``. That share is then
    sorted into the grid cells of ``sum_population_to_grid``. A pixel that
    crosses a cell edge is shared between the cells by the area of the
    footprint on each side. So:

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
        grid: Required. Either a positive number, the width and height of
            each grid cell in degrees, or a two-dimensional xarray
            ``DataArray`` whose cells to use. A DataArray follows the rules
            ``assign_population`` sets for a DataArray footprint: two
            dimensions named ``x`` and ``y``, ``longitude`` and ``latitude``,
            or ``lon`` and ``lat``; a ``spatial_ref`` coordinate; and evenly
            spaced centers, with ``x`` growing and ``y`` shrinking. It must use
            the population raster's coordinate system. Its values are ignored.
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
        cells = lay_out(prepared.reader)
        on_grid = np.ones(len(prepared.geometries), dtype=bool)
        off_grid = ~on_grid
        kept = prepared.geometries
        # A cell size grid covers the whole globe. A DataArray may not.
        if grid_options is None:
            on_grid, off_grid, kept = _cut_to_grid(
                prepared.geometries, cells.outline(), prepared.reader
            )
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
        rows, counted = _CellBreakdown(kept, prepared.reader, cells).measure()
        prepared.audit.require_population_data(
            prepared.audit.data_fractions(counted),
            allow_missing_population_data=options.allow_missing_population_data,
            outside=prepared.outside | off_grid,
        )
        covered = prepared.covered & on_grid
        surface = None
        if options.allow_partial_coverage:
            surface = SurfaceCoverage.fractions(
                prepared.geometries,
                prepared.reader,
                prepared.reader.crs,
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
    owner = rows["owner"].to_numpy(dtype=np.int64)
    area = rows["area"].to_numpy(dtype="float64")
    data_area = rows["data_area"].to_numpy(dtype="float64")
    complete = (data_area > 0) & (
        area - data_area <= DATA_COMPLETE_TOLERANCE * np.minimum(area, 1.0)
    )
    columns: dict[Hashable, np.ndarray] = {
        cells.x_name: cells.x_labels[rows["column"].to_numpy()],
        cells.y_name: cells.y_labels[rows["row"].to_numpy()],
        options.population_column: np.where(data_area > 0, rows["people"], np.nan),
        DATA_FRACTION_COLUMN: np.where(
            complete, 1.0, np.clip(data_area / area, 0.0, _JUST_BELOW_ONE)
        ),
        DATA_COMPLETE_COLUMN: complete,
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
