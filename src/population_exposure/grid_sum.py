"""Add up a population raster onto a regular grid of larger cells.

A population raster can have cells that are far smaller than the cells you
want to map or compare, such as 1 kilometer cells summed into quarter-degree
cells. This module adds up the people in each larger cell, counting only the
share of each small cell that lies inside the larger one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from exactextract import exact_extract
from pydantic import BaseModel, ConfigDict, field_validator
from pyproj import CRS
from shapely.geometry import MultiPolygon, box

from population_exposure._coverage import (
    MAX_CELLS_IN_MEMORY,
    MaskedPopulationSource,
    RasterCoverage,
)
from population_exposure._crs import LongitudeCircle
from population_exposure._raster_checks import (
    SAME_CRS_CONSERVATION_TOLERANCE,
)
from population_exposure.raster import (
    normalize_raster_source,
    open_raster,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from rasterio.io import DatasetReader
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

# Rounding noise allowed when deciding where a raster edge falls on the grid.
_EDGE_ROUNDING = 1e-9


# Allow for rounding in world rasters that extend a little past a full turn.
_WORLD_ROUNDING = 1e-6

# A sparse quarter-degree grid used about 85 extra bytes per output cell.
# A dense two-degree grid processed in one chunk used about 2 KiB extra per
# cell. Allow headroom for frame copies, extraction and geometry processing.
_GRID_MEMORY_BUDGET = 1024**3
_BYTES_PER_GRID_CELL = 128
_BYTES_PER_CHUNK_CELL = 3072

# How close to the end of a longitude range a longitude may be, in degrees, and
# still count as sitting on it.
_RANGE_ROUNDING = _EDGE_ROUNDING * 1e3


class LongitudeRange(StrEnum):
    """Which range of numbers the longitudes of the grid run through.

    The same column of cells can have different longitudes. The date
    line (where the map wraps around, at 180 degrees east and 180 degrees west)
    is the awkward spot: it can be called -180 or 180. And some data counts
    east from 0 all the way round to 360. Pick the one your other table uses,
    so the two tables can be joined with an exact match on longitude and
    latitude.

    With 0.25 degree cells, the longitudes run like this:

    =======================  ==============================  =====================
    Choice                   Longitudes run from ... to ...  Date line column is
    =======================  ==============================  =====================
    ``STARTS_AT_MINUS_180``  -180.0, -179.75 ... 179.75      -180.0
    ``ENDS_AT_180``          -179.75, -179.5 ... 180.0       180.0
    ``STARTS_AT_ZERO``       0.0, 0.25 ... 359.75            180.0
    =======================  ==============================  =====================

    Greenwich is 0.0 in every choice. New York, at 74 degrees west, is -74.0 in
    the first two and 286.0 in the third. Each choice uses every number in its
    range once, so the grid has the same cells whichever you pick, and the
    people in each cell do not change. Only the numbers change, and the rows are
    ordered from north to south and, within a row, from the smallest longitude
    to the largest.

    Examples:
        >>> LongitudeRange.STARTS_AT_ZERO.renumber(np.array([-74.0, 0.0, 179.75]))
        array([286.  ,   0.  , 179.75])
        >>> LongitudeRange.ENDS_AT_180.renumber(np.array([-180.0, -179.75, 179.75]))
        array([ 180.  , -179.75,  179.75])
        >>> LongitudeRange("ends_at_180") is LongitudeRange.ENDS_AT_180
        True
    """

    STARTS_AT_MINUS_180 = "starts_at_minus_180"
    ENDS_AT_180 = "ends_at_180"
    STARTS_AT_ZERO = "starts_at_zero"

    @property
    def low(self) -> float:
        """The bottom of the range these names run through, in degrees.

        Returns:
            float: 0.0 for ``STARTS_AT_ZERO``, otherwise -180.0.

        Examples:
            >>> LongitudeRange.ENDS_AT_180.low
            -180.0
        """
        return 0.0 if self is LongitudeRange.STARTS_AT_ZERO else -180.0

    @property
    def includes_low(self) -> bool:
        """Whether the bottom of the range is itself a name.

        Returns:
            bool: False for ``ENDS_AT_180``, which runs just above -180 up to
            180. True for the other two, which start at their lowest number.

        Examples:
            >>> LongitudeRange.ENDS_AT_180.includes_low
            False
        """
        return self is not LongitudeRange.ENDS_AT_180

    def fits(self, longitudes: np.ndarray) -> np.ndarray:
        """Say which longitudes are already inside this choice's range.

        Args:
            longitudes: Longitudes in degrees.

        Returns:
            numpy.ndarray: True for each one inside the range.

        Examples:
            >>> LongitudeRange.ENDS_AT_180.fits(np.array([-180.0, 180.0]))
            array([False,  True])
        """
        high = self.low + 360.0
        if self.includes_low:
            return (longitudes >= self.low) & (longitudes < high)
        return (longitudes > self.low) & (longitudes <= high)

    def renumber(self, longitudes: np.ndarray) -> np.ndarray:
        """Give each longitude the name it has in this choice.

        A longitude that already fits the range is left exactly as it is. One
        that does not is moved by a whole number of full turns (360 degrees).
        A longitude that lies just outside either end of the range, by only
        rounding noise, is put on the end that the range includes.

        Args:
            longitudes: Longitudes in degrees. Any whole number of turns away
                from the range is fine.

        Returns:
            numpy.ndarray: The same places, with longitudes in this choice's range.

        Examples:
            >>> LongitudeRange.STARTS_AT_MINUS_180.renumber(np.array([180.0, 90.0]))
            array([-180.,   90.])
            >>> LongitudeRange.STARTS_AT_MINUS_180.renumber(np.array([179.9999995]))
            array([179.9999995])
        """
        high = self.low + 360.0
        included_end = self.low if self.includes_low else high
        near_an_end = (np.abs(longitudes - self.low) <= _RANGE_ROUNDING) | (
            np.abs(longitudes - high) <= _RANGE_ROUNDING
        )
        settled = np.where(
            ~self.fits(longitudes) & near_an_end, included_end, longitudes
        )
        turns = (settled - self.low) / 360.0
        turns = np.floor(turns) if self.includes_low else np.ceil(turns) - 1.0
        return np.where(self.fits(settled), settled, settled - 360.0 * turns)

    def apply(self, frame: pd.DataFrame, cell_size: float) -> pd.DataFrame:
        """Renumber the longitudes of a grid, and put its rows in order.

        A column is named as a whole number of cells times ``cell_size``, such
        as ``2859 * 0.1``, when it already is one apart from rounding noise. This is one common way to build a grid, for
        example with ``np.arange``. It matters for sizes like 0.1 that a
        computer cannot store exactly: moving -74.1 by 360 degrees gives 285.9,
        but ``2859 * 0.1`` is 285.90000000000003, and an exact join needs the
        same number. A table built another way, such as with ``np.linspace``,
        can hold a slightly different number for the same place.

        Args:
            frame: A grid with ``longitude`` and ``latitude`` columns.
            cell_size: Width of each grid cell, in degrees.

        Returns:
            pd.DataFrame: A new table with this choice's longitudes. Rows run
            from north to south, and within a row from the smallest longitude
            to the largest.

        Examples:
            >>> grid = pd.DataFrame(
            ...     {"longitude": [-180.0, 0.0], "latitude": [0.0, 0.0]}
            ... )
            >>> LongitudeRange.STARTS_AT_ZERO.apply(grid, 0.25)["longitude"].tolist()
            [0.0, 180.0]
        """
        longitudes = self._labels(
            frame["longitude"].to_numpy(dtype="float64"), cell_size
        )
        return (
            frame.assign(longitude=longitudes)
            .sort_values(
                ["latitude", "longitude"], ascending=[False, True], kind="stable"
            )
            .reset_index(drop=True)
        )

    def _labels(self, centers: np.ndarray, cell_size: float) -> np.ndarray:
        """Number the cell centers in this range, with exact labels for joins.

        Args:
            centers: The cell centers in degrees.
            cell_size: The nominal width of a cell, in degrees.

        Returns:
            numpy.ndarray: A label for each center, in the original order.

        Examples:
            >>> LongitudeRange.STARTS_AT_ZERO._labels(np.array([-0.1]), 0.1).tolist()
            [359.90000000000003]
        """
        moved = self.renumber(centers)
        whole_cells = np.rint(moved / cell_size) * cell_size
        # Only floating-point noise is cleaned up. When a full turn is not a
        # whole number of cells, the columns keep the numbers they were moved to.
        is_noise = np.abs(whole_cells - moved) <= _RANGE_ROUNDING
        return np.where(is_noise & self.fits(whole_cells), whole_cells, moved)


class GridOptions(BaseModel):
    """The checked choices that describe the grid to build.

    Args:
        cell_size: Width and height of each grid cell, in degrees.
        longitude_range: Which range of numbers the longitudes run through, as a
            ``LongitudeRange`` choice or its text value.
        rows_per_chunk: How many rows of grid cells to add up at one time.

    Raises:
        ValueError: If a choice cannot be used.

    Cell labels are normally multiples of ``cell_size``. An edge cell whose
    nominal center falls outside the globe is labeled at its clipped midpoint.

    Examples:
        >>> GridOptions(cell_size=0.25).rows_per_chunk
        4
        >>> try:
        ...     GridOptions(cell_size=0)
        ... except ValueError as error:
        ...     print("cell_size must be a positive number of degrees." in str(error))
        True
    """

    model_config = ConfigDict(frozen=True)

    cell_size: float
    longitude_range: LongitudeRange = LongitudeRange.STARTS_AT_MINUS_180
    rows_per_chunk: int = 4

    @field_validator("cell_size")
    @classmethod
    def _positive_size(cls, value: float) -> float:
        """Require a real, positive cell size.

        Args:
            value: The cell size in degrees.

        Returns:
            float: The same value.

        Raises:
            ValueError: If it is not a positive, finite number.

        Examples:
            >>> GridOptions._positive_size(0.5)
            0.5
        """
        if not math.isfinite(value) or value <= 0:
            raise ValueError("cell_size must be a positive number of degrees.")
        return value

    @field_validator("rows_per_chunk")
    @classmethod
    def _positive_rows(cls, value: int) -> int:
        """Require at least one row per chunk.

        Args:
            value: Rows of cells per chunk.

        Returns:
            int: The same value.

        Raises:
            ValueError: If it is less than one.

        Examples:
            >>> GridOptions._positive_rows(2)
            2
        """
        if value < 1:
            raise ValueError("rows_per_chunk must be at least 1.")
        return value


def _check_grid_memory(options: GridOptions) -> None:
    """Reject a grid whose estimated working memory exceeds the budget.

    Args:
        options: The grid choices.

    Raises:
        ValueError: If the grid would exceed the memory budget.

    Examples:
        >>> _check_grid_memory(GridOptions(cell_size=0.25))
    """
    columns = 360.0 / options.cell_size
    rows = 180.0 / options.cell_size
    if math.isfinite(columns) and math.isfinite(rows):
        # Each pole or end of the turn can leave a partial cell.
        width = math.ceil(columns) + 1
        height = math.ceil(rows) + 1
        output_bytes = width * height * _BYTES_PER_GRID_CELL
        chunk_bytes = (
            width * min(height, options.rows_per_chunk) * _BYTES_PER_CHUNK_CELL
        )
        if output_bytes + chunk_bytes <= _GRID_MEMORY_BUDGET:
            return
    raise ValueError(
        "The grid would exceed the estimated 1 GiB memory budget. "
        "Increase cell_size, or reduce rows_per_chunk to use less working memory."
    )


@dataclass(frozen=True, slots=True)
class _Axis:
    """The cells along one direction of the grid.

    Args:
        edges: Lower and upper edge of every cell, as an array of pairs, in
            increasing order.
        centers: Center of every cell.
    """

    edges: np.ndarray
    centers: np.ndarray

    @classmethod
    def cover(
        cls,
        low: float,
        high: float,
        options: GridOptions,
    ) -> _Axis:
        """Lay out cells that cover a span, clipped to its ends.

        Args:
            low: Start of the span, in degrees.
            high: End of the span, in degrees.
            options: The grid choices.

        Returns:
            _Axis: Every cell that touches the span. The first and last cells
            are cut off at the span's ends.

        Examples:
            >>> axis = _Axis.cover(-1.0, 1.0, GridOptions(cell_size=1.0))
            >>> axis.centers.tolist()
            [-1.0, 0.0, 1.0]
            >>> axis.edges.tolist()
            [[-1.0, -0.5], [-0.5, 0.5], [0.5, 1.0]]
        """
        size = options.cell_size
        shift = -0.5
        first = math.floor(low / size - shift + _EDGE_ROUNDING)
        last = math.ceil(high / size - shift - _EDGE_ROUNDING) - 1
        steps = np.arange(first, last + 1, dtype="float64")
        lower = np.clip((steps + shift) * size, low, high)
        upper = np.clip((steps + shift + 1) * size, low, high)
        centers = (steps + shift + 0.5) * size
        return cls(np.column_stack([lower, upper]), centers)

    def centers_in_cells(self) -> np.ndarray:
        """Use a clipped cell's midpoint if its nominal center falls outside.

        Returns:
            numpy.ndarray: The labels for the cells in their original order.

        Examples:
            >>> axis = _Axis.cover(-90.0, 90.0, GridOptions(cell_size=7.0))
            >>> axis.centers_in_cells()[[0, -1]].tolist()
            [-88.75, 88.75]
        """
        lower, upper = self.edges.T
        clipped = np.clip(self.centers, lower, upper)
        outside = np.abs(self.centers - clipped) > _EDGE_ROUNDING
        return np.where(outside, self.edges.mean(axis=1), clipped)


@dataclass(frozen=True, slots=True)
class _CellLayout:
    """Where every grid cell sits, with the raster's bounds.

    Args:
        longitudes: The output labels and cell edges. The edges are shifted
            to the raster's turn and may extend past the end of that turn.
        latitudes: The cells from north to south.
        raster_bounds: West, south, east and north edges of the raster.
    """

    longitudes: _Axis
    latitudes: _Axis
    raster_bounds: tuple[float, float, float, float]

    @classmethod
    def for_raster(cls, raster: DatasetReader, options: GridOptions) -> _CellLayout:
        """Lay out the grid over a raster.

        Args:
            raster: An open raster in degrees of longitude and latitude.
            options: The grid choices.

        Returns:
            _CellLayout: The cells of the whole globe, whatever part of it the
            raster reaches. Latitudes run from -90 to 90 and longitudes make
            one full turn. When the seam is wrapped, the cell centered on 180
            degrees is dropped and its sliver is added to the cell centered
            on -180 degrees.

        Raises:
            ValueError: If the raster is not in longitude and latitude, if it
                is tilted (rotated or sheared) instead of having north at the
                top, if it uses a non-Greenwich prime meridian, or if it spans
                more than 360 degrees of longitude.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     _CellLayout.for_raster(raster, GridOptions(cell_size=0.25))
        """
        crs = None if raster.crs is None else CRS.from_wkt(raster.crs.to_wkt())
        circle = (
            None
            if crs is None
            else LongitudeCircle.from_crs(crs, parameter="population")
        )
        if circle is None or not math.isclose(circle.half_turn, 180.0, abs_tol=1e-9):
            raise ValueError(
                "The population raster must use longitude and latitude in degrees "
                "to be added up onto a grid."
            )
        meridian = None if crs is None else crs.prime_meridian
        if meridian is None or meridian.longitude != 0.0:
            raise ValueError(
                "The population raster must use Greenwich as its prime meridian."
            )
        if raster.transform.b != 0 or raster.transform.d != 0:
            raise ValueError(
                "The population raster is tilted. Only rasters with north at the "
                "top can be added up onto a grid."
            )
        west, south, east, north = raster.bounds
        if east - west > 360.0 + _WORLD_ROUNDING:
            raise ValueError(
                "The population raster spans more than 360 degrees of longitude."
            )
        longitudes = _Axis.cover(-180.0, 180.0, options)
        latitudes = _Axis.cover(-90.0, 90.0, options)
        latitudes = _Axis(latitudes.edges[::-1], latitudes.centers_in_cells()[::-1])
        # Join the two halves of a date-line cell before shifting the edges.
        # The labels stay fixed regardless of how the raster stores longitude.
        if len(longitudes.centers) > 1 and math.isclose(
            longitudes.centers[-1] - longitudes.centers[0],
            360.0,
            rel_tol=0.0,
            abs_tol=2 * _RANGE_ROUNDING,
        ):
            longitudes.edges[0, 0] = longitudes.edges[-1, 0] - 360.0
            longitudes = _Axis(longitudes.edges[:-1], longitudes.centers[:-1])
        edges = longitudes.edges
        if len(edges) == 1:
            edges = np.array([[west, max(west + 360.0, east)]])
        else:
            # Shift both edges by the same amount, then split cells as needed
            # where the raster's longitude range wraps.
            turns = np.floor((edges[:, 0] - west) / 360.0)
            edges = edges - turns[:, None] * 360.0
        labels = options.longitude_range._labels(
            longitudes.centers_in_cells(), options.cell_size
        )
        order = np.argsort(labels, kind="stable")
        return cls(
            _Axis(edges[order], labels[order]), latitudes, (west, south, east, north)
        )

    def chunks(self, rows: int) -> Iterator[range]:
        """Split the rows of cells into runs.

        Args:
            rows: The most rows in one run.

        Yields:
            range: The row numbers in each run.

        Examples:
            >>> axis = _Axis.cover(0.0, 3.0, GridOptions(cell_size=1.0))
            >>> box_ = (0.0, 0.0, 3.0, 3.0)
            >>> layout = _CellLayout(axis, axis, box_)
            >>> [list(run) for run in layout.chunks(2)]
            [[0, 1], [2, 3]]
        """
        total = len(self.latitudes.centers)
        for start in range(0, total, rows):
            yield range(start, min(start + rows, total))

    def reached(self, rows: range) -> tuple[np.ndarray, np.ndarray]:
        """Find the cells in a run of rows that share some area with the raster.

        Args:
            rows: Row numbers, counted from the north.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: The position of each cell in
            the run, counting along each row from the west, and the area of
            each. Both are empty when the raster reaches none of them.

        Examples:
            >>> axis = _Axis.cover(0.0, 2.0, GridOptions(cell_size=1.0))
            >>> box_ = (0.0, 0.0, 2.0, 2.0)
            >>> positions, shapes = _CellLayout(axis, axis, box_).reached(range(0, 1))
            >>> positions.tolist()
            [0, 1, 2]
        """
        west, south, east, north = self.raster_bounds
        lon = self.longitudes.edges
        lat = self.latitudes.edges[list(rows)]
        in_columns = (lon[:, 0] < east) | (lon[:, 1] > west + 360.0)
        in_rows = (lat[:, 1] > south) & (lat[:, 0] < north)
        grid = np.outer(in_rows, in_columns)
        reached = np.flatnonzero(grid.ravel())
        count = len(self.longitudes.centers)
        shapes = np.asarray(
            [
                self.footprint(int(position % count), rows[int(position // count)])
                for position in reached
            ],
            dtype=object,
        )
        return reached, shapes

    def footprint(self, column: int, row: int) -> BaseGeometry:
        """Build the area one cell covers.

        Args:
            column: Position from the west.
            row: Position from the north.

        Returns:
            BaseGeometry: The cell. The cell on the seam is two pieces, one at
            each end of the raster.

        Examples:
            >>> axis = _Axis.cover(0.0, 2.0, GridOptions(cell_size=1.0))
            >>> box_ = (0.0, 0.0, 2.0, 2.0)
            >>> _CellLayout(axis, axis, box_).footprint(0, 0).bounds
            (0.0, 0.0, 0.5, 0.5)
        """
        west, east = self.longitudes.edges[column]
        south, north = self.latitudes.edges[row]
        raster_west, _, raster_east, _ = self.raster_bounds
        seam = raster_west + 360.0
        if east <= seam or len(self.longitudes.edges) == 1:
            # Keep a tiny overhang from rounding at the end of a full turn.
            main: Polygon = box(
                west, south, max(east, raster_east) if east == seam else east, north
            )
            return main
        return MultiPolygon(
            [
                box(west, south, max(seam, raster_east), north),
                box(raster_west, south, east - 360.0, north),
            ]
        )


class GridSums:
    """Adds up a population raster onto grid cells, one band of rows at a time.

    Args:
        raster: An open population raster in degrees.
        layout: Where the grid cells sit.
        rows_per_chunk: How many rows of cells to handle at one time.

    Examples:
        >>> GridSums.__name__
        'GridSums'
    """

    def __init__(
        self,
        raster: DatasetReader,
        layout: _CellLayout,
        rows_per_chunk: int,
    ) -> None:
        """Remember the raster and the grid.

        Args:
            raster: An open population raster in degrees.
            layout: Where the grid cells sit.
            rows_per_chunk: How many rows of cells to handle at one time.

        Examples:
            >>> GridSums.__init__.__name__
            '__init__'
        """
        self.raster = raster
        self.layout = layout
        self.rows_per_chunk = rows_per_chunk

    def frame(self) -> pd.DataFrame:
        """Add up every row of cells and join the answers.

        Returns:
            pd.DataFrame: One row per cell, from north to south and from the
            smallest longitude to the largest, with ``longitude``, ``latitude``,
            ``population``, ``population_data_fraction`` and
            ``population_data_complete``.

        Examples:
            >>> GridSums.frame.__name__
            'frame'
        """
        parts = [self._chunk(rows) for rows in self.layout.chunks(self.rows_per_chunk)]
        return pd.concat(parts, ignore_index=True)

    def _chunk(self, rows: range) -> pd.DataFrame:
        """Add up one run of rows of cells.

        Args:
            rows: Row numbers, counted from the north.

        Returns:
            pd.DataFrame: One row per cell in the run.

        Examples:
            >>> GridSums._chunk.__name__
            '_chunk'
        """
        layout = self.layout
        count = len(layout.longitudes.centers)
        total = count * len(rows)
        counted = np.zeros(total)
        summed = np.zeros(total)
        fraction = np.zeros(total)
        complete = np.zeros(total, dtype=bool)
        # Only cells that share some area with the raster need any work. The
        # rest sit where the source has no data at all, so they stay NaN with
        # a data fraction of 0.
        reached, footprints = layout.reached(rows)
        if len(reached):
            self._add_up(footprints, counted, summed, reached)
            coverage = RasterCoverage(self.raster)
            fraction[reached] = coverage.data_fractions(counted[reached], footprints)
            # data_fractions is exactly 1 only for complete cells.
            complete[reached] = fraction[reached] == 1.0
        # Whole cells with no data are NaN, never zero. Real zeros stay zero.
        people = np.where(counted > 0, summed, np.nan)
        return pd.DataFrame(
            {
                "longitude": np.tile(layout.longitudes.centers, len(rows)),
                "latitude": np.repeat(layout.latitudes.centers[list(rows)], count),
                "population": people,
                "population_data_fraction": fraction,
                "population_data_complete": complete,
            }
        )

    def _add_up(
        self,
        footprints: np.ndarray,
        counted: np.ndarray,
        summed: np.ndarray,
        reached: np.ndarray,
    ) -> None:
        """Read the raster under the cells that touch it and fill in the totals.

        Args:
            footprints: The area of each cell in ``reached``.
            counted: Where to put each cell's count of cells with data. Changed
                in place.
            summed: Where to put each cell's sum of population. Changed in
                place.
            reached: The position of each footprint in ``counted`` and
                ``summed``.

        Examples:
            >>> GridSums._add_up.__name__
            '_add_up'
        """
        # The cell on the seam has two pieces at opposite ends of the raster.
        # Each piece is extracted on its own, because one shape holding both
        # would make the extraction read every pixel between them. The pieces'
        # sums and counts are added back together for the cell.
        pieces = [
            (position, piece)
            for position, footprint in zip(reached, footprints, strict=True)
            for piece in shapely.get_parts(footprint)
        ]
        owners = np.array([position for position, _ in pieces])
        targets = gpd.GeoDataFrame(
            geometry=[piece for _, piece in pieces], crs=self.raster.crs
        )
        found = exact_extract(
            MaskedPopulationSource(self.raster),
            targets,
            ["sum", "count"],
            strategy="feature-sequential",
            max_cells_in_memory=MAX_CELLS_IN_MEMORY,
            output="pandas",
        )
        np.add.at(
            counted, owners, np.nan_to_num(found["count"].to_numpy(dtype="float64"))
        )
        np.add.at(summed, owners, np.nan_to_num(found["sum"].to_numpy(dtype="float64")))


def sum_population_to_grid(
    population: PopulationSource,
    *,
    cell_size: float = 0.25,
    longitude_range: LongitudeRange | str = LongitudeRange.STARTS_AT_MINUS_180,
    rows_per_chunk: int = 4,
) -> pd.DataFrame:
    """Add up a population raster onto a regular grid of larger cells.

    Each grid cell gets the people from every population cell it overlaps,
    counting only the overlapping share of each one, so the total number of
    people stays the same. Shares are measured on the flat grid of longitude
    and latitude degrees, not on the ground. The raster is read a few rows of
    grid cells at a time, so a world file never has to be loaded whole.

    The grid covers the whole globe, whatever part of it the raster reaches.
    Tables with the same grid labels can be joined with ``pandas.merge`` on
    longitude and latitude. The labels are normally multiples of
    ``cell_size``. For example, the quarter-degree cell labeled 0.0 covers
    -0.125 to 0.125. At the poles and the date line, cells are clipped to the
    globe. If a nominal center falls outside its clipped cell, the label is
    the midpoint of the clipped cell. The quarter-degree date-line column
    spans -180.125 to -179.875, with its western half wrapping to the eastern
    side of the globe. Those halves form one column. The grid stays fixed
    if the raster stores longitudes a full turn away.

    Missing is never confused with zero. A cell with no population data at all
    is ``NaN``, whether the source has no-data there, such as ocean, or does not
    reach that far, such as the polar rows a raster stops short of. Both get a
    ``population_data_fraction`` of 0. A cell with partial data keeps the sum of
    the pixels that have data, and a real zero stays 0.

    ``longitude_range`` picks the range of numbers the longitudes run through, so the table
    can be joined to another one with an exact match. With 0.25 degree cells:

    * ``STARTS_AT_MINUS_180`` runs from -180.0, -179.75 ... 179.75. This is
      the default.
    * ``ENDS_AT_180`` runs from -179.75, -179.5 ... 180.0.
    * ``STARTS_AT_ZERO`` runs from 0.0, 0.25 ... 359.75.

    The first run on a file also checks every population cell, the same way
    ``assign_population`` does, and remembers the answer for next time.

    Args:
        population: A population GeoTIFF path, a ``PopulationGrid``, or a
            catalog choice such as the ones ``assign_population`` accepts. It
            must have one band and use longitude and latitude in degrees with
            Greenwich as its prime meridian.
        cell_size: Width and height of each grid cell, in degrees.
        longitude_range: Which range of numbers the longitudes run through, as a
            ``LongitudeRange`` choice or its text value, such as
            ``"starts_at_zero"``. The people in each cell do not change.
        rows_per_chunk: How many rows of grid cells to add up at one time.
            Smaller numbers use less memory. The estimated memory for the
            result and its processing chunks must fit in 1 GiB.

    Returns:
        pd.DataFrame: One row per cell, from north to south and, within a row,
        from the smallest longitude to the largest, with these columns:

        * ``longitude`` and ``latitude``: the cell's labels, in degrees.
          ``longitude`` runs through the range ``longitude_range`` picks.
        * ``population``: the people in the cell. NaN when no part of the cell
          has population data.
        * ``population_data_fraction``: the share, from 0 to 1, of the cell's
          area that has population data. Area the raster does not reach and
          no-data pixels both count as missing. It is 0 where ``population``
          is NaN.
        * ``population_data_complete``: True when the missing area is under
          0.001 of both the output cell's area and one source pixel's area.

        The table's ``attrs`` hold ``population_source`` (the same details the
        vector and raster paths record) and ``population_grid`` (the
        ``cell_size`` and ``longitude_range`` used).

    Raises:
        ValueError: If a choice cannot be used, the raster is not in degrees
            of longitude and latitude or fails the population checks, or the
            people in the grid do not match the people in the raster.

    Examples:
        >>> cells = sum_population_to_grid("world.tif")  # doctest: +SKIP
        >>> cells.columns.tolist()  # doctest: +SKIP
        ['longitude', 'latitude', 'population', 'population_data_fraction', 'population_data_complete']
        >>> cells.population.sum()  # doctest: +SKIP
        8057445205.0
    """
    from population_exposure._validation_cache import PopulationCheck
    from population_exposure.populations._api import ResolvedPopulation

    options = GridOptions(
        cell_size=cell_size,
        longitude_range=longitude_range,
        rows_per_chunk=rows_per_chunk,
    )
    _check_grid_memory(options)
    resolved = ResolvedPopulation.from_input(population)
    source = normalize_raster_source(resolved.source, parameter="population")
    check = PopulationCheck()
    seen = check.identify(resolved)
    with open_raster(source, parameter="population") as raster:
        source_total = check.total(raster, resolved, seen)
        layout = _CellLayout.for_raster(raster, options)
        metadata = resolved.metadata_for(raster, total=source_total)
        cells = GridSums(
            raster,
            layout,
            options.rows_per_chunk,
        )
        frame = cells.frame()
    problem = _problem_with_cells(frame, layout, source_total)
    if problem is not None:
        raise ValueError(problem)
    frame.attrs = {
        "population_source": dict(metadata),
        "population_grid": {
            "cell_size": options.cell_size,
            "longitude_range": options.longitude_range.value,
        },
    }
    return frame


def _problem_with_cells(
    frame: pd.DataFrame,
    layout: _CellLayout,
    source_total: float,
) -> str | None:
    """Find a problem with the grid, if it has one.

    Args:
        frame: The grid from ``GridSums.frame``.
        layout: Where the grid cells sit.
        source_total: The people in the whole population raster.

    Returns:
        str | None: A plain description of the problem when the cell count is
        wrong, a value is negative or out of range, or the total differs from
        the raster's by more than the allowed share. None when all is well.

    Examples:
        >>> _problem_with_cells.__name__
        '_problem_with_cells'
    """
    expected = len(layout.longitudes.centers) * len(layout.latitudes.centers)
    if len(frame) != expected:
        return f"The grid has {len(frame)} cells; expected {expected}."
    people = frame["population"].to_numpy(dtype="float64")
    if (people[~np.isnan(people)] < 0).any():
        return "The grid has negative population."
    if not frame["population_data_fraction"].between(0.0, 1.0).all():
        return "The grid has a data fraction outside 0 to 1."
    total = float(people[~np.isnan(people)].sum(dtype="float64"))
    allowed = SAME_CRS_CONSERVATION_TOLERANCE * max(1.0, abs(source_total))
    if abs(total - source_total) > allowed:
        return (
            "Population was not conserved while adding it up onto the grid. "
            f"Expected {source_total:.12g} but got {total:.12g}."
        )
    return None
