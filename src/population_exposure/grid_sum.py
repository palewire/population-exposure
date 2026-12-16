"""Add up a population raster onto a regular grid of larger cells.

A population raster can have cells that are far smaller than the cells you
want to map or compare, such as 1 kilometer cells summed into quarter-degree
cells. This module adds up the people in each larger cell, counting only the
share of each small cell that lies inside the larger one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from exactextract import exact_extract
from pydantic import BaseModel, ConfigDict, field_validator
from pyproj import CRS
from shapely.geometry import MultiPolygon, box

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

# Most of the map cells exactextract may hold in memory at one time.
_MAX_CELLS_IN_MEMORY = 1_000_000


class GridOptions(BaseModel):
    """The checked choices that describe the grid to build.

    Args:
        cell_size: Width and height of each grid cell, in degrees.
        centers_on_multiples: True to put cell centers on multiples of
            ``cell_size`` (so 0.25 degree cells are centered on -0.25, 0.0,
            0.25 and cover -0.125 to 0.125). False to put cell edges on
            multiples of ``cell_size`` instead.
        wrap_seam: True to treat the line at -180 and 180 degrees as one place
            when cells are centered on multiples of ``cell_size``.
        fill_value: What to put in cells with no population data, or None to
            leave them as NaN.
        rows_per_chunk: How many rows of grid cells to add up at one time.

    Raises:
        ValueError: If a choice cannot be used.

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
    centers_on_multiples: bool = True
    wrap_seam: bool = True
    fill_value: float | None = None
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

    @field_validator("fill_value")
    @classmethod
    def _real_fill(cls, value: float | None) -> float | None:
        """Require a fill value that is a real, non-negative number.

        Args:
            value: The fill value, or None.

        Returns:
            float | None: The same value.

        Raises:
            ValueError: If it is NaN, infinite or negative.

        Examples:
            >>> GridOptions._real_fill(0.0)
            0.0
        """
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("fill_value must be a non-negative real number or None.")
        return value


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
        shift = -0.5 if options.centers_on_multiples else 0.0
        first = math.floor(low / size - shift + _EDGE_ROUNDING)
        last = math.ceil(high / size - shift - _EDGE_ROUNDING) - 1
        steps = np.arange(first, last + 1, dtype="float64")
        lower = np.clip((steps + shift) * size, low, high)
        upper = np.clip((steps + shift + 1) * size, low, high)
        centers = (steps + shift + 0.5) * size
        return cls(np.column_stack([lower, upper]), centers)


@dataclass(frozen=True, slots=True)
class _CellLayout:
    """Where every grid cell sits, with the raster's bounds.

    Args:
        longitudes: The cells from west to east.
        latitudes: The cells from north to south.
        wraps: True when the last column also covers the first.
        bounds: West, south, east and north edges of the raster.
    """

    longitudes: _Axis
    latitudes: _Axis
    wraps: bool
    bounds: tuple[float, float, float, float]

    @classmethod
    def for_raster(cls, raster: DatasetReader, options: GridOptions) -> _CellLayout:
        """Lay out the grid over a raster.

        Args:
            raster: An open raster in degrees of longitude and latitude.
            options: The grid choices.

        Returns:
            _CellLayout: The cells. When the seam is wrapped, the cell centered
            on 180 degrees is dropped and its sliver is added to the cell
            centered on -180 degrees.

        Raises:
            ValueError: If the raster is not in longitude and latitude, if it
                is tilted (rotated or sheared) instead of having north at the
                top, or if it stores its values with a scale or offset.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     _CellLayout.for_raster(raster, GridOptions(cell_size=0.25))
        """
        circle = (
            None
            if raster.crs is None
            else LongitudeCircle.from_crs(
                CRS.from_wkt(raster.crs.to_wkt()), parameter="population"
            )
        )
        if circle is None or not math.isclose(circle.half_turn, 180.0, abs_tol=1e-9):
            raise ValueError(
                "The population raster must use longitude and latitude in degrees "
                "to be added up onto a grid."
            )
        if raster.transform.b != 0 or raster.transform.d != 0:
            raise ValueError(
                "The population raster is tilted. Only rasters with north at the "
                "top can be added up onto a grid."
            )
        if any(scale != 1.0 for scale in raster.scales) or any(
            offset != 0.0 for offset in raster.offsets
        ):
            raise ValueError(
                "The population raster stores its values with a scale or offset. "
                "The checks and the grid sums would read different numbers, so "
                "it cannot be added up onto a grid. Write the real population "
                "counts into the file first."
            )
        west, south, east, north = raster.bounds
        longitudes = _Axis.cover(west, east, options)
        latitudes = _Axis.cover(south, north, options)
        latitudes = _Axis(latitudes.edges[::-1], latitudes.centers[::-1])
        spans_world = (
            abs(west + 180.0) <= _EDGE_ROUNDING * 1e3
            and abs(east - 180.0) <= _EDGE_ROUNDING * 1e3
        )
        wraps = (
            options.wrap_seam
            and options.centers_on_multiples
            and spans_world
            and len(longitudes.centers) > 1
            and math.isclose(
                longitudes.centers[0], -180.0, abs_tol=_EDGE_ROUNDING * 1e3
            )
            and math.isclose(
                longitudes.centers[-1], 180.0, abs_tol=_EDGE_ROUNDING * 1e3
            )
        )
        if wraps:
            longitudes = _Axis(longitudes.edges[:-1], longitudes.centers[:-1])
        return cls(longitudes, latitudes, wraps, (west, south, east, north))

    def chunks(self, rows: int) -> Iterator[range]:
        """Split the rows of cells into runs.

        Args:
            rows: The most rows in one run.

        Yields:
            range: The row numbers in each run.

        Examples:
            >>> axis = _Axis.cover(0.0, 3.0, GridOptions(cell_size=1.0))
            >>> layout = _CellLayout(axis, axis, False, (0.0, 0.0, 3.0, 3.0))
            >>> [list(run) for run in layout.chunks(2)]
            [[0, 1], [2, 3]]
        """
        total = len(self.latitudes.centers)
        for start in range(0, total, rows):
            yield range(start, min(start + rows, total))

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
            >>> _CellLayout(axis, axis, False, (0.0, 0.0, 2.0, 2.0)).footprint(
            ...     0, 0
            ... ).bounds
            (0.0, 0.0, 0.5, 0.5)
        """
        west, east = self.longitudes.edges[column]
        south, north = self.latitudes.edges[row]
        main: Polygon = box(west, south, east, north)
        if self.wraps and column == 0:
            sliver_west = self.longitudes.edges[-1][1]
            sliver = box(sliver_west, south, self.bounds[2], north)
            return MultiPolygon([main, sliver])
        return main


class GridSums:
    """Adds up a population raster onto grid cells, one band of rows at a time.

    Args:
        raster: An open population raster in degrees.
        layout: Where the grid cells sit.
        fill_value: What to put in cells without data, or None for NaN.
        rows_per_chunk: How many rows of cells to handle at one time.

    Examples:
        >>> GridSums.__name__
        'GridSums'
    """

    def __init__(
        self,
        raster: DatasetReader,
        layout: _CellLayout,
        fill_value: float | None,
        rows_per_chunk: int,
    ) -> None:
        """Remember the raster and the grid.

        Args:
            raster: An open population raster in degrees.
            layout: Where the grid cells sit.
            fill_value: What to put in cells without data, or None for NaN.
            rows_per_chunk: How many rows of cells to handle at one time.

        Examples:
            >>> GridSums.__init__.__name__
            '__init__'
        """
        self.raster = raster
        self.layout = layout
        self.fill_value = fill_value
        self.rows_per_chunk = rows_per_chunk

    def frame(self) -> pd.DataFrame:
        """Add up every row of cells and join the answers.

        Returns:
            pd.DataFrame: One row per cell, from the north-west corner, with
            ``longitude``, ``latitude``, ``population`` and ``data_fraction``.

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
        columns = range(len(layout.longitudes.centers))
        cells = [(c, r) for r in rows for c in columns]
        footprints = [layout.footprint(c, r) for c, r in cells]
        # The cell on the seam has two pieces at opposite ends of the raster.
        # Each piece is extracted on its own, because one shape holding both
        # would make the extraction read every pixel between them. The pieces'
        # sums and counts are added back together for the cell.
        pieces = [
            (position, piece)
            for position, footprint in enumerate(footprints)
            for piece in shapely.get_parts(footprint)
        ]
        owners = np.array([position for position, _ in pieces])
        targets = gpd.GeoDataFrame(
            geometry=[piece for _, piece in pieces], crs=self.raster.crs
        )
        found = exact_extract(
            self.raster,
            targets,
            ["sum", "count"],
            strategy="feature-sequential",
            max_cells_in_memory=_MAX_CELLS_IN_MEMORY,
            output="pandas",
        )
        counted = np.zeros(len(footprints))
        np.add.at(
            counted, owners, np.nan_to_num(found["count"].to_numpy(dtype="float64"))
        )
        summed = np.zeros(len(footprints))
        np.add.at(summed, owners, np.nan_to_num(found["sum"].to_numpy(dtype="float64")))
        # The determinant is the area of one population cell, whatever the
        # transform looks like.
        pixel_area = abs(self.raster.transform.determinant)
        area = shapely.area(np.asarray(footprints)) / pixel_area
        fraction = np.clip(np.nan_to_num(counted / area), 0.0, 1.0)
        people = np.where(fraction > 0, summed, np.nan)
        if self.fill_value is not None:
            people = np.where(np.isnan(people), self.fill_value, people)
        return pd.DataFrame(
            {
                "longitude": [layout.longitudes.centers[c] for c, _ in cells],
                "latitude": [layout.latitudes.centers[r] for _, r in cells],
                "population": people,
                "data_fraction": fraction,
            }
        )


def sum_population_to_grid(
    population: PopulationSource,
    *,
    cell_size: float = 0.25,
    centers_on_multiples: bool = True,
    wrap_seam: bool = True,
    fill_value: float | None = None,
    rows_per_chunk: int = 4,
) -> pd.DataFrame:
    """Add up a population raster onto a regular grid of larger cells.

    Each grid cell gets the people from every population cell it overlaps,
    counting only the overlapping share of each one, so the total number of
    people stays the same. Shares are measured on the flat grid of longitude
    and latitude degrees, not on the ground. The raster is read a few rows of
    grid cells at a time, so a world file never has to be loaded whole.

    The grid covers the raster's edges. Cells at the edges are cut off at the
    raster, so the last cell next to the pole is shorter than the others. With
    ``centers_on_multiples`` and a raster that covers the whole world, the
    first column is centered on -180 degrees and covers -180.125 to -179.875
    for 0.25 degree cells. Its western half is past the raster's edge, so the
    matching sliver at the eastern end of the raster is added to it
    (``wrap_seam``). Without that, the sliver gets a column of its own,
    centered on 180 degrees.

    The first run on a file also checks every population cell, the same way
    ``assign_population`` does, and remembers the answer for next time.

    Args:
        population: A population GeoTIFF path, a ``PopulationGrid``, or a
            catalog choice such as the ones ``assign_population`` accepts. It
            must have one band and use longitude and latitude in degrees.
        cell_size: Width and height of each grid cell, in degrees.
        centers_on_multiples: True to center cells on multiples of
            ``cell_size``. False to put cell edges on multiples of
            ``cell_size`` instead.
        wrap_seam: True to fold the sliver at the east end of a world raster
            into the first column. Ignored unless the cells are centered on
            multiples and the raster covers -180 to 180 degrees.
        fill_value: What to put in cells that have no population data. The
            default, None, leaves them as NaN so missing data is never
            mistaken for an empty place. Pass 0.0 to fill zeros.
        rows_per_chunk: How many rows of grid cells to add up at one time.
            Smaller numbers use less memory.

    Returns:
        pd.DataFrame: One row per cell, from north to south and from west to
        east, with these columns:

        * ``longitude`` and ``latitude``: the cell's center, in degrees.
        * ``population``: the people in the cell. NaN when no part of the cell
          has population data, unless ``fill_value`` is set.
        * ``data_fraction``: the share, from 0 to 1, of the part of the cell
          that lies inside the raster that has population data. A cell at the
          edge of the raster, such as one centered on a pole, is measured
          only over the part inside the raster, so the part that sticks
          out past the edge does not lower the share. It is below 1 where
          the raster has no-data cells.

    Raises:
        ValueError: If a choice cannot be used, the raster is not in degrees
            of longitude and latitude or fails the population checks, or the
            people in the grid do not match the people in the raster.

    Examples:
        >>> cells = sum_population_to_grid("world.tif")  # doctest: +SKIP
        >>> cells.columns.tolist()  # doctest: +SKIP
        ['longitude', 'latitude', 'population', 'data_fraction']
        >>> cells.population.sum()  # doctest: +SKIP
        8057445205.0
    """
    from population_exposure._validation_cache import PopulationCheck
    from population_exposure.populations._api import ResolvedPopulation

    options = GridOptions(
        cell_size=cell_size,
        centers_on_multiples=centers_on_multiples,
        wrap_seam=wrap_seam,
        fill_value=fill_value,
        rows_per_chunk=rows_per_chunk,
    )
    resolved = ResolvedPopulation.from_input(population)
    source = normalize_raster_source(resolved.source, parameter="population")
    check = PopulationCheck()
    seen = check.identify(resolved)
    with open_raster(source, parameter="population") as raster:
        source_total = check.total(raster, resolved, seen)
        layout = _CellLayout.for_raster(raster, options)
        cells = GridSums(raster, layout, options.fill_value, options.rows_per_chunk)
        frame = cells.frame()
    problem = _problem_with_cells(frame, layout, source_total)
    if problem is not None:
        raise ValueError(problem)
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
    if not frame["data_fraction"].between(0.0, 1.0).all():
        return "The grid has a data fraction outside 0 to 1."
    has_data = frame["data_fraction"].to_numpy(dtype="float64") > 0
    total = float(people[has_data].sum(dtype="float64"))
    allowed = SAME_CRS_CONSERVATION_TOLERANCE * max(1.0, abs(source_total))
    if abs(total - source_total) > allowed:
        return (
            "Population was not conserved while adding it up onto the grid. "
            f"Expected {source_total:.12g} but got {total:.12g}."
        )
    return None
