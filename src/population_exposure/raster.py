"""Add population to raster footprints.

A raster is a grid of cells, each holding one number. Here, a footprint raster
holds footprint values, and a population raster holds counts of people.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from exactextract import exact_extract
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError, WindowError
from rasterio.io import DatasetReader
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from shapely.geometry import Polygon

from population_exposure._crs import (
    boundary_tolerance,
    require_matching_crs,
    transform_geometries,
)
from population_exposure._errors import MissingPopulationDataError, PartialCoverageError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Mapping

    from affine import Affine
    from rasterio import CRS
    from rasterio.coords import BoundingBox
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

RasterSource: TypeAlias = str | PathLike[str] | DatasetReader
_DEFAULT_BLOCK_SHAPE = (256, 256)
# Reading in blocks smaller than this costs more in set-up than it saves. A file
# stored one row at a time (such as GPW) would otherwise get millions of blocks.
_SMALLEST_BLOCK_SHAPE = (64, 64)

# A footprint counts as fully inside the population raster when it reaches past the
# raster's outer edge by no more than this share of the shorter side of one population cell.
# Real world files stop a hair short of the edge of the world because of
# rounding in how they were made. For example, the LandScan file stops 1.4e-8
# degrees short of 180 degrees, which is 0.0017 percent of one of its cells.
# One ten-thousandth of a cell (under 10 centimeters on a one kilometer cell)
# forgives that, and is far too small to hide a real sliver of missing ground.
COVERAGE_TOLERANCE = 1e-4

# Rounding noise allowed when comparing the area of cells that have data with
# the area they should cover. It is a share of one cell's area.
_AREA_ROUNDING = 1e-9

# The largest number just below 1. It stops a share that is not complete from
# rounding up to a complete-looking 1.0.
_JUST_BELOW_ONE = float(np.nextafter(1.0, 0.0))

# Lining up two rasters that already share a coordinate system is plain math, so
# only tiny rounding errors are expected. Converting between coordinate systems
# adds a small difference of its own from GDAL, the mapping software. It has
# been measured at about 1e-4.
SAME_CRS_CONSERVATION_TOLERANCE = 1e-6
CROSS_CRS_CONSERVATION_TOLERANCE = 1e-3


@dataclass(frozen=True, slots=True)
class RasterAssignment:
    """Footprint cells and estimated population on the same grid.

    "Lazy" means the cell values are not loaded until you ask for them with
    ``read`` or ``iter_blocks``.

    Population values are estimated from the chosen source and reference year.
    Each footprint cell gets the population of the source cells inside it, weighted
    by how much of each source cell it covers. The "conservation" values in
    ``attrs`` check that no population was lost or added while moving it onto
    the footprint grid. They do not check the quality of the source, and they are
    not a margin of error.

    Attributes:
        shape: The number of rows and columns in the footprint grid.
        crs: The coordinate system of the footprint grid.
        transform: The rule that turns row and column positions into map
            coordinates.
        bounds: The outer edges of the footprint grid.
        footprint_band: The band number of the footprint raster that is used,
            starting at 1.
        attrs: Read-only facts about the result, such as population totals and
            how much of the footprint is covered.
    """

    shape: tuple[int, int]
    crs: CRS
    transform: Affine
    bounds: BoundingBox
    footprint_band: int
    attrs: Mapping[str, object]
    _footprint: RasterSource = field(repr=False)
    _population: RasterSource = field(repr=False)
    _block_shape: tuple[int, int] = field(repr=False)

    def read(
        self,
        window: Window | None = None,
    ) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
        """Read footprint values and population values for the same cells.

        Args:
            window: The block of cells to read, or None to read the whole grid.

        Returns:
            tuple[numpy.ma.MaskedArray, numpy.ma.MaskedArray]: The footprint values
            and the population values on the same cells. Cells with no data
            are masked, which means they are marked as missing.

        Examples:
            >>> assignment.read()  # doctest: +SKIP
        """
        # A window that sticks out past the grid is trimmed to the grid, the
        # same way Rasterio trims the footprint read, so both arrays match.
        whole = Window.from_slices((0, self.shape[0]), (0, self.shape[1]))
        if window is None:
            area: Window | None = whole
        else:
            try:
                # Trim to the grid first and round afterwards, the same order
                # Rasterio uses, so the same cells are read from the footprint
                # and from the population.
                area = window.intersection(whole).round_offsets().round_lengths()
            except WindowError:
                area = None
            if area is not None and (area.width <= 0 or area.height <= 0):
                area = None
        with open_raster(self._footprint, parameter="footprint") as footprint:
            footprint_values = footprint.read(
                self.footprint_band,
                window=window if area is None else area,
                masked=True,
            )
        population_values = np.ma.masked_all(footprint_values.shape, dtype="float64")
        if area is None:
            return footprint_values, population_values
        (area_row, _), (area_col, _) = (
            (int(low), int(high)) for low, high in area.toranges()
        )
        with open_raster(self._population, parameter="population") as population:
            for block in _split_window(area, self._block_shape):
                with _aligned_population_reader(
                    population,
                    crs=self.crs,
                    transform=self.transform,
                    window=block,
                ) as aligned:
                    values = aligned.read(1, masked=True)
                (row_start, row_stop), (col_start, col_stop) = (
                    (int(low), int(high)) for low, high in block.toranges()
                )
                population_values[
                    row_start - area_row : row_stop - area_row,
                    col_start - area_col : col_stop - area_col,
                ] = values
        return footprint_values, population_values

    def iter_blocks(
        self,
    ) -> Iterator[tuple[Window, np.ma.MaskedArray, np.ma.MaskedArray]]:
        """Yield footprint and population values one block of cells at a time.

        Reading in blocks keeps memory use small for large grids.

        Yields:
            tuple[rasterio.windows.Window, numpy.ma.MaskedArray, numpy.ma.MaskedArray]:
            One block of cells, with its footprint values and population values.

        Examples:
            >>> for (
            ...     window,
            ...     footprint,
            ...     population,
            ... ) in assignment.iter_blocks():  # doctest: +SKIP
            ...     print(window)
        """
        with (
            open_raster(self._footprint, parameter="footprint") as footprint,
            open_raster(self._population, parameter="population") as population,
        ):
            for window in _windows(self.shape, self._block_shape):
                with _aligned_population_reader(
                    population,
                    crs=self.crs,
                    transform=self.transform,
                    window=window,
                ) as aligned:
                    values = aligned.read(1, masked=True)
                yield (
                    window,
                    footprint.read(self.footprint_band, window=window, masked=True),
                    values,
                )


def assign_raster_population(
    footprint: RasterSource,
    population: PopulationSource,
    *,
    population_column: str,
    footprint_band: int | None,
    conservation_tolerance: float | None,
    allow_reprojection: bool,
    allow_partial_coverage: bool,
    allow_missing_population_data: bool,
) -> RasterAssignment:
    """Check the rasters and return a result with population on the footprint grid.

    The result is "lazy": cell values are not loaded until you ask for them.

    Helper functions run the checks, so this function can raise
    ``population_exposure.CrsMismatchError`` if the coordinate systems differ
    and reprojection was not allowed,
    ``population_exposure.PartialCoverageError`` if the footprint raster reaches
    outside the population raster and partial coverage was not allowed, and
    ``population_exposure.MissingPopulationDataError`` if the population raster
    has no values anywhere it covers the footprint grid and missing data was not
    allowed.

    Two separate facts are recorded in ``attrs``. Coverage says how much of the
    footprint grid sits inside the outer edge of the population raster. It must be
    complete unless partial coverage is allowed. Data support says how much of
    the footprint grid sits on cells with real population values instead of
    no-data. A no-data cell means the source has nothing to say about that
    place. Partial support is allowed and reported. An error is raised only
    when the grid has no population values at all.

    Args:
        footprint: A footprint GeoTIFF path or open Rasterio reader.
        population: A population-count raster path, an open Rasterio reader, or
            a catalog choice.
        population_column: Name recorded for the population values on the footprint grid.
        footprint_band: The footprint band number, starting at 1, or None for a
            footprint raster with one band.
        conservation_tolerance: How far apart the two population totals may be, as a
            share of the total. The totals are the population under the footprint,
            and the population after it is moved onto the footprint
            grid. None uses the default.
        allow_reprojection: True to automatically convert the population raster from another
            coordinate system onto the footprint coordinate system and grid.
        allow_partial_coverage: True to allow a footprint raster that reaches
            outside the outer edge of the population raster.
        allow_missing_population_data: True to allow a footprint grid the
            population raster has no values for anywhere.

    Returns:
        RasterAssignment: A lazy result that reads footprint cells and the
        estimated population from the chosen source and reference year.

    Raises:
        ValueError: If a raster cannot be used, or if population was lost or added
            while moving it onto the footprint grid by more than the allowed
            difference.

    Examples:
        >>> assign_raster_population(  # doctest: +SKIP
        ...     "footprint.tif",
        ...     "population.tif",
        ...     population_column="population",
        ...     footprint_band=None,
        ...     conservation_tolerance=None,
        ...     allow_reprojection=False,
        ...     allow_partial_coverage=False,
        ...     allow_missing_population_data=False,
        ... )
    """
    footprint_source = normalize_raster_source(footprint, parameter="footprint")

    with open_raster(footprint_source, parameter="footprint") as footprint_reader:
        selected_band = _select_footprint_band(footprint_reader, footprint_band)
        validate_raster_grid(footprint_reader, name="footprint")
        footprint_crs = footprint_reader.crs
        assert footprint_crs is not None
        shape = footprint_reader.shape
        transform = footprint_reader.transform
        bounds = footprint_reader.bounds
        block_shape = _safe_block_shape(
            footprint_reader.block_shapes[selected_band - 1],
            shape,
        )
        footprint_outline = raster_footprint(footprint_reader)

    from population_exposure._validation_cache import PopulationCheck
    from population_exposure.populations._api import (
        metadata_for_reader,
        resolve_for_assignment,
    )

    resolved_population = resolve_for_assignment(population)
    population_source = normalize_raster_source(
        resolved_population.source,
        parameter="population",
    )
    check = PopulationCheck()
    seen = check.identify(resolved_population)
    with open_raster(population_source, parameter="population") as population_reader:
        validate_raster_grid(population_reader, name="population")
        reprojecting = require_matching_crs(
            footprint_crs,
            population_reader.crs,
            footprint_kind="raster",
            allow_reprojection=allow_reprojection,
        )
        source_total = check.total(population_reader, resolved_population, seen)
        population_metadata = metadata_for_reader(
            resolved_population,
            population_reader,
            total=source_total,
        )
        population_footprint = _footprint_on_population_grid(
            footprint_outline,
            population=population_reader,
            footprint_crs=footprint_crs,
            reprojecting=reprojecting,
        )
        coverage_fraction = _require_raster_coverage(
            population_footprint,
            population_reader,
            allow_partial_coverage=allow_partial_coverage,
        )
        expected_total, data_fraction = _population_in_footprint(
            population_reader, population_footprint
        )
        # Check for population values before converting the raster, so a footprint
        # with none fails fast, without the slow step of moving population onto
        # the footprint grid first.
        # A footprint grid entirely outside the population raster was already
        # allowed by partial coverage, so only grids that overlap are checked.
        if coverage_fraction > 0.0:
            _require_raster_population_data(
                data_fraction,
                allow_missing_population_data=allow_missing_population_data,
            )
        if coverage_fraction == 0.0:
            # Nothing overlaps the population grid, so there is nothing to move
            # and no reason to warp every block just to add up zeros.
            aligned_total = 0.0
        else:
            aligned_total = _aligned_population_total(
                population_reader,
                crs=footprint_crs,
                transform=transform,
                shape=shape,
                block_shape=block_shape,
            )

    tolerance = resolve_conservation_tolerance(
        conservation_tolerance,
        reprojecting=reprojecting,
    )
    difference = abs(aligned_total - expected_total)
    scale = max(1.0, abs(expected_total))
    relative_difference = difference / scale
    allowed_difference = tolerance * scale
    if difference > allowed_difference:
        raise ValueError(
            "Population was not conserved while moving it onto the footprint grid. "
            f"Expected {expected_total:.12g} but got {aligned_total:.12g}. "
            f"The difference of {difference:.12g} is more than the allowed "
            f"{allowed_difference:.12g} (difference as a share of the total: "
            f"{relative_difference:.3g}, allowed: {tolerance:.3g})."
            + (
                " Converting between coordinate systems adds a small "
                "difference of its own, and it gets larger on coarse "
                "population grids. Raise conservation_tolerance if you accept "
                "this difference for your analysis."
                if reprojecting
                else ""
            )
        )

    attrs: Mapping[str, object] = MappingProxyType(
        {
            "population_assignment": "raster_sum_resampling",
            "population_name": population_column,
            "population_source_total": source_total,
            "population_covered_total": expected_total,
            "population_aligned_total": aligned_total,
            "population_conservation_tolerance": tolerance,
            "population_conservation_relative_difference": relative_difference,
            "population_coverage_fraction": coverage_fraction,
            "population_coverage_complete": coverage_fraction == 1.0,
            "population_data_fraction": data_fraction,
            "population_data_complete": data_fraction == 1.0,
            "population_reprojected": reprojecting,
            "population_partial_coverage_allowed": allow_partial_coverage,
            "population_missing_data_allowed": allow_missing_population_data,
            "population_source": population_metadata,
        }
    )
    return RasterAssignment(
        shape=shape,
        crs=footprint_crs,
        transform=transform,
        bounds=bounds,
        footprint_band=selected_band,
        attrs=attrs,
        _footprint=footprint_source,
        _population=population_source,
        _block_shape=block_shape,
    )


def resolve_conservation_tolerance(
    conservation_tolerance: float | None,
    *,
    reprojecting: bool,
) -> float:
    """Return how far apart the two population totals may be.

    The allowed difference is a share of the total. When both rasters use the
    same coordinate system, lining them up is plain math, so the difference
    stays very small. Converting between coordinate systems is less exact,
    because GDAL, the mapping software, only approximately splits source cells
    among destination cells. Measured differences between coordinate systems
    are near ``1e-4`` on ordinary grids. The default allows ``1e-3``, which
    still catches the much larger differences a wrong footprint causes.

    Args:
        conservation_tolerance: The allowed difference you chose, or None to use
            the default.
        reprojecting: True when the population is converted from another coordinate
            system.

    Returns:
        float: The allowed difference, as a share of the total.

    Examples:
        >>> resolve_conservation_tolerance(None, reprojecting=False)
        1e-06
        >>> resolve_conservation_tolerance(None, reprojecting=True)
        0.001
        >>> resolve_conservation_tolerance(0.5, reprojecting=True)
        0.5
    """
    if conservation_tolerance is not None:
        return float(conservation_tolerance)
    if reprojecting:
        return CROSS_CRS_CONSERVATION_TOLERANCE
    return SAME_CRS_CONSERVATION_TOLERANCE


def normalize_raster_source(source: RasterSource, *, parameter: str) -> RasterSource:
    """Check a raster source and return it without keeping it open.

    Args:
        source: A GeoTIFF path or an open Rasterio reader.
        parameter: The name of the input, used in error messages, such as
            ``"footprint"``.

    Returns:
        RasterSource: The open reader as given, or the path as a ``Path``.

    Raises:
        TypeError: If the source is neither a path nor an open reader.
        ValueError: If the reader is closed, or the path is missing or is not a
            GeoTIFF.

    Examples:
        >>> normalize_raster_source("missing.tif", parameter="footprint")
        Traceback (most recent call last):
        ...
        ValueError: footprint raster path does not exist or is not a file: missing.tif.
    """
    if isinstance(source, DatasetReader):
        if source.closed:
            raise ValueError(f"{parameter} raster reader is closed.")
        return source
    if isinstance(source, (str, PathLike)):
        path = Path(source)
        if not path.is_file():
            raise ValueError(
                f"{parameter} raster path does not exist or is not a file: {path}."
            )
        if path.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError(f"{parameter} raster must be a GeoTIFF (.tif or .tiff).")
        return path
    raise TypeError(
        f"{parameter} must be a GeoTIFF path or open Rasterio DatasetReader."
    )


@contextmanager
def open_raster(
    source: RasterSource,
    *,
    parameter: str,
) -> Generator[DatasetReader]:
    """Open a raster file, but leave a reader you passed in open.

    Args:
        source: A GeoTIFF path or an open Rasterio reader.
        parameter: The name of the input, used in error messages, such as
            ``"footprint"``.

    Yields:
        rasterio.io.DatasetReader: An open reader. Readers passed in stay open
        afterward; readers opened from a path are closed.

    Raises:
        ValueError: If the reader is closed, or the path cannot be opened.

    Examples:
        >>> with open_raster(
        ...     "footprint.tif", parameter="footprint"
        ... ) as reader:  # doctest: +SKIP
        ...     reader.count
        1
    """
    if isinstance(source, DatasetReader):
        if source.closed:
            raise ValueError(f"{parameter} raster reader is closed.")
        yield source
        return
    try:
        with rasterio.open(source) as reader:
            yield reader
    except RasterioIOError as error:
        raise ValueError(
            f"{parameter} raster could not be opened: {source}."
        ) from error


def validate_population_raster(population: DatasetReader) -> float:
    """Check a population raster that has one band of counts, and return its total.

    Every cell is read, every time. A ``ValueError`` is raised if the raster has
    more than one band, has a no-data value that cannot be used, describes
    density instead of counts, holds negative values or values that are not real
    numbers, or has no valid cells.

    Args:
        population: An open population raster.

    Returns:
        float: The sum of all the population values that are not no-data.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     validate_population_raster(raster)
        10.0
    """
    check_population_structure(population)
    return scan_population_values(population)


def check_population_structure(population: DatasetReader) -> None:
    """Check the parts of a population raster that can be read without its cells.

    Args:
        population: An open population raster.

    Returns:
        None.

    Raises:
        ValueError: If the raster has no usable grid, has more than one band,
            has a no-data value that cannot be used, or describes density
            instead of counts.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     check_population_structure(raster)
    """
    validate_raster_grid(population, name="population")
    if population.count != 1:
        raise ValueError(
            "The population raster must have exactly one band of counts; "
            f"found {population.count}."
        )
    nodata = population.nodata
    if nodata is not None and not (np.isfinite(nodata) or np.isnan(nodata)):
        raise ValueError(
            "The population raster no-data value must be a real number or NaN."
        )
    _validate_count_metadata(population)


def scan_population_values(population: DatasetReader) -> float:
    """Read every cell of a population raster, check the values, and total them.

    Args:
        population: An open population raster.

    Returns:
        float: The sum of all the population values that are not no-data.

    Raises:
        ValueError: If any value is negative or not a real number, or if no
            cell has a valid count.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     scan_population_values(raster)
        10.0
    """
    total = 0.0
    valid_cells = 0
    for _, window in population.block_windows(1):
        values = population.read(1, window=window, masked=True)
        valid = np.asarray(values.compressed(), dtype=float)
        if not np.isfinite(valid).all():
            raise ValueError(
                "Population raster values must be real numbers, except for no-data."
            )
        if (valid < 0).any():
            raise ValueError("Population raster values cannot be negative.")
        total += float(valid.sum(dtype=np.float64))
        valid_cells += valid.size
    if valid_cells == 0:
        raise ValueError(
            "The population raster must have at least one cell with a valid count."
        )
    return total


def validate_raster_grid(dataset: DatasetReader, *, name: str) -> None:
    """Check that a raster knows where it is on the map and has a usable size.

    Args:
        dataset: An open raster.
        name: The name of the input, used in error messages, such as
            ``"footprint"``.

    Returns:
        None.

    Raises:
        ValueError: If the raster has no coordinate system, no transform that places
            it on the map, or a size or edges that cannot be used.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     validate_raster_grid(raster, name="population")
    """
    if dataset.crs is None:
        raise ValueError(f"{name} raster must define a CRS.")
    if dataset.width <= 0 or dataset.height <= 0:  # pragma: no cover
        raise ValueError(
            f"The {name} raster width and height must be greater than zero."
        )
    coefficients = np.asarray(tuple(dataset.transform)[:6], dtype=float)
    if (  # pragma: no cover
        not np.isfinite(coefficients).all() or dataset.transform.determinant == 0
    ):
        raise ValueError(
            f"The {name} raster must have a transform made of real numbers that can be reversed."
        )
    if dataset.transform.is_identity:
        raise ValueError(
            f"The {name} raster must have a georeferencing transform (a rule that places it on the map)."
        )
    bounds = np.asarray(dataset.bounds, dtype=float)
    if not np.isfinite(bounds).all():  # pragma: no cover
        raise ValueError(f"The {name} raster edges must be real numbers.")
    if dataset.bounds.left >= dataset.bounds.right:  # pragma: no cover
        raise ValueError(f"The {name} raster must have a width greater than zero.")
    if dataset.bounds.bottom >= dataset.bounds.top:  # pragma: no cover
        raise ValueError(f"The {name} raster must have a height greater than zero.")


def _validate_count_metadata(population: DatasetReader) -> None:
    """Reject a raster whose labels say it holds density instead of counts.

    Args:
        population: An open population raster.

    Raises:
        ValueError: If the labels on the raster say it holds density
            (people per area) instead of counts of people.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _validate_count_metadata(raster)
    """
    tags = {
        str(key).lower(): str(value).lower()
        for key, value in population.tags(1).items()
    }
    semantics = tags.get("population_semantics")
    if semantics is not None and semantics != "count":
        raise ValueError(
            "The population raster metadata must say population_semantics=count."
        )
    metadata = " ".join(
        value
        for key, value in tags.items()
        if key in {"description", "long_name", "unit", "units"}
    )
    unit = population.units[0] if population.units else None
    if unit:
        metadata = f"{metadata} {unit.lower()}"
    density_markers = (
        "density",
        "people/km",
        "persons/km",
        "population/km",
        "people per square",
        "persons per square",
        "population per square",
        "km-2",
        "km^-2",
    )
    if any(marker in metadata for marker in density_markers):
        raise ValueError(
            "The population raster metadata describes density. Provide counts of people instead."
        )


def _select_footprint_band(
    footprint: DatasetReader,
    requested: int | None,
) -> int:
    """Pick one footprint band. Never guess when there are several bands.

    Args:
        footprint: An open footprint raster.
        requested: A band number, starting at 1, or None for a raster with one band.

    Returns:
        int: The band number to use, starting at 1.

    Raises:
        ValueError: If the raster has no bands, has several bands and none was
            requested, or the requested band does not exist.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("footprint.tif") as raster:  # doctest: +SKIP
        ...     _select_footprint_band(raster, None)
        1
    """
    if footprint.count < 1:  # pragma: no cover
        raise ValueError("The footprint raster must have at least one band.")
    if requested is None:
        if footprint.count != 1:
            raise ValueError(
                "The footprint raster has more than one band. Pick one with footprint_band."
            )
        return 1
    if requested < 1 or requested > footprint.count:
        raise ValueError(
            f"footprint_band must be between 1 and {footprint.count}. Got {requested}."
        )
    return requested


def coverage_gap_distance(dataset: DatasetReader) -> float:
    """Return how far a footprint may reach past the raster edge and still count as covered.

    Args:
        dataset: An open population raster.

    Returns:
        float: A distance in the units of the raster's coordinate system. It is
        ``COVERAGE_TOLERANCE`` times the shorter side of one cell.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     coverage_gap_distance(raster)
        8.3e-07
    """
    transform = dataset.transform
    width = float(np.hypot(transform.a, transform.d))
    height = float(np.hypot(transform.b, transform.e))
    return COVERAGE_TOLERANCE * min(width, height)


def covered_by_raster(
    geometries: np.ndarray,
    dataset: DatasetReader,
) -> np.ndarray:
    """Say which shapes sit inside the raster, forgiving a tiny gap at the edge.

    A shape counts as inside when every part of it is within
    ``coverage_gap_distance`` of the raster's outer edge. The gap is a
    distance, not a share of the shape's area, so a huge shape is not forgiven
    more than a small one. A shape with no area on the raster at all, even one
    just past the edge, never counts as inside.

    Args:
        geometries: An array of shapes in the raster's coordinate system.
        dataset: An open population raster.

    Returns:
        numpy.ndarray: True for each shape that counts as inside.

    Examples:
        >>> import numpy as np
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     covered_by_raster(np.asarray([box(0, 0, 1, 1)], dtype=object), raster)
        array([ True])
    """
    allowed = raster_footprint(dataset).buffer(
        coverage_gap_distance(dataset), join_style="mitre"
    )
    inside_allowance = np.asarray(shapely.covers(allowed, geometries), dtype=bool)
    # A shape that sits wholly outside the raster, even by a hair, is not
    # forgiven. Some of its area must lie on the raster itself.
    shares_area = (
        shapely.area(shapely.intersection(raster_footprint(dataset), geometries)) > 0.0
    )
    return inside_allowance & shares_area


def required_data_areas(
    geometries: np.ndarray,
    dataset: DatasetReader,
) -> np.ndarray:
    """Return the area of each shape that should have population data.

    This is the whole area of the shape, except that a tiny gap at the raster's
    edge (see ``covered_by_raster``) is not counted as missing.

    Args:
        geometries: An array of shapes in the raster's coordinate system.
        dataset: An open population raster.

    Returns:
        numpy.ndarray: One area per shape, in squared units of the raster's
        coordinate system.

    Examples:
        >>> import numpy as np
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     required_data_areas(np.asarray([box(0, 0, 1, 1)], dtype=object), raster)
        array([1.])
    """
    areas = np.asarray(shapely.area(geometries), dtype=float)
    covered = covered_by_raster(geometries, dataset)
    if not covered.any():
        return areas
    inside = shapely.area(shapely.intersection(geometries, raster_footprint(dataset)))
    return np.where(covered, inside, areas)


def format_percent(share: float) -> str:
    """Write a share as a percent, with enough digits to show it is not 100.

    Args:
        share: A share from 0 to 1.

    Returns:
        str: The percent with one decimal place. A share just under 1 gets more
        decimal places, so it never reads as ``100.0%``.

    Examples:
        >>> format_percent(0.5)
        '50.0%'
        >>> format_percent(1 - 1e-7)
        '99.99999%'
    """
    for places in range(1, 16):
        text = f"{share * 100:.{places}f}"
        if share >= 1.0 or float(text) < 100.0:
            return f"{text}%"
    return f"{share * 100!r}%"


def describe_overhang(
    bounds: tuple[float, float, float, float],
    dataset: DatasetReader,
) -> str:
    """Say how far a shape reaches past each side of an upright raster.

    Args:
        bounds: The shape's ``(left, bottom, right, top)`` edges in the
            raster's coordinate system.
        dataset: An open population raster.

    Returns:
        str: A sentence such as ``"It reaches 1.2e-04 degrees past the east
        edge. "``. It is empty when the raster is tilted or the shape does not
        reach past any side.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     describe_overhang((0, 0, 181, 1), raster)
        'It reaches 1 degrees past the east edge. '
    """
    transform = dataset.transform
    if transform.b != 0 or transform.d != 0:
        return ""
    left, bottom, right, top = dataset.bounds
    crs = dataset.crs
    unit = "degrees" if crs is not None and crs.is_geographic else "map units"
    sides = (
        ("west", left - bounds[0]),
        ("south", bottom - bounds[1]),
        ("east", bounds[2] - right),
        ("north", bounds[3] - top),
    )
    parts = [
        f"{amount:.3g} {unit} past the {name} edge"
        for name, amount in sides
        if amount > 0
    ]
    if not parts:
        return ""
    return f"It reaches {', '.join(parts)}. "


def data_is_complete(
    valid_cells: np.ndarray,
    geometries: np.ndarray,
    dataset: DatasetReader,
) -> np.ndarray:
    """Say which shapes have population values everywhere they should.

    Args:
        valid_cells: The count of cells with values under each shape, in whole
            and partial cells.
        geometries: An array of shapes in the raster's coordinate system.
        dataset: An open population raster.

    Returns:
        numpy.ndarray: True for each shape whose cells with values add up to
        its whole area. A tiny gap at the raster edge is forgiven (see
        ``covered_by_raster``), and so is rounding noise far smaller than one
        cell. A shape with no cells that have values is never complete.

    Examples:
        >>> import numpy as np
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     data_is_complete(
        ...         np.array([1.0]), np.asarray([box(0, 0, 1, 1)], dtype=object), raster
        ...     )
        array([ True])
    """
    cell_area = abs(dataset.transform.determinant)
    supported = np.asarray(valid_cells, dtype=float) * cell_area
    needed = required_data_areas(geometries, dataset)
    return (np.asarray(valid_cells) > 0) & (
        needed - supported <= _AREA_ROUNDING * cell_area
    )


def raster_footprint(dataset: DatasetReader) -> Polygon:
    """Return the outer edge of the raster grid, even if the grid is tilted.

    Args:
        dataset: An open raster.

    Returns:
        shapely.geometry.Polygon: The outer edge of the grid, in the coordinate
        system of the raster.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     raster_footprint(raster).geom_type
        'Polygon'
    """
    transform = dataset.transform
    return Polygon(
        [
            transform @ (0, 0),
            transform @ (dataset.width, 0),
            transform @ (dataset.width, dataset.height),
            transform @ (0, dataset.height),
        ]
    )


def _footprint_on_population_grid(
    footprint: Polygon,
    *,
    population: DatasetReader,
    footprint_crs: CRS,
    reprojecting: bool,
) -> BaseGeometry:
    """Give the outline of a footprint raster in the coordinate system of the population raster.

    Args:
        footprint: The outer edge of the footprint grid, in the footprint coordinate
            system.
        population: The open population raster.
        footprint_crs: The footprint coordinate system.
        reprojecting: True when the coordinate systems differ and the caller
            allowed automatic conversion.

    Returns:
        shapely.geometry.base.BaseGeometry: The footprint in the
        coordinate system of the population raster.

    Examples:
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _footprint_on_population_grid(
        ...         box(0, 0, 1, 1),
        ...         population=raster,
        ...         footprint_crs=raster.crs,
        ...         reprojecting=False,
        ...     ).geom_type
        'Polygon'
    """
    if not reprojecting:
        return footprint
    return transform_geometries(
        [footprint],
        source_crs=footprint_crs,
        target_crs=population.crs,
        tolerance=boundary_tolerance(population),
    )[0]


def _require_raster_coverage(
    footprint: BaseGeometry,
    population: DatasetReader,
    *,
    allow_partial_coverage: bool,
) -> float:
    """Check that the footprint grid sits inside the outer edge of the population raster.

    Coverage is measured against the outer edge of the population raster.
    No-data cells inside that edge, such as ocean or empty land, still count as
    covered. So an ordinary coastal footprint grid is not rejected here.

    Args:
        footprint: The footprint, in the population coordinate system.
        population: The open population raster.
        allow_partial_coverage: True when the caller accepted a footprint grid
            that reaches outside the population raster.

    Returns:
        float: The share of the footprint's area that sits inside the
        population raster, from 0 to 1.

    Raises:
        PartialCoverageError: If the footprint reaches outside the population raster and
            partial coverage was not allowed. When partial coverage is allowed
            and the two footprints share no area, it returns 0.0 instead.

    Examples:
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _require_raster_coverage(
        ...         box(0, 0, 1, 1),
        ...         raster,
        ...         allow_partial_coverage=False,
        ...     )
        1.0
    """
    overlap = footprint.intersection(raster_footprint(population))
    area = footprint.area
    inside = 0.0 if overlap.is_empty else overlap.area
    fraction = float(np.clip(inside / area, 0.0, 1.0)) if area > 0 else 0.0
    footprint_bounds = ", ".join(f"{value:g}" for value in footprint.bounds)
    population_bounds = ", ".join(f"{value:g}" for value in population.bounds)
    if fraction <= 0.0 and allow_partial_coverage:
        return 0.0
    if fraction <= 0.0:
        raise PartialCoverageError(
            "The footprint raster lies entirely outside the population raster. "
            f"Footprint edges on the population grid: ({footprint_bounds}). "
            f"Population edges: ({population_bounds}). Use a population raster "
            "that overlaps the footprint raster, or allow partial coverage with "
            "pe.assign_population(footprint, population, "
            "allow_partial_coverage=True). That records a coverage fraction "
            "of 0 and leaves every cell without population."
        )
    # A footprint within a tiny distance of the raster edge counts as complete and
    # is reported as exactly 1, so the share and the "complete" flag agree.
    if covered_by_raster(np.asarray([footprint], dtype=object), population)[0]:
        return 1.0
    # Rounding can push a nearly complete share up to exactly 1. It is known to
    # be incomplete here, so keep it just below 1 for the message and the result.
    fraction = min(fraction, _JUST_BELOW_ONE)
    if allow_partial_coverage:
        return fraction
    raise PartialCoverageError(
        f"The footprint raster reaches outside the population raster. Only "
        f"{format_percent(fraction)} of its grid sits inside. "
        f"{describe_overhang(footprint.bounds, population)}By default, coverage "
        "must be complete, because cells beyond the population raster would "
        "come back masked (hidden) instead of being reported as unknown. Footprint edges on "
        f"the population grid: ({footprint_bounds}). Population edges: "
        f"({population_bounds}). Use a population raster that reaches past the "
        "footprint grid, clip the footprint raster, or allow partial coverage with "
        "pe.assign_population(footprint, population, allow_partial_coverage=True). "
        "That records 'population_coverage_fraction' and "
        "'population_coverage_complete' in the attrs of the result."
    )


def _require_raster_population_data(
    data_fraction: float,
    *,
    allow_missing_population_data: bool,
) -> None:
    """Check that the population raster has values somewhere on the footprint grid.

    Args:
        data_fraction: The share of the footprint grid that has real population
            values.
        allow_missing_population_data: True when the caller accepts a footprint grid that
            has no population values.

    Returns:
        None.

    Raises:
        MissingPopulationDataError: If no footprint cell has a population value and missing data
            was not allowed.

    Examples:
        >>> _require_raster_population_data(
        ...     1.0,
        ...     allow_missing_population_data=False,
        ... )
    """
    if allow_missing_population_data or data_fraction > 0.0:
        return
    raise MissingPopulationDataError(
        "The population raster has no values anywhere it covers the footprint "
        "grid. Every cell it has there is no-data. No-data means the "
        "population source has nothing to say about that place. It is not "
        "proof that nobody lives there, so it is not reported as zero. Use a "
        "population raster that has values there, or allow missing data with "
        "pe.assign_population(footprint, population, "
        "allow_missing_population_data=True). That records "
        "'population_data_fraction' and 'population_data_complete' in the "
        "attrs of the result."
    )


def _population_in_footprint(
    population: DatasetReader,
    footprint: BaseGeometry,
) -> tuple[float, float]:
    """Measure the population under the footprint, and how much of it has data.

    The share is worked out from the cells of the population raster itself, not
    from the grid after population is moved onto the footprint grid. That moving
    step marks an output cell as valid if any part of it had a value. A cell
    that is half missing would then look complete.

    The share is the area of source cells that have values, measured on the flat
    map of the population raster. It is not real surface area on the Earth, and
    it is not a share of the population. Never use it to scale up or guess a
    partial total.

    Args:
        population: The open population raster.
        footprint: The outer edge of the footprint grid, in the population
            coordinate system.

    Returns:
        tuple[float, float]: The population under the footprint, and the
        share of the footprint's area that has real population values, from 0
        to 1. No-data cells and area outside the raster both lower the share.

    Examples:
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _population_in_footprint(raster, box(0, 0, 1, 1))
        (10.0, 1.0)
    """
    feature = gpd.GeoDataFrame(geometry=[footprint], crs=population.crs)
    summary = exact_extract(population, feature, ["sum", "count"], output="pandas")
    total = float(summary.loc[0, "sum"])
    valid_cells = float(summary.loc[0, "count"])
    if not np.isfinite(valid_cells) or valid_cells <= 0:
        return 0.0, 0.0
    if not np.isfinite(total):  # pragma: no cover
        total = 0.0
    cell_area = abs(population.transform.determinant)
    area = footprint.area
    if area <= 0:  # pragma: no cover
        return total, 0.0
    shapes = np.asarray([footprint], dtype=object)
    if data_is_complete(np.array([valid_cells]), shapes, population)[0]:
        return total, 1.0
    supported = valid_cells * cell_area
    # Stay just below 1, so the share and the "complete" flag agree.
    return total, min(float(np.clip(supported / area, 0.0, 1.0)), _JUST_BELOW_ONE)


@contextmanager
def _aligned_population_reader(
    population: DatasetReader,
    *,
    crs: CRS,
    transform: Affine,
    window: Window,
) -> Generator[WarpedVRT]:
    """Yield a view of the population raster on one block of the footprint grid.

    The view is virtual. Nothing is copied to disk. Values are worked out as
    they are read. Each view covers only one small block, because some GDAL
    versions (the one inside Rasterio 1.4.x) lose part of the last source
    column when a single large view is warped in one step. Making one view
    for each block costs some speed. On the real world-wide population file it
    added about a quarter to the run time with GDAL 3.10, which was judged a
    fair price for never losing people. Block windows hold whole numbers, so
    their sizes are converted with ``int``.

    Args:
        population: The open population raster.
        crs: The footprint coordinate system.
        transform: The transform of the whole footprint grid, which places its
            cells on the map.
        window: The block of footprint cells the view should cover.

    Yields:
        rasterio.vrt.WarpedVRT: A reader that shows the population on the
        cells of the block.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     with _aligned_population_reader(
        ...         raster,
        ...         crs=raster.crs,
        ...         transform=raster.transform,
        ...         window=Window(0, 0, 10, 10),
        ...     ) as aligned:
        ...         aligned.shape
        (10, 10)
    """
    with WarpedVRT(
        population,
        crs=crs,
        transform=window_transform(window, transform),
        height=int(window.height),
        width=int(window.width),
        src_nodata=population.nodata,
        nodata=np.nan,
        resampling=Resampling.sum,
        dtype="float64",
        warp_mem_limit=64,
    ) as aligned:
        yield aligned


def _aligned_population_total(
    population: DatasetReader,
    *,
    crs: CRS,
    transform: Affine,
    shape: tuple[int, int],
    block_shape: tuple[int, int],
) -> float:
    """Add up the population on the footprint grid, one block of cells at a time.

    Args:
        population: The open population raster.
        crs: The footprint coordinate system.
        transform: The transform of the footprint grid, which places its cells on the map.
        shape: The footprint grid shape as rows and columns.
        block_shape: The size of each block of cells read at a time.

    Returns:
        float: The total population on the footprint grid.

    Raises:
        ValueError: If the population on the footprint grid has values that are
            negative or not real numbers.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _aligned_population_total(
        ...         raster,
        ...         crs=raster.crs,
        ...         transform=raster.transform,
        ...         shape=raster.shape,
        ...         block_shape=(256, 256),
        ...     )
        10.0
    """
    total = 0.0
    for window in _windows(shape, block_shape):
        with _aligned_population_reader(
            population,
            crs=crs,
            transform=transform,
            window=window,
        ) as aligned:
            values = aligned.read(1, masked=True)
        valid = np.asarray(values.compressed(), dtype=float)
        if not np.isfinite(valid).all():  # pragma: no cover
            raise ValueError(
                "Population on the footprint grid has values that are not real numbers, other than no-data."
            )
        if (valid < 0).any():  # pragma: no cover
            raise ValueError("Population on the footprint grid has negative values.")
        total += float(valid.sum(dtype=np.float64))
    return total


def _safe_block_shape(
    block_shape: tuple[int, int],
    shape: tuple[int, int],
) -> tuple[int, int]:
    """Choose the size of the blocks of cells to read at a time.

    Very large source blocks are capped, so each read stays small. Very small
    ones, such as the one-row blocks of a file stored row by row, are raised,
    because each block costs a fixed amount of set-up time.

    Args:
        block_shape: The block size of the source, as rows and columns.
        shape: The grid shape as rows and columns.

    Returns:
        tuple[int, int]: The block size, from 64 to 256 in each direction, and
        never larger than the grid.

    Examples:
        >>> _safe_block_shape((1024, 1024), (500, 100))
        (256, 100)
        >>> _safe_block_shape((1, 43200), (21600, 43200))
        (64, 256)
    """
    rows = max(block_shape[0], _SMALLEST_BLOCK_SHAPE[0])
    columns = max(block_shape[1], _SMALLEST_BLOCK_SHAPE[1])
    return (
        min(rows, _DEFAULT_BLOCK_SHAPE[0], shape[0]),
        min(columns, _DEFAULT_BLOCK_SHAPE[1], shape[1]),
    )


def _split_window(window: Window, block_shape: tuple[int, int]) -> Iterator[Window]:
    """Cut a window into blocks no larger than the block size.

    Args:
        window: The window to cut. Its offsets and sizes are whole numbers.
        block_shape: The largest block, as rows and columns.

    Yields:
        rasterio.windows.Window: Blocks that together cover the window.

    Examples:
        >>> len(list(_split_window(Window(2, 2, 5, 5), (3, 3))))
        4
    """
    (row_start, row_stop), (col_start, col_stop) = window.toranges()
    row_start, row_stop = int(row_start), int(row_stop)
    col_start, col_stop = int(col_start), int(col_stop)
    for row in range(row_start, row_stop, block_shape[0]):
        for column in range(col_start, col_stop, block_shape[1]):
            yield Window.from_slices(
                (row, min(row + block_shape[0], row_stop)),
                (column, min(column + block_shape[1], col_stop)),
            )


def _windows(
    shape: tuple[int, int],
    block_shape: tuple[int, int],
) -> Iterator[Window]:
    """Yield blocks of cells from top to bottom and from left to right.

    Args:
        shape: The grid shape as rows and columns.
        block_shape: The size of each block, as rows and columns.

    Yields:
        rasterio.windows.Window: One block of cells. Blocks at the edges may be
        smaller.

    Examples:
        >>> len(list(_windows((5, 5), (3, 3))))
        4
    """
    height, width = shape
    block_height, block_width = block_shape
    for row in range(0, height, block_height):
        for column in range(0, width, block_width):
            yield Window.from_slices(
                (row, min(row + block_height, height)),
                (column, min(column + block_width, width)),
            )
