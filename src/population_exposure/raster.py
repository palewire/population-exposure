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

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError, WindowError
from rasterio.io import DatasetReader
from rasterio.windows import Window

from population_exposure._blocks import AlignedPopulation, BlockGrid
from population_exposure._coverage import (
    RasterCoverage,
)
from population_exposure._crs import (
    boundary_tolerance,
    require_matching_crs,
    transform_geometries,
)
from population_exposure._errors import MissingPopulationDataError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Mapping

    from affine import Affine
    from rasterio import CRS
    from rasterio.coords import BoundingBox
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

RasterSource: TypeAlias = str | PathLike[str] | DatasetReader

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
    _grid: BlockGrid = field(repr=False)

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
            aligned = AlignedPopulation(population, self.crs, self.transform)
            for block in self._grid.split(area):
                values = aligned.read(block)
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
            aligned = AlignedPopulation(population, self.crs, self.transform)
            for window in self._grid.windows():
                values = aligned.read(window)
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
        grid = BlockGrid.for_source(
            footprint_reader.block_shapes[selected_band - 1],
            shape,
        )
        footprint_outline = RasterCoverage(footprint_reader).outline()

    from population_exposure._validation_cache import PopulationCheck
    from population_exposure.populations._api import ResolvedPopulation

    resolved_population = ResolvedPopulation.from_input(population)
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
        population_metadata = resolved_population.metadata_for(
            population_reader,
            total=source_total,
        )
        population_footprint = _footprint_on_population_grid(
            footprint_outline,
            population=population_reader,
            footprint_crs=footprint_crs,
            reprojecting=reprojecting,
        )
        coverage_fraction = RasterCoverage(population_reader).require_covered(
            population_footprint,
            allow_partial_coverage=allow_partial_coverage,
        )
        expected_total, data_fraction = RasterCoverage(population_reader).population_in(
            population_footprint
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
            aligned_total = AlignedPopulation(
                population_reader, footprint_crs, transform
            ).total(grid)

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
        _grid=grid,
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
