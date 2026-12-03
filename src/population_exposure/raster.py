"""Add population to raster hazards.

A raster is a grid of cells, each holding one number. Here, a hazard raster
holds hazard values, and a population raster holds counts of people.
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
from exactextract import exact_extract
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.io import DatasetReader
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely.geometry import Polygon

from population_exposure._crs import (
    boundary_tolerance,
    require_matching_crs,
    transform_geometries,
)
from population_exposure._errors import MissingPopulationDataError, PartialCoverageError
from population_exposure._validation_cache import (
    key_for_path,
    lookup,
    remember,
    total_is_usable,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Mapping

    from rasterio import CRS, Affine
    from rasterio.coords import BoundingBox
    from shapely.geometry.base import BaseGeometry

RasterSource: TypeAlias = str | PathLike[str] | DatasetReader
_DEFAULT_BLOCK_SHAPE = (256, 256)

# A hazard counts as fully inside the population raster when the share of its
# area inside the raster is within this much of 1. The allowance covers tiny
# rounding errors in the computer's math. It does not cover a real sliver of
# missing area.
COVERAGE_TOLERANCE = 1e-9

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
    """Hazard cells and estimated population on the same grid.

    "Lazy" means the cell values are not loaded until you ask for them with
    ``read`` or ``iter_blocks``.

    Population values are estimated from the chosen source and reference year.
    Each hazard cell gets the population of the source cells inside it, weighted
    by how much of each source cell it covers. The "conservation" values in
    ``attrs`` check that no population was lost or added while moving it onto
    the hazard grid. They do not check the quality of the source, and they are
    not a margin of error.

    Attributes:
        shape: The number of rows and columns in the hazard grid.
        crs: The coordinate system of the hazard grid.
        transform: The rule that turns row and column positions into map
            coordinates.
        bounds: The outer edges of the hazard grid.
        hazard_band: The band number of the hazard raster that is used,
            starting at 1.
        attrs: Read-only facts about the result, such as population totals and
            how much of the hazard is covered.
    """

    shape: tuple[int, int]
    crs: CRS
    transform: Affine
    bounds: BoundingBox
    hazard_band: int
    attrs: Mapping[str, object]
    _hazard: RasterSource = field(repr=False)
    _population: RasterSource = field(repr=False)
    _block_shape: tuple[int, int] = field(repr=False)

    def read(
        self,
        window: Window | None = None,
    ) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
        """Read hazard values and population values for the same cells.

        Args:
            window: The block of cells to read, or None to read the whole grid.

        Returns:
            tuple[numpy.ma.MaskedArray, numpy.ma.MaskedArray]: The hazard values
            and the population values on the same cells. Cells with no data
            are masked, which means they are marked as missing.

        Examples:
            >>> assignment.read()  # doctest: +SKIP
        """
        with open_raster(self._hazard, parameter="hazard") as hazard:
            hazard_values = hazard.read(self.hazard_band, window=window, masked=True)
        with open_raster(self._population, parameter="population") as population:
            with _aligned_population_reader(
                population,
                crs=self.crs,
                transform=self.transform,
                shape=self.shape,
            ) as aligned:
                population_values = aligned.read(1, window=window, masked=True)
        return hazard_values, population_values

    def iter_blocks(
        self,
    ) -> Iterator[tuple[Window, np.ma.MaskedArray, np.ma.MaskedArray]]:
        """Yield hazard and population values one block of cells at a time.

        Reading in blocks keeps memory use small for large grids.

        Yields:
            tuple[rasterio.windows.Window, numpy.ma.MaskedArray, numpy.ma.MaskedArray]:
            One block of cells, with its hazard values and population values.

        Examples:
            >>> for (
            ...     window,
            ...     hazard,
            ...     population,
            ... ) in assignment.iter_blocks():  # doctest: +SKIP
            ...     print(window)
        """
        with (
            open_raster(self._hazard, parameter="hazard") as hazard,
            open_raster(self._population, parameter="population") as population,
            _aligned_population_reader(
                population,
                crs=self.crs,
                transform=self.transform,
                shape=self.shape,
            ) as aligned,
        ):
            for window in _windows(self.shape, self._block_shape):
                yield (
                    window,
                    hazard.read(self.hazard_band, window=window, masked=True),
                    aligned.read(1, window=window, masked=True),
                )


def assign_raster_population(
    hazard: RasterSource,
    population: RasterSource,
    *,
    population_column: str,
    hazard_band: int | None,
    conservation_tolerance: float | None,
    allow_reprojection: bool,
    allow_partial_coverage: bool,
    allow_missing_population_data: bool,
) -> RasterAssignment:
    """Check the rasters and return a result with population on the hazard grid.

    The result is "lazy": cell values are not loaded until you ask for them.

    Helper functions run the checks, so this function can raise
    ``population_exposure.CrsMismatchError`` if the coordinate systems differ
    and reprojection was not allowed,
    ``population_exposure.PartialCoverageError`` if the hazard raster reaches
    outside the population raster and partial coverage was not allowed, and
    ``population_exposure.MissingPopulationDataError`` if the population raster
    has no values anywhere it covers the hazard grid and missing data was not
    allowed.

    Two separate facts are recorded in ``attrs``. Coverage says how much of the
    hazard grid sits inside the outer edge of the population raster. It must be
    complete unless partial coverage is allowed. Data support says how much of
    the hazard grid sits on cells with real population values instead of
    no-data. A no-data cell means the source has nothing to say about that
    place. Partial support is allowed and reported. An error is raised only
    when the grid has no population values at all.

    Args:
        hazard: A hazard GeoTIFF path or open Rasterio reader.
        population: A population-count raster path, an open Rasterio reader, or
            a catalog choice.
        population_column: Name recorded for the population values on the hazard grid.
        hazard_band: The hazard band number, starting at 1, or None for a
            hazard raster with one band.
        conservation_tolerance: How far apart the two population totals may be, as a
            share of the total. The totals are the population under the hazard
            footprint, and the population after it is moved onto the hazard
            grid. None uses the default.
        allow_reprojection: True to automatically convert the population raster from another
            coordinate system onto the hazard coordinate system and grid.
        allow_partial_coverage: True to allow a hazard raster that reaches
            outside the outer edge of the population raster.
        allow_missing_population_data: True to allow a hazard grid the
            population raster has no values for anywhere.

    Returns:
        RasterAssignment: A lazy result that reads hazard cells and the
        estimated population from the chosen source and reference year.

    Raises:
        ValueError: If a raster cannot be used, or if population was lost or added
            while moving it onto the hazard grid by more than the allowed
            difference.

    Examples:
        >>> assign_raster_population(  # doctest: +SKIP
        ...     "hazard.tif",
        ...     "population.tif",
        ...     population_column="population",
        ...     hazard_band=None,
        ...     conservation_tolerance=None,
        ...     allow_reprojection=False,
        ...     allow_partial_coverage=False,
        ...     allow_missing_population_data=False,
        ... )
    """
    hazard_source = normalize_raster_source(hazard, parameter="hazard")

    with open_raster(hazard_source, parameter="hazard") as hazard_reader:
        selected_band = _select_hazard_band(hazard_reader, hazard_band)
        validate_raster_grid(hazard_reader, name="hazard")
        hazard_crs = hazard_reader.crs
        assert hazard_crs is not None
        shape = hazard_reader.shape
        transform = hazard_reader.transform
        bounds = hazard_reader.bounds
        block_shape = _safe_block_shape(
            hazard_reader.block_shapes[selected_band - 1],
            shape,
        )
        footprint = raster_footprint(hazard_reader)

    from population_exposure.populations._api import (
        metadata_for_reader,
        receipt_population_total,
        resolve_for_assignment,
    )

    resolved_population = resolve_for_assignment(population)
    population_source = normalize_raster_source(
        resolved_population.source,
        parameter="population",
    )
    with open_raster(population_source, parameter="population") as population_reader:
        validate_raster_grid(population_reader, name="population")
        reprojecting = require_matching_crs(
            hazard_crs,
            population_reader.crs,
            hazard_kind="raster",
            allow_reprojection=allow_reprojection,
        )
        source_total = population_total_for_assignment(
            population_reader,
            receipt_total=receipt_population_total(resolved_population),
            reuse_saved=not isinstance(resolved_population.source, DatasetReader),
        )
        population_metadata = metadata_for_reader(
            resolved_population,
            population_reader,
            total=source_total,
        )
        population_footprint = _footprint_on_population_grid(
            footprint,
            population=population_reader,
            footprint_crs=hazard_crs,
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
        # Check for population values before converting the raster, so a hazard
        # with none fails fast, without the slow step of moving population onto
        # the hazard grid first.
        _require_raster_population_data(
            data_fraction,
            allow_missing_population_data=allow_missing_population_data,
        )
        aligned_total = _aligned_population_total(
            population_reader,
            crs=hazard_crs,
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
            "Population was not conserved while moving it onto the hazard grid. "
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
        crs=hazard_crs,
        transform=transform,
        bounds=bounds,
        hazard_band=selected_band,
        attrs=attrs,
        _hazard=hazard_source,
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
            ``"hazard"``.

    Returns:
        RasterSource: The open reader as given, or the path as a ``Path``.

    Raises:
        TypeError: If the source is neither a path nor an open reader.
        ValueError: If the reader is closed, or the path is missing or is not a
            GeoTIFF.

    Examples:
        >>> normalize_raster_source("missing.tif", parameter="hazard")
        Traceback (most recent call last):
        ...
        ValueError: hazard raster path does not exist or is not a file: missing.tif.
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
            ``"hazard"``.

    Yields:
        rasterio.io.DatasetReader: An open reader. Readers passed in stay open
        afterward; readers opened from a path are closed.

    Raises:
        ValueError: If the reader is closed, or the path cannot be opened.

    Examples:
        >>> with open_raster(
        ...     "hazard.tif", parameter="hazard"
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
    _check_population_structure(population)
    return _scan_population_values(population)


def population_total_for_assignment(
    population: DatasetReader,
    *,
    receipt_total: float | None = None,
    reuse_saved: bool = True,
) -> float:
    """Check a population raster for an assignment, skipping a repeated full read.

    The quick checks always run. The slow read of every cell is skipped when the
    total is already known for this exact version of the file: either from a
    verified receipt, or from an earlier check of a local GeoTIFF with the same
    full path, size and modification time. Rasters that have no stable file on
    disk, such as in-memory rasters, are always read in full, and so are
    GeoTIFFs that depend on other files (such as a ``.msk`` mask or ``.aux.xml``
    file beside them), because those files can change without changing the
    GeoTIFF itself. A raster that
    fails the check is never remembered as valid. Anything that
    ``validate_population_raster`` would reject raises the same ``ValueError``.

    Args:
        population: An open population raster.
        receipt_total: The total saved in a receipt that was just verified
            against the file, or None.
        reuse_saved: Whether a saved total may be used or recorded. Pass False
            for a reader the caller opened and may have kept open while its
            file was replaced, since the file on disk may no longer be the file
            being read.

    Returns:
        float: The sum of all the population values that are not no-data.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     population_total_for_assignment(raster)
        10.0
    """
    _check_population_structure(population)
    standalone = len(population.files) == 1
    if reuse_saved and standalone:
        if receipt_total is not None and total_is_usable(receipt_total):
            return float(receipt_total)
        key = key_for_path(population.name) if population.driver == "GTiff" else None
    else:
        key = None
    if key is not None:
        saved = lookup(key).get("population_total")
        if isinstance(saved, float):
            return saved
    total = _scan_population_values(population)
    # Remember the answer only if the file did not change while it was read.
    if key is not None and total_is_usable(total) and key_for_path(key.path) == key:
        remember(key, population_total=total)
    return total


def _check_population_structure(population: DatasetReader) -> None:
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
        ...     _check_population_structure(raster)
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


def _scan_population_values(population: DatasetReader) -> float:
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
        ...     _scan_population_values(raster)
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
            ``"hazard"``.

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


def _select_hazard_band(
    hazard: DatasetReader,
    requested: int | None,
) -> int:
    """Pick one hazard band. Never guess when there are several bands.

    Args:
        hazard: An open hazard raster.
        requested: A band number, starting at 1, or None for a raster with one band.

    Returns:
        int: The band number to use, starting at 1.

    Raises:
        ValueError: If the raster has no bands, has several bands and none was
            requested, or the requested band does not exist.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("hazard.tif") as raster:  # doctest: +SKIP
        ...     _select_hazard_band(raster, None)
        1
    """
    if hazard.count < 1:  # pragma: no cover
        raise ValueError("The hazard raster must have at least one band.")
    if requested is None:
        if hazard.count != 1:
            raise ValueError(
                "The hazard raster has more than one band. Pick one with hazard_band."
            )
        return 1
    if requested < 1 or requested > hazard.count:
        raise ValueError(
            f"hazard_band must be between 1 and {hazard.count}. Got {requested}."
        )
    return requested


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
    """Give the footprint of a hazard raster in the coordinate system of the population raster.

    Args:
        footprint: The outer edge of the hazard grid, in the hazard coordinate
            system.
        population: The open population raster.
        footprint_crs: The hazard coordinate system.
        reprojecting: True when the coordinate systems differ and the caller
            allowed automatic conversion.

    Returns:
        shapely.geometry.base.BaseGeometry: The hazard footprint in the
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
    """Check that the hazard grid sits inside the outer edge of the population raster.

    Coverage is measured against the outer edge of the population raster.
    No-data cells inside that edge, such as ocean or empty land, still count as
    covered. So an ordinary coastal hazard grid is not rejected here.

    Args:
        footprint: The hazard footprint, in the population coordinate system.
        population: The open population raster.
        allow_partial_coverage: True when the caller accepted a hazard grid
            that reaches outside the population raster.

    Returns:
        float: The share of the hazard footprint's area that sits inside the
        population raster, from 0 to 1.

    Raises:
        PartialCoverageError: If the two footprints share no area, or if the hazard reaches
            outside the population raster and partial coverage was not
            allowed.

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
    hazard_bounds = ", ".join(f"{value:g}" for value in footprint.bounds)
    population_bounds = ", ".join(f"{value:g}" for value in population.bounds)
    if fraction <= 0.0:
        raise PartialCoverageError(
            "The hazard raster lies entirely outside the population raster. "
            f"Hazard edges on the population grid: ({hazard_bounds}). "
            f"Population edges: ({population_bounds}). Use a population raster "
            "that overlaps the hazard raster."
        )
    # Round coverage that is nearly complete up to exactly 1, so the reported
    # share and the "complete" flag never disagree.
    if fraction >= 1.0 - COVERAGE_TOLERANCE:
        return 1.0
    if allow_partial_coverage:
        return min(fraction, _JUST_BELOW_ONE)
    raise PartialCoverageError(
        f"The hazard raster reaches outside the population raster. Only "
        f"{fraction:.1%} of its grid sits inside. By default, coverage must be "
        "complete, because cells beyond the population raster would come back "
        "masked (hidden) instead of being reported as unknown. Hazard edges on "
        f"the population grid: ({hazard_bounds}). Population edges: "
        f"({population_bounds}). Use a population raster that reaches past the "
        "hazard grid, clip the hazard raster, or allow partial coverage with "
        "pe.assign_population(hazard, population, allow_partial_coverage=True). "
        "That records 'population_coverage_fraction' and "
        "'population_coverage_complete' in the attrs of the result."
    )


def _require_raster_population_data(
    data_fraction: float,
    *,
    allow_missing_population_data: bool,
) -> None:
    """Check that the population raster has values somewhere on the hazard grid.

    Args:
        data_fraction: The share of the hazard grid that has real population
            values.
        allow_missing_population_data: True when the caller accepts a hazard grid that
            has no population values.

    Returns:
        None.

    Raises:
        MissingPopulationDataError: If no hazard cell has a population value and missing data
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
        "The population raster has no values anywhere it covers the hazard "
        "grid. Every cell it has there is no-data. No-data means the "
        "population source has nothing to say about that place. It is not "
        "proof that nobody lives there, so it is not reported as zero. Use a "
        "population raster that has values there, or allow missing data with "
        "pe.assign_population(hazard, population, "
        "allow_missing_population_data=True). That records "
        "'population_data_fraction' and 'population_data_complete' in the "
        "attrs of the result."
    )


def _population_in_footprint(
    population: DatasetReader,
    footprint: BaseGeometry,
) -> tuple[float, float]:
    """Measure the population under the hazard footprint, and how much of it has data.

    The share is worked out from the cells of the population raster itself, not
    from the grid after population is moved onto the hazard grid. That moving
    step marks an output cell as valid if any part of it had a value. A cell
    that is half missing would then look complete.

    The share is the area of source cells that have values, measured on the flat
    map of the population raster. It is not real surface area on the Earth, and
    it is not a share of the population. Never use it to scale up or guess a
    partial total.

    Args:
        population: The open population raster.
        footprint: The outer edge of the hazard grid, in the population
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
    supported = valid_cells * cell_area
    # Compare against the size of one cell, not against the whole footprint, so
    # a fully missing cell is never rounded away on a very large hazard grid.
    if area - supported <= COVERAGE_TOLERANCE * cell_area:
        return total, 1.0
    # Stay just below 1, so the share and the "complete" flag agree.
    return total, min(float(np.clip(supported / area, 0.0, 1.0)), _JUST_BELOW_ONE)


@contextmanager
def _aligned_population_reader(
    population: DatasetReader,
    *,
    crs: CRS,
    transform: Affine,
    shape: tuple[int, int],
) -> Generator[WarpedVRT]:
    """Yield a view of the population raster on the hazard grid.

    The view is virtual. Nothing is copied to disk. Values are worked out as
    they are read.

    Args:
        population: The open population raster.
        crs: The hazard coordinate system.
        transform: The transform of the hazard grid, which places its cells on the map.
        shape: The hazard grid shape as rows and columns.

    Yields:
        rasterio.vrt.WarpedVRT: A reader that shows the population on the
        hazard grid.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     with _aligned_population_reader(
        ...         raster,
        ...         crs=raster.crs,
        ...         transform=raster.transform,
        ...         shape=raster.shape,
        ...     ) as aligned:
        ...         aligned.shape
        (10, 10)
    """
    with WarpedVRT(
        population,
        crs=crs,
        transform=transform,
        height=shape[0],
        width=shape[1],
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
    """Add up the population on the hazard grid, one block of cells at a time.

    Args:
        population: The open population raster.
        crs: The hazard coordinate system.
        transform: The transform of the hazard grid, which places its cells on the map.
        shape: The hazard grid shape as rows and columns.
        block_shape: The size of each block of cells read at a time.

    Returns:
        float: The total population on the hazard grid.

    Raises:
        ValueError: If the population on the hazard grid has values that are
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
    with _aligned_population_reader(
        population,
        crs=crs,
        transform=transform,
        shape=shape,
    ) as aligned:
        for window in _windows(shape, block_shape):
            values = aligned.read(1, window=window, masked=True)
            valid = np.asarray(values.compressed(), dtype=float)
            if not np.isfinite(valid).all():  # pragma: no cover
                raise ValueError(
                    "Population on the hazard grid has values that are not real numbers, other than no-data."
                )
            if (valid < 0).any():  # pragma: no cover
                raise ValueError("Population on the hazard grid has negative values.")
            total += float(valid.sum(dtype=np.float64))
    return total


def _safe_block_shape(
    block_shape: tuple[int, int],
    shape: tuple[int, int],
) -> tuple[int, int]:
    """Cap very large blocks of cells, so each read stays small.

    Args:
        block_shape: The block size of the source, as rows and columns.
        shape: The grid shape as rows and columns.

    Returns:
        tuple[int, int]: The block size, no larger than 256 by 256 or the grid.

    Examples:
        >>> _safe_block_shape((1024, 1024), (500, 100))
        (256, 100)
    """
    rows = min(block_shape[0], _DEFAULT_BLOCK_SHAPE[0], shape[0])
    columns = min(block_shape[1], _DEFAULT_BLOCK_SHAPE[1], shape[1])
    return rows, columns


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
