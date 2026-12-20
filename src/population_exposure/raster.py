"""Add population to raster footprints.

A raster is a grid of cells, each holding one number. Here, a footprint raster
holds footprint values, and a population raster holds counts of people. The
result is an xarray Dataset that holds both on the footprint grid.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio
import xarray as xr
from rasterio.errors import RasterioIOError
from rasterio.io import DatasetReader

from population_exposure._blocks import AlignedPopulation, BlockGrid
from population_exposure._coverage import (
    RasterCoverage,
)
from population_exposure._crs import (
    boundary_tolerance,
    cell_size,
    require_matching_crs,
    transform_geometries,
)
from population_exposure._data_array import (
    DataArrayFootprint,
    reject_footprint_band,
)
from population_exposure._errors import MissingPopulationDataError
from population_exposure._raster_checks import ConservationTolerance, RasterChecks

if TYPE_CHECKING:
    from collections.abc import Generator

    from affine import Affine
    from rasterio import CRS
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

type RasterSource = str | PathLike[str] | DatasetReader

FOOTPRINT_VARIABLE = "footprint"
"""Name of the footprint values in a raster result."""

_SPATIAL_REF = "spatial_ref"

# Names a raster result already uses, so the population layer cannot take them.
RESERVED_NAMES = frozenset({FOOTPRINT_VARIABLE, "x", "y", _SPATIAL_REF})

# The largest whole number float64 can hold exactly is 2**53.
_LARGEST_EXACT_FLOAT64 = 2**53


@dataclass(frozen=True, slots=True)
class FootprintGrid:
    """The cells of a north-up footprint raster and where they sit on the map.

    Attributes:
        shape: The number of rows and columns.
        crs: The coordinate system of the grid.
        transform: The rule that turns row and column positions into map
            coordinates. It has no rotation.

    Examples:
        >>> from affine import Affine
        >>> from rasterio import CRS
        >>> grid = FootprintGrid(
        ...     (2, 3), CRS.from_epsg(4326), Affine(1, 0, 10, 0, -1, 5)
        ... )
        >>> grid.x().tolist(), grid.y().tolist()
        ([10.5, 11.5, 12.5], [4.5, 3.5])
    """

    shape: tuple[int, int]
    crs: CRS
    transform: Affine

    def x(self) -> np.ndarray:
        """Give the map position of the center of each column.

        Returns:
            One value for each column, from left to right.

        Examples:
            >>> from affine import Affine
            >>> from rasterio import CRS
            >>> FootprintGrid(
            ...     (1, 2), CRS.from_epsg(4326), Affine(2, 0, 0, 0, -2, 0)
            ... ).x()
            array([1., 3.])
        """
        columns = np.arange(self.shape[1], dtype="float64") + 0.5
        return self.transform.c + columns * self.transform.a

    def y(self) -> np.ndarray:
        """Give the map position of the center of each row.

        Returns:
            One value for each row, from top to bottom.

        Examples:
            >>> from affine import Affine
            >>> from rasterio import CRS
            >>> FootprintGrid(
            ...     (2, 1), CRS.from_epsg(4326), Affine(2, 0, 0, 0, -2, 0)
            ... ).y()
            array([-1., -3.])
        """
        rows = np.arange(self.shape[0], dtype="float64") + 0.5
        return self.transform.f + rows * self.transform.e

    def spatial_ref(self) -> xr.DataArray:
        """Describe the coordinate system the way rioxarray and GDAL read it.

        Returns:
            A value-less coordinate whose attributes hold the coordinate
            system as WKT text and the GDAL transform. This follows the
            ``spatial_ref`` convention, so ``rioxarray`` can read the coordinate
            system from the result, and NetCDF readers can find it.

        Examples:
            >>> from affine import Affine
            >>> from rasterio import CRS
            >>> grid = FootprintGrid(
            ...     (1, 1), CRS.from_epsg(4326), Affine(1, 0, 0, 0, -1, 0)
            ... )
            >>> grid.spatial_ref().attrs["GeoTransform"]
            '0.0 1.0 0.0 0.0 0.0 -1.0'
        """
        wkt = self.crs.to_wkt()
        geo_transform = " ".join(
            str(float(value)) for value in self.transform.to_gdal()
        )
        return xr.DataArray(
            0,
            attrs={
                "crs_wkt": wkt,
                "spatial_ref": wkt,
                "GeoTransform": geo_transform,
            },
        )

    def dataset(
        self,
        variables: dict[str, np.ndarray],
        attrs: dict[str, object],
    ) -> xr.Dataset:
        """Put arrays that cover this grid into one xarray Dataset.

        Args:
            variables: Arrays with the shape of the grid, by name.
            attrs: Facts about the result, stored on the Dataset.

        Returns:
            A Dataset with ``y`` and ``x`` dimensions, a ``spatial_ref``
            coordinate, and one variable for each array.

        Examples:
            >>> from affine import Affine
            >>> from rasterio import CRS
            >>> grid = FootprintGrid(
            ...     (1, 2), CRS.from_epsg(4326), Affine(1, 0, 0, 0, -1, 0)
            ... )
            >>> grid.dataset({"a": np.zeros((1, 2))}, {}).sizes["x"]
            2
        """
        return xr.Dataset(
            {
                name: xr.DataArray(
                    values,
                    dims=("y", "x"),
                    attrs={"grid_mapping": _SPATIAL_REF},
                )
                for name, values in variables.items()
            },
            coords={"y": self.y(), "x": self.x(), _SPATIAL_REF: self.spatial_ref()},
            attrs=attrs,
        )


def _footprint_values(reader: DatasetReader, band: int) -> np.ndarray:
    """Read one footprint band as numbers, with ``NaN`` where there is no data.

    Whole-number bands are turned into decimal numbers so they can hold
    ``NaN``. Small ones become float32 and larger ones float64, so no value
    changes. A 64-bit band with a value too large for float64 to hold exactly
    is refused instead of being rounded. A band with a scale or offset is
    decoded in float64.

    Args:
        reader: The open footprint raster.
        band: The band number, starting at 1.

    Returns:
        The band values, with no-data cells set to ``NaN``.

    Raises:
        ValueError: If a whole-number value is too large to keep exactly.

    Examples:
        >>> with rasterio.open("footprint.tif") as reader:  # doctest: +SKIP
        ...     _footprint_values(reader, 1).dtype
        dtype('float32')
    """
    values = reader.read(band, masked=True)
    if values.dtype.kind in "iu" and values.dtype.itemsize == 8 and values.count():
        largest = max(abs(int(values.min())), abs(int(values.max())))
        if largest > _LARGEST_EXACT_FLOAT64:
            raise ValueError(
                f"The footprint raster holds the whole number {largest:,}, which is "
                "too large to keep exactly in the result. The result stores "
                "footprint values as decimal numbers, which hold whole numbers "
                f"exactly only up to {_LARGEST_EXACT_FLOAT64:,}. Use smaller "
                "values, for example codes that point to a lookup table."
            )
    scale = reader.scales[band - 1]
    offset = reader.offsets[band - 1]
    if scale != 1.0 or offset != 0.0:
        decoded = np.ma.filled(values.astype(np.float64), np.nan)
        return decoded * scale + offset
    dtype = np.result_type(values.dtype, np.float32)
    return np.ma.filled(values.astype(dtype), np.nan)


def assign_raster_population(
    footprint: RasterSource | xr.DataArray,
    population: PopulationSource,
    *,
    population_column: str,
    footprint_band: int | None,
    conservation_tolerance: float | None,
    allow_reprojection: bool,
    allow_partial_coverage: bool,
    allow_missing_population_data: bool,
) -> xr.Dataset:
    """Check the rasters and return the footprint and the population on one grid.

    The whole result is worked out before it is returned, so it does not keep
    any file open. The population is moved onto the footprint grid once, block
    by block, and the same values are used to check that no people were lost.

    Helper functions run the checks, so this function can raise
    ``population_exposure.CrsMismatchError`` if the coordinate systems differ
    and reprojection was not allowed,
    ``population_exposure.PartialCoverageError`` if the footprint raster reaches
    outside the population raster and partial coverage was not allowed, and
    ``population_exposure.MissingPopulationDataError`` if the population raster
    has no values anywhere it covers the footprint grid and missing data was not
    allowed.

    Two separate facts are recorded in ``attrs["population_assignment"]``.
    Coverage says how much of the footprint grid sits inside the outer edge of
    the population raster. It must be complete unless partial coverage is
    allowed. Data support says how much of the footprint grid sits on cells
    with real population values instead of no-data. A no-data cell means the
    source has nothing to say about that place. Partial support is allowed and
    reported. An error is raised only when the grid has no population values
    at all.

    Args:
        footprint: A footprint GeoTIFF path, open Rasterio reader, or
            two-dimensional xarray DataArray with a ``spatial_ref`` coordinate.
        population: A population-count raster path, a ``PopulationGrid``, or a
            catalog choice.
        population_column: Name of the population variable in the result.
        footprint_band: The footprint band number, starting at 1, or None for a
            footprint raster with one band. It must be None for a DataArray.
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
        xarray.Dataset: The footprint values in ``footprint`` and the estimated
        population in a variable named by ``population_column``, on ``y`` and
        ``x`` cell centers, with the coordinate system in ``spatial_ref``.

    Raises:
        ValueError: If a raster cannot be used, if the footprint raster is
            rotated, if ``population_column`` is a name the result already
            uses (``"footprint"``, ``"x"``, ``"y"`` or ``"spatial_ref"``), if a
            DataArray footprint cannot be used or is given a ``footprint_band``,
            if a 64-bit footprint value is too large to keep exactly, or if
            population was lost or added while moving it onto the footprint
            grid by more than the allowed difference.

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
    if population_column in RESERVED_NAMES:
        names = ", ".join(repr(name) for name in sorted(RESERVED_NAMES))
        raise ValueError(
            f"population_column cannot be {population_column!r} for a raster "
            f"footprint, because the result already uses that name. The names "
            f"{names} are taken."
        )
    with _open_footprint(footprint, footprint_band) as footprint_reader:
        checks = RasterChecks(footprint_reader)
        selected_band = checks.select_footprint_band(footprint_band)
        checks.validate_grid(name="footprint")
        checks.require_north_up(name="footprint")
        footprint_crs = footprint_reader.crs
        assert footprint_crs is not None
        layout = FootprintGrid(
            footprint_reader.shape, footprint_crs, footprint_reader.transform
        )
        grid = BlockGrid.for_source(
            footprint_reader.block_shapes[selected_band - 1],
            layout.shape,
        )
        footprint_outline = RasterCoverage(footprint_reader).outline()
        footprint_values = _footprint_values(footprint_reader, selected_band)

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
        RasterChecks(population_reader).validate_grid(name="population")
        reprojecting = require_matching_crs(
            footprint_crs,
            population_reader.crs,
            footprint_kind="raster",
            allow_reprojection=allow_reprojection,
        )
        population_crs = population_reader.crs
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
            # and no reason to warp every block just to fill it with no-data.
            population_values = np.full(layout.shape, np.nan, dtype="float64")
        else:
            population_values = AlignedPopulation(
                population_reader, footprint_crs, layout.transform
            ).read_grid(grid)
    aligned_total = float(np.nansum(population_values, dtype="float64"))

    tolerance = ConservationTolerance.resolve(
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

    attrs: dict[str, object] = {
        "population_assignment": {
            "method": "raster_sum_resampling",
            "population_crs": population_crs.to_string(),
            "population_band": 1,
            "footprint_band": selected_band,
            "reprojected": reprojecting,
            "partial_coverage_allowed": allow_partial_coverage,
            "missing_population_data_allowed": allow_missing_population_data,
            "population_coverage_fraction": coverage_fraction,
            "population_coverage_complete": coverage_fraction == 1.0,
            "population_data_fraction": data_fraction,
            "population_data_complete": data_fraction == 1.0,
            "source_total": source_total,
            "covered_total": expected_total,
            "aligned_total": aligned_total,
            "conservation_tolerance": tolerance,
            "conservation_relative_difference": relative_difference,
        },
        "population_source": dict(population_metadata),
    }
    return layout.dataset(
        {
            FOOTPRINT_VARIABLE: footprint_values,
            population_column: population_values,
        },
        attrs,
    )


@contextmanager
def _open_footprint(
    footprint: RasterSource | xr.DataArray,
    footprint_band: int | None,
) -> Generator[DatasetReader]:
    """Open a footprint raster, whether it is a file, a reader or a DataArray.

    A DataArray is checked and written to a GeoTIFF in memory first, so the
    rest of the raster code reads it exactly as it reads a file.

    Args:
        footprint: A GeoTIFF path, an open Rasterio reader, or an xarray
            DataArray.
        footprint_band: The band number given by the caller, which must be
            None for a DataArray.

    Yields:
        rasterio.io.DatasetReader: An open reader for the footprint. The
        helpers this calls raise a ``TypeError`` if the footprint is not a
        supported type or a DataArray does not hold numbers, and a
        ``ValueError`` if the footprint cannot be used.

    Examples:
        >>> with _open_footprint(  # doctest: +SKIP
        ...     "footprint.tif", None
        ... ) as reader:
        ...     reader.count
        1
    """
    if isinstance(footprint, xr.DataArray):
        reject_footprint_band(footprint_band)
        with DataArrayFootprint.from_data_array(footprint).open() as reader:
            yield reader
        return
    source = normalize_raster_source(footprint, parameter="footprint")
    with open_raster(source, parameter="footprint") as reader:
        yield reader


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
        max_segment_length=cell_size(population),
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
        "'population_data_fraction' and 'population_data_complete' in "
        "attrs['population_assignment'] of the result."
    )
