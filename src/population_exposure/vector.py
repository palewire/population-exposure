"""Add population to vector footprints.

A vector footprint is a set of shapes (polygons) drawn on a map, such as a flood
zone or a wildfire boundary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypeAlias, cast

import geopandas as gpd
import numpy as np
import shapely
from exactextract import exact_extract
from pyogrio.errors import DataSourceError

from population_exposure._crs import (
    as_crs,
    boundary_tolerance,
    reject_wrapped_geometries,
    require_matching_crs,
    split_wrapped_geometries,
    transform_geometries,
)
from population_exposure._geodesic import SurfaceCoverage
from population_exposure._polygons import PolygonParts
from population_exposure._raster_checks import RasterChecks
from population_exposure._vector_checks import (
    _ROW_ID,
    COVERAGE_COMPLETE_COLUMN,
    COVERAGE_FRACTION_COLUMN,
    DATA_COMPLETE_COLUMN,
    DATA_FRACTION_COLUMN,
    FeatureAudit,
)
from population_exposure.raster import (
    normalize_raster_source,
    open_raster,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

_POLYGON_TYPES = frozenset({"Polygon", "MultiPolygon"})
AntimeridianMode: TypeAlias = Literal["error", "split"]

_COVERAGE_COLUMNS = (COVERAGE_FRACTION_COLUMN, COVERAGE_COMPLETE_COLUMN)
_DATA_COLUMNS = (DATA_FRACTION_COLUMN, DATA_COMPLETE_COLUMN)

# The largest number just below 1. It stops a share that is not complete from
# rounding up to a complete-looking 1.0.
_JUST_BELOW_ONE = float(np.nextafter(1.0, 0.0))


def assign_vector_population(
    footprint: gpd.GeoDataFrame | Path,
    population: PopulationSource,
    *,
    population_column: str,
    antimeridian: AntimeridianMode,
    allow_overlaps: bool,
    keep_polygon_parts: bool,
    allow_reprojection: bool,
    allow_partial_coverage: bool,
    allow_missing_population_data: bool,
) -> gpd.GeoDataFrame:
    """Add an estimated population to each polygon feature.

    Each population cell adds to a feature in proportion to how much of the
    cell the feature covers. The estimate comes from the chosen population
    source and reference year. It is not a count of people actually seen, or of
    who was there when the event happened.

    Helper functions run the checks, so this function can raise
    ``population_exposure.CrsMismatchError`` if the coordinate systems differ
    and reprojection was not allowed,
    ``population_exposure.PartialCoverageError`` if a feature reaches outside
    the population raster and partial coverage was not allowed, and
    ``population_exposure.MissingPopulationDataError`` if the population raster
    has no values under a feature and missing data was not allowed. It can also
    raise ``RuntimeError`` if partial coverage is requested and the part of a
    feature that overlaps the population raster has no polygon area.

    Two separate facts are reported for every feature. Coverage says how much
    of the feature sits inside the outer edge of the population raster. It must
    be complete unless partial coverage is allowed. Data support says how much
    of the feature sits on cells with real population values instead of
    no-data. A no-data cell means the source has nothing to say about that
    place. Partial support is allowed and reported. An error is raised only
    when a feature has no population values at all.

    Args:
        footprint: A GeoDataFrame of polygons, or a path to a vector file.
        population: A population-count raster path, an open Rasterio reader, or
            a catalog choice.
        population_column: Name of the population column to add.
        antimeridian: ``"error"`` to reject boundaries that cross the
            antimeridian (the line where longitude jumps between 180 and -180)
            without being split, or ``"split"`` to fix them for the
            calculation.
        allow_overlaps: True to allow polygons that overlap each other.
        keep_polygon_parts: True to keep only the polygon parts of a
            GeometryCollection and drop its lines and points. The returned
            geometry is not changed. The index labels of rows that lost parts
            are listed in ``attrs``.
        allow_reprojection: True to automatically convert the footprint shapes to
            the population coordinate system.
        allow_partial_coverage: True to allow features that reach outside the
            population raster, and to report the approximate share of each feature's
            real surface area that was covered. This share is not the share of
            the population that was counted, so do not use it to scale up a
            partial total.
        allow_missing_population_data: True to return ``NaN`` instead of raising an error for
            a feature that has no population values under it.

    Returns:
        geopandas.GeoDataFrame: The footprint features with the population column added,
        plus the two data support columns, plus the two coverage columns when
        partial coverage is allowed.

    Raises:
        ValueError: If the footprint shapes or the column names cannot be used.

    Examples:
        >>> import geopandas as gpd
        >>> from shapely.geometry import box
        >>> footprint = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:3857")
        >>> assign_vector_population(  # doctest: +SKIP
        ...     footprint,
        ...     "population.tif",
        ...     population_column="population",
        ...     antimeridian="error",
        ...     allow_overlaps=False,
        ...     keep_polygon_parts=False,
        ...     allow_reprojection=False,
        ...     allow_partial_coverage=False,
        ...     allow_missing_population_data=False,
        ... )
    """
    source = _load_vector(footprint)
    checked = source
    dropped_rows: list[object] = []
    merge_rows: list[int] = []
    if keep_polygon_parts:
        # When splitting at the antimeridian, each part is split on its own
        # first, and the parts are merged afterwards. Merging first could let
        # a wide wrapped polygon swallow a polygon that sits inside it.
        merge_early = antimeridian != "split"
        checked, dropped_rows = PolygonParts.only_polygons(source, merge=merge_early)
        if not merge_early:
            merge_rows = [
                position
                for position, geometry in enumerate(source.geometry.to_numpy())
                if isinstance(geometry, shapely.GeometryCollection)
            ]
    _validate_vector(
        checked,
        population_column=population_column,
        antimeridian=antimeridian,
        allow_partial_coverage=allow_partial_coverage,
    )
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
            source.crs,
            population_reader.crs,
            footprint_kind="vector",
            allow_reprojection=allow_reprojection,
        )
        geometries = _geometries_on_population_grid(
            checked,
            population_reader,
            reprojecting=reprojecting,
            antimeridian=antimeridian,
            merge_rows=merge_rows,
        )
        if (antimeridian == "split" or reprojecting) and not shapely.is_valid(
            np.asarray(geometries, dtype=object)
        ).all():
            raise ValueError("The footprint vector contains invalid geometry.")
        audit = FeatureAudit(geometries, population_reader, source.index)
        if not allow_overlaps:
            audit.reject_overlaps()
        population_total = check.total(population_reader, resolved_population, seen)
        population_metadata = resolved_population.metadata_for(
            population_reader,
            total=population_total,
        )
        coverage = audit.coverage_fractions()
        covered = coverage == 1.0
        audit.require_coverage(coverage, allow_partial_coverage=allow_partial_coverage)
        outside = coverage <= 0.0
        working = gpd.GeoDataFrame(
            {_ROW_ID: np.arange(len(geometries), dtype=np.int64)},
            geometry=geometries,
            crs=population_reader.crs,
        )
        summary = cast(
            "pd.DataFrame",
            exact_extract(
                population_reader,
                working,
                ["sum", "count"],
                include_cols=_ROW_ID,
                output="pandas",
                strategy="feature-sequential",
            ),
        )
        totals, valid_cells = FeatureAudit.ordered_totals(
            summary,
            expected_rows=len(working),
            spatial_coverage=coverage,
        )
        data = audit.data_fractions(valid_cells)
        audit.require_population_data(
            data,
            allow_missing_population_data=allow_missing_population_data,
            outside=outside,
        )
        surface_coverage = (
            SurfaceCoverage.fractions(
                geometries,
                population_reader,
                population_reader.crs,
                covered=covered,
                outside=outside,
            )
            if allow_partial_coverage
            else None
        )
        population_crs = population_reader.crs

    result = source
    result[population_column] = totals
    result[DATA_FRACTION_COLUMN] = data
    result[DATA_COMPLETE_COLUMN] = data == 1.0
    if allow_partial_coverage:
        assert surface_coverage is not None
        result[COVERAGE_FRACTION_COLUMN] = surface_coverage
        result[COVERAGE_COMPLETE_COLUMN] = covered
    result.attrs = {
        **source.attrs,
        "population_assignment": {
            "method": "exactextract_sum",
            "population_crs": population_crs.to_string(),
            "population_band": 1,
            "overlaps_allowed": allow_overlaps,
            "reprojected": reprojecting,
            "partial_coverage_allowed": allow_partial_coverage,
            "missing_population_data_allowed": allow_missing_population_data,
            **({"rows_with_dropped_parts": dropped_rows} if keep_polygon_parts else {}),
        },
        "population_source": population_metadata,
    }
    return result


def _load_vector(footprint: gpd.GeoDataFrame | Path) -> gpd.GeoDataFrame:
    """Read a vector file, or make a copy of a table passed in by the caller.

    Args:
        footprint: A GeoDataFrame to copy, or a path to a vector file.

    Returns:
        geopandas.GeoDataFrame: A copy of the table, or the features read from
        the file.

    Raises:
        ValueError: If the file cannot be read as a vector file.

    Examples:
        >>> import geopandas as gpd
        >>> from shapely.geometry import box
        >>> frame = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:3857")
        >>> _load_vector(frame).equals(frame)
        True
    """
    if isinstance(footprint, gpd.GeoDataFrame):
        return cast("gpd.GeoDataFrame", footprint.copy(deep=True))
    try:
        return cast("gpd.GeoDataFrame", gpd.read_file(footprint, engine="pyogrio"))
    except DataSourceError as error:
        raise ValueError(
            f"The footprint vector could not be read: {footprint}."
        ) from error


def _validate_vector(
    footprint: gpd.GeoDataFrame,
    *,
    population_column: str,
    antimeridian: AntimeridianMode,
    allow_partial_coverage: bool,
) -> None:
    """Check the footprint shapes, and check that the new column names are free.

    Args:
        footprint: The loaded footprint features.
        population_column: Name of the population column to add.
        antimeridian: How to handle boundaries that cross the antimeridian.
        allow_partial_coverage: True when coverage columns will be added
            along with the data support columns.

    Returns:
        None.

    Raises:
        ValueError: If an output column name is already taken, the coordinate
            system is missing, or the shapes cannot be used.

    Examples:
        >>> import geopandas as gpd
        >>> from shapely.geometry import box
        >>> footprint = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:3857")
        >>> _validate_vector(
        ...     footprint,
        ...     population_column="population",
        ...     antimeridian="error",
        ...     allow_partial_coverage=False,
        ... )
    """
    reserved = _DATA_COLUMNS + (_COVERAGE_COLUMNS if allow_partial_coverage else ())
    if population_column in reserved:
        raise ValueError(
            f"population_column cannot be {population_column!r}, because that "
            "column is added automatically. These columns are added: "
            f"{', '.join(repr(name) for name in reserved)}."
        )
    if population_column in footprint.columns:
        raise ValueError(
            f"footprint already has a column named {population_column!r}. "
            "Choose a different population_column."
        )
    taken = [name for name in reserved if name in footprint.columns]
    if taken:
        names = ", ".join(repr(name) for name in taken)
        raise ValueError(
            f"footprint already has a column named {names}. Rename it before "
            "assigning population, which adds these columns: "
            f"{', '.join(repr(name) for name in reserved)}."
        )
    if footprint.crs is None:
        raise ValueError("The footprint vector must define a CRS (coordinate system).")
    if footprint.empty:
        raise ValueError("The footprint vector must have at least one polygon feature.")
    if footprint.geometry.isna().any():
        raise ValueError("The footprint vector has rows with no geometry.")
    if footprint.geometry.is_empty.any():
        raise ValueError("The footprint vector has empty geometry.")
    if antimeridian == "error" and not footprint.geometry.is_valid.all():
        raise ValueError("The footprint vector contains invalid geometry.")
    non_polygon = ~footprint.geom_type.isin(_POLYGON_TYPES)
    if non_polygon.any():
        found = ", ".join(sorted(footprint.loc[non_polygon].geom_type.unique()))
        raise ValueError(
            "The footprint vector must contain only Polygon or MultiPolygon geometry. "
            f"Found {found}."
            + (
                " To keep only the polygon parts of a GeometryCollection, "
                "pass keep_polygon_parts=True."
                if "GeometryCollection" in found
                else ""
            )
        )


def _geometries_on_population_grid(
    footprint: gpd.GeoDataFrame,
    population: DatasetReader,
    *,
    reprojecting: bool,
    antimeridian: AntimeridianMode,
    merge_rows: list[int] | None = None,
) -> list[BaseGeometry]:
    """Return the footprint shapes in the coordinate system of the population raster.

    Args:
        footprint: The footprint features, after checking.
        population: The open population raster.
        reprojecting: True when the coordinate systems differ and the caller
            allowed automatic conversion.
        antimeridian: How to handle polygon boundaries that cross the
            antimeridian.
        merge_rows: Row positions whose polygon parts should be merged into one
            shape after any splitting at the antimeridian. None for no rows.

    Returns:
        list[shapely.geometry.base.BaseGeometry]: One shape for each footprint
        feature, in the same order as the footprint rows.

    Examples:
        >>> import geopandas as gpd
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> footprint = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:3857")
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _geometries_on_population_grid(
        ...         footprint, raster, reprojecting=False, antimeridian="error"
        ...     )
    """
    geometries = list(footprint.geometry.to_numpy())
    if antimeridian == "error":
        reject_wrapped_geometries(geometries, footprint_crs=footprint.crs)
    else:
        footprint_crs = as_crs(footprint.crs, parameter="footprint")
        population_crs = as_crs(population.crs, parameter="population")
        target_bounds = (
            (population.bounds.left, population.bounds.right)
            if footprint_crs == population_crs and population_crs.is_geographic
            else None
        )
        merging = set(merge_rows or [])
        if not merging:
            geometries = split_wrapped_geometries(
                geometries,
                footprint_crs=footprint_crs,
                target_longitude_bounds=target_bounds,
            )
        else:
            # Parts of a collection are split one at a time, so overlapping or
            # neighbouring parts are never mistaken for one invalid shape.
            flat: list[BaseGeometry] = []
            owners: list[int] = []
            for position, geometry in enumerate(geometries):
                parts = (
                    list(geometry.geoms)
                    if position in merging
                    and isinstance(geometry, shapely.MultiPolygon)
                    else [geometry]
                )
                flat.extend(parts)
                owners.extend([position] * len(parts))
            split = split_wrapped_geometries(
                flat,
                footprint_crs=footprint_crs,
                target_longitude_bounds=target_bounds,
            )
            grouped: list[list[BaseGeometry]] = [[] for _ in range(len(footprint))]
            for owner, piece in zip(owners, split, strict=True):
                grouped[owner].append(piece)
            geometries = [
                PolygonParts.merge_split(pieces) if position in merging else pieces[0]
                for position, pieces in enumerate(grouped)
            ]
    if not reprojecting:
        return cast("list[BaseGeometry]", geometries)
    return transform_geometries(
        geometries,
        source_crs=footprint.crs,
        target_crs=population.crs,
        tolerance=boundary_tolerance(population),
    )
