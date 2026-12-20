"""Add population to vector footprints.

A vector footprint is a set of shapes (polygons) drawn on a map, such as a flood
zone or a wildfire boundary.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from exactextract import exact_extract

from population_exposure._coverage import MAX_CELLS_IN_MEMORY
from population_exposure._crs import (
    as_crs,
    boundary_tolerance,
    cell_size,
    reject_wrapped_geometries,
    require_matching_crs,
    split_wrapped_geometries,
    transform_geometries,
)
from population_exposure._geodesic import SurfaceCoverage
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
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

_POLYGON_TYPES = frozenset({"Polygon", "MultiPolygon"})
type AntimeridianMode = Literal["error", "split"]

_COVERAGE_COLUMNS = (COVERAGE_FRACTION_COLUMN, COVERAGE_COMPLETE_COLUMN)
_DATA_COLUMNS = (DATA_FRACTION_COLUMN, DATA_COMPLETE_COLUMN)

# The largest number just below 1. It stops a share that is not complete from
# rounding up to a complete-looking 1.0.
_JUST_BELOW_ONE = float(np.nextafter(1.0, 0.0))


def assign_vector_population(
    footprint: gpd.GeoDataFrame,
    population: PopulationSource,
    *,
    population_column: str,
    antimeridian: AntimeridianMode,
    allow_overlaps: bool,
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
        footprint: A GeoDataFrame of polygons.
        population: A population-count raster path, an open Rasterio reader, or
            a catalog choice.
        population_column: Name of the population column to add.
        antimeridian: ``"error"`` to reject boundaries that cross the
            antimeridian (the line where longitude jumps between 180 and -180)
            without being split, or ``"split"`` to fix them for the
            calculation.
        allow_overlaps: True to allow polygons that overlap each other.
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
        ...     allow_reprojection=False,
        ...     allow_partial_coverage=False,
        ...     allow_missing_population_data=False,
        ... )
    """
    source = cast("gpd.GeoDataFrame", footprint.copy(deep=True))
    _validate_vector(
        source,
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
            source,
            population_reader,
            reprojecting=reprojecting,
            antimeridian=antimeridian,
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
        cell = cell_size(population_reader)
        measured = _on_fine_grid(geometries, cell)
        summary = _measure(population_reader, measured, np.arange(len(geometries)))
        summary, measured = _remeasure_rounding_slivers(
            population_reader,
            summary,
            measured,
            geometries,
            sliver_cells_per_length=_fine_grid_step(cell)
            / abs(population_reader.transform.determinant),
        )
        totals, valid_cells = FeatureAudit.ordered_totals(
            summary,
            expected_rows=len(geometries),
            spatial_coverage=coverage,
        )
        # The count of cells with data came from the measured shapes, so the
        # share with data is worked out from their area too.
        data = audit.data_fractions(valid_cells, measured)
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
        },
        "population_source": population_metadata,
    }
    return result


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
                " Split each GeometryCollection into polygons and merge them "
                "first, for example with GeoDataFrame.explode and dissolve."
                if "GeometryCollection" in found
                else ""
            )
        )


def _measure(
    population: DatasetReader, shapes: list[BaseGeometry], row_ids: np.ndarray
) -> pd.DataFrame:
    """Add up the population and the cells with data under each shape.

    Args:
        population: The open population raster.
        shapes: The shapes to measure, in the raster's coordinate system.
        row_ids: The footprint row each shape belongs to.

    Returns:
        pandas.DataFrame: exactextract's ``sum`` and ``count`` for each shape,
        with its footprint row in the ``_ROW_ID`` column.

    Examples:
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _measure(raster, [box(0, 0, 1, 1)], np.array([0]))["sum"].tolist()
        [1.0]
    """
    working = gpd.GeoDataFrame(
        {_ROW_ID: row_ids.astype(np.int64)},
        geometry=shapes,
        crs=population.crs,
    )
    return cast(
        "pd.DataFrame",
        exact_extract(
            population,
            working,
            ["sum", "count"],
            include_cols=_ROW_ID,
            output="pandas",
            strategy="feature-sequential",
            max_cells_in_memory=MAX_CELLS_IN_MEMORY,
        ),
    )


def _remeasure_rounding_slivers(
    population: DatasetReader,
    summary: pd.DataFrame,
    measured: list[BaseGeometry],
    originals: list[BaseGeometry],
    *,
    sliver_cells_per_length: float,
) -> tuple[pd.DataFrame, list[BaseGeometry]]:
    """Measure again, as drawn, shapes whose data could be only a rounding sliver.

    Rounding moves each edge of a shape by less than one grid step, so it can
    add or remove at most a sliver that wide along the outline. Two things can
    go wrong at that scale. A shape that only just reached a cell with data
    can lose it and look as if it had no data. A shape that covers only
    no-data cells, with an edge on a cell edge that is not on the grid, can
    gain a sliver of the next cell and look as if it had a little data. A
    rounded shape whose cells with data add up to no more than that sliver
    is measured again as drawn.

    Args:
        population: The open population raster.
        summary: exactextract's results for the rounded shapes.
        measured: The rounded shapes, in footprint order.
        originals: The shapes as drawn, in footprint order.
        sliver_cells_per_length: How many cells of area a sliver one grid
            step wide covers, for each unit of outline length.

    Returns:
        tuple[pandas.DataFrame, list[shapely.geometry.base.BaseGeometry]]: The
        results with those shapes replaced, and the shapes each result was
        measured from.

    Examples:
        >>> import pandas as pd
        >>> from shapely.geometry import box
        >>> shapes = [box(0, 0, 1, 1)]
        >>> table = pd.DataFrame({_ROW_ID: [0], "sum": [1.0], "count": [1.0]})
        >>> _remeasure_rounding_slivers(
        ...     None, table, shapes, shapes, sliver_cells_per_length=1e-6
        ... )[0] is table
        True
    """
    counts = summary.set_index(_ROW_ID)["count"].reindex(range(len(measured)))
    count = np.nan_to_num(counts.to_numpy(dtype=float, na_value=np.nan))
    sliver = shapely.length(np.asarray(originals, dtype=object))
    within_sliver = count <= sliver * sliver_cells_per_length
    changed = ~shapely.equals_exact(
        np.asarray(measured, dtype=object), np.asarray(originals, dtype=object), 0.0
    )
    retry = np.flatnonzero(within_sliver & changed)
    if retry.size == 0:
        return summary, measured
    again = _measure(population, [originals[i] for i in retry], retry)
    kept = cast("pd.DataFrame", summary.loc[~summary[_ROW_ID].isin(retry)])
    shapes = list(measured)
    for i in retry:
        shapes[i] = originals[i]
    return pd.concat([kept, again], ignore_index=True), shapes


def _fine_grid_step(cell: float) -> float:
    """Return the grid step shapes are rounded to before they are measured.

    Args:
        cell: The shorter side of one population cell.

    Returns:
        float: The power of ten at or below a millionth of ``cell``.

    Examples:
        >>> _fine_grid_step(1 / 120)
        1e-09
        >>> _fine_grid_step(1.0)
        1e-06
    """
    return 10.0 ** math.floor(math.log10(cell * _FINE_GRID_SHARE))


# How much finer than one population cell the measuring grid is. Shapes are
# rounded to the power of ten at or below this share of a cell before they are
# measured. For LandScan's 30-arc-second cells that is 1e-9 degrees, about a
# tenth of a millimeter.
_FINE_GRID_SHARE = 1e-6


def _on_fine_grid(geometries: list[BaseGeometry], cell: float) -> list[BaseGeometry]:
    """Round shapes to a grid far finer than a population cell, for measuring.

    exactextract can mark whole cells inside a shape as uncovered when a corner
    of the outline sits on another of its sides, off by only floating-point
    noise. Shapes merged from others often have such corners. Rounding the
    coordinates with GEOS joins that corner onto the side, so the measure comes
    out right. See https://github.com/isciences/exactextract/issues/200.

    A shape moves by at most half a grid step, so the area changes by a
    negligible amount. A shape that rounds away to nothing, because it is far
    smaller than the grid, keeps its original outline.

    Args:
        geometries: The footprint shapes, in the population raster's units.
        cell: The shorter side of one population cell, in the same units.

    Returns:
        list[shapely.geometry.base.BaseGeometry]: The rounded shapes, in the
        same order.

    Examples:
        >>> from shapely.geometry import box
        >>> rounded = _on_fine_grid([box(0.1 + 1e-12, 0, 1, 1)], 1 / 120)
        >>> rounded[0].bounds
        (0.1, 0.0, 1.0, 1.0)
        >>> tiny = box(0, 0, 1e-12, 1e-12)
        >>> _on_fine_grid([tiny], 1 / 120)[0] is tiny
        True
    """
    grid = _fine_grid_step(cell)
    rounded = shapely.set_precision(np.asarray(geometries, dtype=object), grid)
    keep = shapely.is_empty(rounded) & ~shapely.is_empty(
        np.asarray(geometries, dtype=object)
    )
    return [
        original if kept else shape
        for original, shape, kept in zip(geometries, rounded, keep, strict=True)
    ]


def _geometries_on_population_grid(
    footprint: gpd.GeoDataFrame,
    population: DatasetReader,
    *,
    reprojecting: bool,
    antimeridian: AntimeridianMode,
) -> list[BaseGeometry]:
    """Return the footprint shapes in the coordinate system of the population raster.

    Args:
        footprint: The footprint features, after checking.
        population: The open population raster.
        reprojecting: True when the coordinate systems differ and the caller
            allowed automatic conversion.
        antimeridian: How to handle polygon boundaries that cross the
            antimeridian.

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
        geometries = split_wrapped_geometries(
            geometries,
            footprint_crs=footprint_crs,
            target_longitude_bounds=target_bounds,
        )
    if not reprojecting:
        return cast("list[BaseGeometry]", geometries)
    return transform_geometries(
        geometries,
        source_crs=footprint.crs,
        target_crs=population.crs,
        tolerance=boundary_tolerance(population),
        max_segment_length=cell_size(population),
    )
