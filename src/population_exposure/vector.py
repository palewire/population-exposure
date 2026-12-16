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
from population_exposure._errors import MissingPopulationDataError, PartialCoverageError
from population_exposure._geodesic import SurfaceCoverage
from population_exposure._polygons import PolygonParts
from population_exposure.raster import (
    covered_by_raster,
    data_is_complete,
    describe_overhang,
    format_percent,
    normalize_raster_source,
    open_raster,
    raster_footprint,
    validate_raster_grid,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

_ROW_ID = "__population_exposure_row__"
_POLYGON_TYPES = frozenset({"Polygon", "MultiPolygon"})
AntimeridianMode: TypeAlias = Literal["error", "split"]

COVERAGE_FRACTION_COLUMN = "population_coverage_fraction"
COVERAGE_COMPLETE_COLUMN = "population_coverage_complete"
DATA_FRACTION_COLUMN = "population_data_fraction"
DATA_COMPLETE_COLUMN = "population_data_complete"
_COVERAGE_COLUMNS = (COVERAGE_FRACTION_COLUMN, COVERAGE_COMPLETE_COLUMN)
_DATA_COLUMNS = (DATA_FRACTION_COLUMN, DATA_COMPLETE_COLUMN)

# The largest number just below 1. It stops a share that is not complete from
# rounding up to a complete-looking 1.0.
_JUST_BELOW_ONE = float(np.nextafter(1.0, 0.0))

_REPORTED_ROWS = 5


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
        validate_raster_grid(population_reader, name="population")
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
        if not allow_overlaps:
            _reject_overlaps(geometries)
        population_total = check.total(population_reader, resolved_population, seen)
        population_metadata = resolved_population.metadata_for(
            population_reader,
            total=population_total,
        )
        coverage = _coverage_fractions(geometries, population_reader)
        covered = coverage == 1.0
        _require_coverage(
            coverage,
            index=source.index,
            population=population_reader,
            geometries=geometries,
            allow_partial_coverage=allow_partial_coverage,
        )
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
        totals, valid_cells = _ordered_totals(
            summary,
            expected_rows=len(working),
            spatial_coverage=coverage,
        )
        data = _data_fractions(valid_cells, geometries, population_reader)
        _require_population_data(
            data,
            index=source.index,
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


def _coverage_fractions(
    geometries: list[BaseGeometry],
    population: DatasetReader,
) -> np.ndarray:
    """Return each feature's share of area inside the population raster.

    The share is measured on the flat map of the population raster, after any
    conversion between coordinate systems. So it matches the area the raster can
    actually supply. It is not a share of real surface area on the Earth.

    Args:
        geometries: Footprint shapes already in the population coordinate
            system.
        population: The open population raster.

    Returns:
        numpy.ndarray: One share between 0 and 1 for each feature, in the
        same order as the footprint rows.

    Examples:
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _coverage_fractions([box(0, 0, 1, 1)], raster)
        array([1.])
    """
    footprint = raster_footprint(population)
    values = np.asarray(geometries, dtype=object)
    areas = shapely.area(values)
    inside = shapely.area(shapely.intersection(values, footprint))
    fractions = np.divide(
        inside,
        areas,
        out=np.zeros(len(values), dtype=float),
        where=areas > 0,
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    # A shape within a tiny distance of the raster edge counts as fully
    # covered and reports exactly 1. Any other shape stays just below 1, so a
    # share of 1 always means complete.
    covered = covered_by_raster(values, population)
    return np.where(covered, 1.0, np.minimum(fractions, _JUST_BELOW_ONE))


def _require_coverage(
    coverage: np.ndarray,
    *,
    index: pd.Index,
    population: DatasetReader,
    geometries: list[BaseGeometry],
    allow_partial_coverage: bool,
) -> None:
    """Check that every feature sits inside the outer edge of the population raster.

    Coverage is measured against the outer edge of the raster. No-data cells
    inside that edge, such as ocean or empty land, still count as covered. So
    ordinary coastal polygons are not rejected.

    Args:
        coverage: Each feature's share of area inside the raster.
        index: The footprint index, used to name the affected features.
        population: The open population raster.
        geometries: Footprint shapes in the population coordinate system.
        allow_partial_coverage: True when the caller accepts partial results.

    Returns:
        None.

    Raises:
        PartialCoverageError: If a feature is partly or entirely outside the raster and
            partial coverage was not allowed. When partial coverage is allowed, a
            feature entirely outside the raster does not raise. It is reported with
            zero coverage and no population.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _require_coverage(
        ...         np.array([1.0]),
        ...         index=pd.Index([0]),
        ...         population=raster,
        ...         geometries=[box(0, 0, 1, 1)],
        ...         allow_partial_coverage=False,
        ...     )
    """
    outside = coverage <= 0.0
    if outside.any() and not allow_partial_coverage:
        count = int(outside.sum())
        noun = "feature" if count == 1 else "features"
        verb = "falls" if count == 1 else "fall"
        raise PartialCoverageError(
            f"{count} footprint {noun} {verb} entirely outside the population "
            f"raster: {_describe_rows(index, outside, coverage)}. "
            f"{_wrapping_note(population, geometries, outside)}"
            "Use a population raster that covers the footprint, fix the "
            "geometry, or allow partial coverage with "
            "pe.assign_population(footprint, population, "
            "allow_partial_coverage=True). That returns NaN population and "
            "zero coverage for those features."
        )
    if allow_partial_coverage:
        return
    partial = coverage < 1.0
    if not partial.any():
        return
    count = int(partial.sum())
    noun = "feature" if count == 1 else "features"
    verb = "reaches" if count == 1 else "reach"
    # With one feature, say how far it reaches past each side, so the message
    # explains why a share that looks like 100 percent is still refused.
    overhang = (
        describe_overhang(
            geometries[int(np.flatnonzero(partial)[0])].bounds, population
        )
        if count == 1
        else ""
    )
    raise PartialCoverageError(
        f"{count} footprint {noun} {verb} outside the population raster: "
        f"{_describe_rows(index, partial, coverage)}. By default, coverage "
        "must be complete, because otherwise the population returned would "
        "leave out everyone in the part of the feature that the raster does "
        f"not reach. {overhang}{_wrapping_note(population, geometries, partial)}"
        "Clip or fix the geometry so it fits inside the raster, or allow "
        "partial coverage with pe.assign_population(footprint, population, "
        "allow_partial_coverage=True). That returns the partial total plus "
        f"the {COVERAGE_FRACTION_COLUMN!r} and {COVERAGE_COMPLETE_COLUMN!r} "
        "columns."
    )


def _describe_rows(
    index: pd.Index,
    selected: np.ndarray,
    coverage: np.ndarray,
    *,
    measure: str = "covered",
) -> str:
    """Name the affected footprint rows and how much of each was covered.

    Args:
        index: The footprint index.
        selected: A True or False mask of the affected rows.
        coverage: Each feature's share of area inside the raster.
        measure: The word used to describe the share, such as
            ``"covered"``.

    Returns:
        str: A readable list of row labels and shares. It is shortened when many
        rows are affected.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> _describe_rows(
        ...     pd.Index(["a", "b"]),
        ...     np.array([False, True]),
        ...     np.array([1.0, 0.5]),
        ... )
        "'b' covered 50.0%"
    """
    positions = np.flatnonzero(selected)
    shown = positions[:_REPORTED_ROWS]
    described = ", ".join(
        f"{index[position]!r} {measure} {format_percent(coverage[position])}"
        for position in shown
    )
    remaining = len(positions) - len(shown)
    if remaining > 0:
        described = f"{described}, and {remaining} more"
    return described


def _wrapping_note(
    population: DatasetReader,
    geometries: list[BaseGeometry],
    selected: np.ndarray,
) -> str:
    """Explain longitude wrapping when shapes sit outside a longitude and latitude raster.

    Args:
        population: The open population raster.
        geometries: Footprint shapes in the population coordinate system.
        selected: A True or False mask of the affected rows.

    Returns:
        str: A sentence about longitude wrapping, or an empty string when the
        population raster does not use longitude and latitude, or when the
        affected shapes stay inside its range of longitude.

    Examples:
        >>> import numpy as np
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _wrapping_note(raster, [box(0, 0, 1, 1)], np.array([True]))
        ''
    """
    crs = population.crs
    if crs is None or not crs.is_geographic:  # pragma: no cover
        return ""
    left = population.bounds.left
    right = population.bounds.right
    for position in np.flatnonzero(selected):
        minimum, _, maximum, _ = geometries[position].bounds
        if minimum < left or maximum > right:
            return (
                "Some longitudes fall outside the "
                f"{left:g} to {right:g} range of the raster. Longitudes are never "
                "wrapped automatically, so shift them into that range or split "
                "the geometry at the antimeridian. "
            )
    return ""


def _reject_overlaps(geometries: list[BaseGeometry]) -> None:
    """Reject any two features that overlap and share some area.

    Args:
        geometries: Footprint shapes to check for overlaps.

    Raises:
        ValueError: If any two features overlap.

    Examples:
        >>> from shapely.geometry import box
        >>> _reject_overlaps([box(0, 0, 1, 1), box(1, 0, 2, 1)])
        >>> _reject_overlaps([box(0, 0, 2, 2), box(1, 1, 3, 3)])
        Traceback (most recent call last):
        ...
        ValueError: footprint vector contains overlapping polygons at row positions 0 and 1; pass allow_overlaps=True to calculate independent, non-additive feature totals.
    """
    values = np.asarray(geometries, dtype=object)
    pairs = shapely.STRtree(values).query(values, predicate="intersects")
    for left, right in zip(pairs[0], pairs[1], strict=True):
        if left >= right:
            continue
        intersection = shapely.intersection(values[left], values[right])
        if shapely.area(intersection) > 0:
            raise ValueError(
                "footprint vector contains overlapping polygons at row positions "
                f"{left} and {right}; pass allow_overlaps=True to calculate "
                "independent, non-additive feature totals."
            )


def _ordered_totals(
    summary: pd.DataFrame,
    *,
    expected_rows: int,
    spatial_coverage: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return population totals and counts of cells with values, in feature order.

    The numbers come from exactextract, the tool that adds up raster cells under
    each shape. A feature with no cells that have values gets ``NaN`` instead of
    zero. No-data means the source has nothing to say about that place, so it
    cannot stand in for a count of zero people.

    Args:
        summary: The exactextract output, with one row for each footprint
            feature.
        expected_rows: The number of footprint features asked for.
        spatial_coverage: The share of each feature inside the raster, already
            checked. A feature entirely outside the raster has a share of zero
            and gets ``NaN``.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: One population total (zero or more)
        for each feature, which is ``NaN`` where no cells with values were
        found, and the matching count of cells with values, counting whole
        and partial cells.

    Raises:
        RuntimeError: If exactextract returns a result that is incomplete or cannot be
            used.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> _ordered_totals(
        ...     pd.DataFrame(
        ...         {
        ...             _ROW_ID: [0],
        ...             "sum": [2.0],
        ...             "count": [1.0],
        ...         }
        ...     ),
        ...     expected_rows=1,
        ...     spatial_coverage=np.array([1.0]),
        ... )
        (array([2.]), array([1.]))
    """
    required = {_ROW_ID, "sum", "count"}
    if not required.issubset(summary.columns) or len(summary) != expected_rows:
        raise RuntimeError("Exactextract returned a result that does not look right.")
    if (
        spatial_coverage.shape != (expected_rows,)
        or not np.isfinite(spatial_coverage).all()
        or (spatial_coverage < 0).any()
    ):
        raise RuntimeError(
            "Coverage must be checked before population totals are worked out."
        )
    ordered = summary.sort_values(_ROW_ID, kind="stable")
    row_ids = ordered[_ROW_ID].to_numpy(dtype=np.int64)
    if not np.array_equal(row_ids, np.arange(expected_rows, dtype=np.int64)):
        raise RuntimeError("Exactextract did not return every feature exactly once.")
    valid_cell_count = ordered["count"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(valid_cell_count).all() or (valid_cell_count < 0).any():
        raise RuntimeError(
            "Exactextract returned a count of cells with values that is not valid."
        )
    totals = ordered["sum"].to_numpy(dtype=float, na_value=np.nan)
    no_valid_cells = valid_cell_count <= 0
    totals = np.where(no_valid_cells, np.nan, totals)
    if not np.isfinite(totals[~no_valid_cells]).all():
        raise RuntimeError(
            "Exactextract returned a population total that is not a real number."
        )
    if (totals[~no_valid_cells] < 0).any():
        raise RuntimeError("Exactextract returned a negative population total.")
    return totals, valid_cell_count


def _data_fractions(
    valid_cells: np.ndarray,
    geometries: list[BaseGeometry],
    population: DatasetReader,
) -> np.ndarray:
    """Return the share of each feature's area that has real population values.

    No-data cells and area outside the raster both count as having no data.
    The share is the area of source cells that have values, measured on the flat
    map of the population raster. So it can be compared directly with the
    coverage that the strict default checks, which is measured the same way. It
    is not real surface area on the Earth, unlike
    ``population_coverage_fraction``. On a raster in longitude and latitude, the
    two differ a lot away from the equator. It is also not a share of the
    population. Never use it to scale up or guess a partial total.

    Args:
        valid_cells: The count of cells with values for each feature, from exactextract,
            measured in whole and partial cells.
        geometries: Footprint shapes already in the population coordinate
            system.
        population: The open population raster.

    Returns:
        numpy.ndarray: One share between 0 and 1 for each feature, in the
        same order as the footprint rows. It is exactly 1 when every part of the
        feature has values.

    Examples:
        >>> import numpy as np
        >>> import rasterio
        >>> from shapely.geometry import box
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     _data_fractions(np.array([1.0]), [box(0, 0, 1, 1)], raster)
        array([1.])
    """
    cell_area = abs(population.transform.determinant)
    shapes = np.asarray(geometries, dtype=object)
    areas = shapely.area(shapes)
    supported = valid_cells * cell_area
    fractions = np.divide(
        supported,
        areas,
        out=np.zeros(len(areas), dtype=float),
        where=areas > 0,
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    # A gap is forgiven when it is a tiny distance at the raster edge, or a
    # rounding error far smaller than one cell. A feature with no cells that
    # have values is never complete, however small it is.
    complete = data_is_complete(valid_cells, shapes, population)
    # Report exactly 1 when complete, and just under 1 otherwise, so the share
    # and the "complete" flag can never disagree.
    return np.where(complete, 1.0, np.minimum(fractions, _JUST_BELOW_ONE))


def _require_population_data(
    data: np.ndarray,
    *,
    index: pd.Index,
    allow_missing_population_data: bool,
    outside: np.ndarray,
) -> None:
    """Check that the population raster has values under every feature.

    Args:
        data: The share of each feature's area that has real population
            values.
        index: The footprint index, used to name the affected features.
        allow_missing_population_data: True when the caller accepts ``NaN`` for features that
            have no population values.
        outside: True for each feature entirely outside the raster. These
            were already allowed by partial coverage, so they are not
            checked here.

    Returns:
        None.

    Raises:
        MissingPopulationDataError: If the raster has no values under a feature that sits
            inside it and missing data was not allowed.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> _require_population_data(
        ...     np.array([1.0]),
        ...     index=pd.Index([0]),
        ...     allow_missing_population_data=False,
        ...     outside=np.array([False]),
        ... )
    """
    if allow_missing_population_data:
        return
    missing = (data <= 0.0) & ~outside
    if not missing.any():
        return
    count = int(missing.sum())
    noun = "feature" if count == 1 else "features"
    verb = "has" if count == 1 else "have"
    raise MissingPopulationDataError(
        f"{count} footprint {noun} {verb} no population values anywhere the raster "
        f"covers {'it' if count == 1 else 'them'}: "
        f"{_describe_rows(index, missing, data, measure='has population data for')}. "
        "Every cell the raster has there is no-data. No-data means the "
        "population source has nothing to say about that place. It is not "
        "proof that nobody lives there, so it is not reported as zero. Use a "
        "population raster that has values there, or allow missing data with "
        "pe.assign_population(footprint, population, "
        "allow_missing_population_data=True). That returns NaN for those "
        f"features, along with the {DATA_FRACTION_COLUMN!r} and "
        f"{DATA_COMPLETE_COLUMN!r} columns."
    )
