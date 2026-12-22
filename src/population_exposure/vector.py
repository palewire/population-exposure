"""Add population to vector footprints.

A vector footprint is a set of shapes (polygons) drawn on a map, such as a flood
zone or a wildfire boundary.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import geopandas as gpd
import numpy as np
import shapely
from exactextract import exact_extract

from population_exposure._coverage import MAX_CELLS_IN_MEMORY, MaskedPopulationSource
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
    ROUNDING_STEPS,
    FeatureAudit,
    OverlapCheck,
)
from population_exposure.raster import (
    normalize_raster_source,
    open_raster,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

    import pandas as pd
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

    from population_exposure.grid import PopulationSource

_POLYGON_TYPES = frozenset({"Polygon", "MultiPolygon"})
# A neighbor's edge that stays within rounding reach of a shape's edge for more
# than this many reaches runs along it. A crossing stays that close for a few.
SHARED_RUN = 1000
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
        partial coverage is allowed. A ``ValueError`` is raised if the
        footprint shapes or the column names cannot be used.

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
    with _PreparedFootprints.open(
        footprint,
        population,
        population_column=population_column,
        antimeridian=antimeridian,
        allow_overlaps=allow_overlaps,
        allow_reprojection=allow_reprojection,
        allow_partial_coverage=allow_partial_coverage,
    ) as prepared:
        summary = cast(
            "pd.DataFrame",
            exact_extract(
                MaskedPopulationSource(prepared.reader),
                prepared.working_frame(),
                ["sum", "count"],
                include_cols=_ROW_ID,
                output="pandas",
                strategy="feature-sequential",
                max_cells_in_memory=MAX_CELLS_IN_MEMORY,
            ),
        )
        totals, valid_cells = FeatureAudit.ordered_totals(
            summary,
            expected_rows=len(prepared.geometries),
            spatial_coverage=prepared.coverage,
        )
        data = prepared.audit.data_fractions(valid_cells)
        prepared.audit.require_population_data(
            data,
            allow_missing_population_data=allow_missing_population_data,
            outside=prepared.outside,
        )
        surface_coverage = (
            prepared.surface_coverage() if allow_partial_coverage else None
        )
        details = prepared.assignment_details(
            allow_missing_population_data=allow_missing_population_data
        )

    result = prepared.source
    result[population_column] = totals
    result[DATA_FRACTION_COLUMN] = data
    result[DATA_COMPLETE_COLUMN] = data == 1.0
    if allow_partial_coverage:
        assert surface_coverage is not None
        result[COVERAGE_FRACTION_COLUMN] = surface_coverage
        result[COVERAGE_COMPLETE_COLUMN] = prepared.covered
    result.attrs = {
        **prepared.source.attrs,
        "population_assignment": details,
        "population_source": prepared.population_metadata,
    }
    return result


@dataclass(frozen=True, slots=True)
class _PreparedFootprints:
    """The checked footprint shapes, ready to be measured against the population.

    Every function that adds population to map shapes needs the same work
    before it can measure anything: check the shapes, open the population
    raster, check the coordinate systems, split shapes at the date line,
    convert them onto the population grid, look for overlaps, and check how
    much of each shape the raster covers. This class does that work in one
    place, so the functions that share it can never drift apart.

    Use ``open`` to make one. It holds an open population raster, so it is
    only usable inside the ``with`` block.

    Attributes:
        source: A copy of the footprint table, safe to add columns to.
        reader: The open population raster.
        geometries: One shape per footprint row, on the population grid.
        audit: The coverage and data checks for those shapes.
        reprojecting: True when the shapes were converted to the population
            raster's coordinate system.
        coverage: Each shape's share of area inside the raster, from 0 to 1.
        population_metadata: The details of the population source that go in
            the result's ``attrs``.
        allow_overlaps: The caller's choice, recorded in the result.
        allow_partial_coverage: The caller's choice, recorded in the result.
    """

    source: gpd.GeoDataFrame
    reader: DatasetReader
    geometries: list[BaseGeometry]
    audit: FeatureAudit
    reprojecting: bool
    coverage: np.ndarray
    population_metadata: Mapping[str, object]
    allow_overlaps: bool
    allow_partial_coverage: bool

    @classmethod
    @contextmanager
    def open(
        cls,
        footprint: gpd.GeoDataFrame,
        population: PopulationSource,
        *,
        population_column: str,
        antimeridian: AntimeridianMode,
        allow_overlaps: bool,
        allow_reprojection: bool,
        allow_partial_coverage: bool,
        raster_check: Callable[[DatasetReader], object] | None = None,
    ) -> Generator[Self]:
        """Check the footprint and the population, and keep the raster open.

        Args:
            footprint: A GeoDataFrame of polygons.
            population: A population-count raster path, a ``PopulationGrid``,
                or a catalog choice.
            population_column: Name of the population column to add.
            antimeridian: ``"error"`` or ``"split"``, as in
                ``assign_population``.
            allow_overlaps: True to allow polygons that overlap each other.
            allow_reprojection: True to convert the shapes to the population
                raster's coordinate system.
            allow_partial_coverage: True to allow shapes that reach outside the
                population raster.
            raster_check: An extra check of the open population raster, run
                right after the raster's own checks and before the shapes are
                compared with it. It should raise an error if the raster
                cannot be used. None for no extra check.

        Yields:
            _PreparedFootprints: The prepared shapes and the open raster.

        Raises:
            ValueError: If the shapes or column names cannot be used, or two
                shapes overlap when overlaps are not allowed.

        Examples:
            >>> import geopandas as gpd
            >>> from shapely.geometry import box
            >>> footprint = gpd.GeoDataFrame(
            ...     geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
            ... )
            >>> with _PreparedFootprints.open(  # doctest: +SKIP
            ...     footprint,
            ...     "population.tif",
            ...     population_column="population",
            ...     antimeridian="error",
            ...     allow_overlaps=False,
            ...     allow_reprojection=False,
            ...     allow_partial_coverage=False,
            ... ) as prepared:
            ...     prepared.coverage
            array([1.])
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
        with open_raster(
            population_source, parameter="population"
        ) as population_reader:
            RasterChecks(population_reader).validate_grid(name="population")
            if raster_check is not None:
                raster_check(population_reader)
            reprojecting = require_matching_crs(
                source.crs,
                population_reader.crs,
                footprint_kind="vector",
                allow_reprojection=allow_reprojection,
            )
            prepared = _FootprintShapes.prepare(
                source, population_reader, antimeridian=antimeridian
            )
            if not allow_overlaps:
                # Check the shapes as drawn first. It is quick, and it is exact.
                OverlapCheck(prepared).reject()
            shapes = _FootprintShapes.convert(
                prepared,
                source,
                population_reader,
                reprojecting=reprojecting,
                share_edges=not allow_overlaps,
            )
            geometries = shapes.on_grid
            if (antimeridian == "split" or reprojecting) and not shapely.is_valid(
                np.asarray(geometries, dtype=object)
            ).all():
                raise ValueError("The footprint vector contains invalid geometry.")
            audit = FeatureAudit(geometries, population_reader, source.index)
            if not allow_overlaps and reprojecting:
                # Check again on the grid. Shapes far apart as drawn can land on
                # the same place, such as longitudes 350 and -10. Only shapes
                # that touched as drawn may share a rounding sliver.
                audit.reject_overlaps(OverlapCheck.touching_pairs(prepared))
            population_total = check.total(population_reader, resolved_population, seen)
            population_metadata = resolved_population.metadata_for(
                population_reader,
                total=population_total,
            )
            coverage = audit.coverage_fractions()
            audit.require_coverage(
                coverage, allow_partial_coverage=allow_partial_coverage
            )
            yield cls(
                source=source,
                reader=population_reader,
                geometries=geometries,
                audit=audit,
                reprojecting=reprojecting,
                coverage=coverage,
                population_metadata=population_metadata,
                allow_overlaps=allow_overlaps,
                allow_partial_coverage=allow_partial_coverage,
            )

    @property
    def covered(self) -> np.ndarray:
        """Say which shapes sit wholly inside the population raster.

        Returns:
            numpy.ndarray: True for each shape whose coverage is exactly 1.

        Examples:
            >>> prepared = _PreparedFootprints.__new__(_PreparedFootprints)
            >>> object.__setattr__(prepared, "coverage", np.array([1.0, 0.5]))
            >>> prepared.covered
            array([ True, False])
        """
        return self.coverage == 1.0

    @property
    def outside(self) -> np.ndarray:
        """Say which shapes sit wholly outside the population raster.

        Returns:
            numpy.ndarray: True for each shape whose coverage is 0.

        Examples:
            >>> prepared = _PreparedFootprints.__new__(_PreparedFootprints)
            >>> object.__setattr__(prepared, "coverage", np.array([0.0, 0.5]))
            >>> prepared.outside
            array([ True, False])
        """
        return self.coverage <= 0.0

    def working_frame(self) -> gpd.GeoDataFrame:
        """Return the shapes as a table that exactextract can read.

        Returns:
            geopandas.GeoDataFrame: One row per shape, numbered from 0 in a
            hidden column, in the population raster's coordinate system.

        Examples:
            >>> prepared = _PreparedFootprints.__new__(_PreparedFootprints)
            >>> prepared.working_frame()  # doctest: +SKIP
        """
        return gpd.GeoDataFrame(
            {_ROW_ID: np.arange(len(self.geometries), dtype=np.int64)},
            geometry=self.geometries,
            crs=self.reader.crs,
        )

    def surface_coverage(self) -> np.ndarray:
        """Return each shape's approximate share of real surface area covered.

        Returns:
            numpy.ndarray: One share from 0 to 1 per shape.

        Examples:
            >>> prepared = _PreparedFootprints.__new__(_PreparedFootprints)
            >>> prepared.surface_coverage()  # doctest: +SKIP
            array([1.])
        """
        return SurfaceCoverage.fractions(
            self.geometries,
            self.reader,
            self.reader.crs,
            covered=self.covered,
            outside=self.outside,
        )

    def assignment_details(
        self, *, allow_missing_population_data: bool
    ) -> dict[str, Any]:
        """Describe how the population was assigned, for the result's ``attrs``.

        Args:
            allow_missing_population_data: The caller's choice.

        Returns:
            dict[str, Any]: The method, the population coordinate system and
            the caller's choices.

        Examples:
            >>> prepared = _PreparedFootprints.__new__(_PreparedFootprints)
            >>> prepared.assignment_details(  # doctest: +SKIP
            ...     allow_missing_population_data=False
            ... )["method"]
            'exactextract_sum'
        """
        return {
            "method": "exactextract_sum",
            "population_crs": self.reader.crs.to_string(),
            "population_band": 1,
            "overlaps_allowed": self.allow_overlaps,
            "reprojected": self.reprojecting,
            "partial_coverage_allowed": self.allow_partial_coverage,
            "missing_population_data_allowed": allow_missing_population_data,
        }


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
            "The footprint vector must contain only Polygon or MultiPolygon "
            f"geometry. Found {found}. Lines and points have no area, so they "
            "can be dropped. To keep only the polygon parts, explode the shapes, "
            "keep the Polygon and MultiPolygon rows, then dissolve by your id "
            "column: parts = footprint.explode(index_parts=False); "
            "parts = parts[parts.geom_type.isin(['Polygon', 'MultiPolygon'])]; "
            "parts.dissolve(by='your_id').reset_index()."
        )


@dataclass(frozen=True, slots=True)
class _FootprintShapes:
    """The footprint shapes before and after moving them onto the population grid.

    Attributes:
        prepared: One shape per feature in the footprint's own coordinate system,
            after any split at the antimeridian.
        on_grid: The same shapes in the coordinate system of the population raster.
            They are the prepared shapes themselves when no conversion is needed.
    """

    prepared: list[BaseGeometry]
    on_grid: list[BaseGeometry]

    @staticmethod
    def prepare(
        footprint: gpd.GeoDataFrame,
        population: DatasetReader,
        *,
        antimeridian: AntimeridianMode,
    ) -> list[BaseGeometry]:
        """Return the footprint shapes as drawn, after any split at the antimeridian.

        Args:
            footprint: The footprint features, after checking.
            population: The open population raster.
            antimeridian: How to handle polygon boundaries that cross the
                antimeridian.

        Returns:
            list[BaseGeometry]: One shape per footprint feature, in the same order
            as the footprint rows, in the footprint's coordinate system.

        Examples:
            >>> import geopandas as gpd
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> footprint = gpd.GeoDataFrame(
            ...     geometry=[box(0, 0, 1, 1)], crs="EPSG:3857"
            ... )
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     _FootprintShapes.prepare(footprint, raster, antimeridian="error")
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
        return list(geometries)

    @classmethod
    def convert(
        cls,
        prepared: list[BaseGeometry],
        footprint: gpd.GeoDataFrame,
        population: DatasetReader,
        *,
        reprojecting: bool,
        share_edges: bool = True,
    ) -> Self:
        """Move the prepared shapes onto the population grid.

        Before converting, each shape takes the corners of neighbors whose edge
        runs along its own, so two neighbors have the same points along the
        edge they share. Points are then added and moved the same way on both
        sides, and the converted neighbors still meet without a gap or overlap.
        When overlaps are allowed, each shape is converted on its own instead,
        so no feature's result depends on another's.

        Args:
            prepared: The shapes as drawn, from ``prepare``.
            footprint: The footprint features, for their coordinate system.
            population: The open population raster.
            reprojecting: True when the coordinate systems differ and the caller
                allowed automatic conversion.
            share_edges: True to give neighbors the same points along their
                shared edges first. Pass False when overlaps are allowed.

        Returns:
            _FootprintShapes: The prepared and converted shapes, one of each per
            footprint feature, in the same order as the footprint rows.

        Examples:
            >>> import geopandas as gpd
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> footprint = gpd.GeoDataFrame(
            ...     geometry=[box(0, 0, 1, 1)], crs="EPSG:3857"
            ... )
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     _FootprintShapes.convert(
            ...         [box(0, 0, 1, 1)], footprint, raster, reprojecting=False
            ...     ).on_grid
        """
        if not reprojecting:
            return cls(prepared, prepared)
        converted = transform_geometries(
            _share_edge_points(prepared) if share_edges else prepared,
            source_crs=footprint.crs,
            target_crs=population.crs,
            tolerance=boundary_tolerance(population),
            max_segment_length=cell_size(population),
        )
        return cls(prepared, list(converted))


def _share_edge_points(shapes: list[BaseGeometry]) -> list[BaseGeometry]:
    """Give each shape the corners of its neighbors along an edge they share.

    Two neighbors often draw their shared edge with different points, such as a
    county line traced in more detail on one side. Adding each neighbor's
    corners along that edge makes both sides identical. Only a stretch of edge
    the two shapes run along together counts, so a neighbor that merely crosses
    or touches a shape at a point changes nothing. A shape whose result is not
    valid keeps its own points.

    Args:
        shapes: One shape per feature.

    Returns:
        list[BaseGeometry]: The shapes with the added points, in the same order.

    Examples:
        >>> from shapely.geometry import Polygon, box
        >>> south = box(0, 0, 2, 1)
        >>> north = Polygon([(0, 1), (1, 1), (2, 1), (2, 2), (0, 2)])
        >>> len(_share_edge_points([south, north])[0].exterior.coords)
        6
        >>> crossing = Polygon([(0.5, 1), (1, 0.5), (1, 1.5)])
        >>> len(_share_edge_points([south, crossing])[0].exterior.coords)
        5
    """
    values = np.asarray(shapes, dtype=object)
    pairs = shapely.STRtree(values).query(values, predicate="intersects")
    result = list(shapes)
    for row in range(len(shapes)):
        others = pairs[1][(pairs[0] == row) & (pairs[1] != row)]
        if not len(others):
            continue
        shape = shapes[row]
        reach = _snap_reach(shape)
        corners = _shared_edge_corners(shape, values[others], reach)
        if not len(corners):
            continue
        snapped = shapely.snap(shape, shapely.multipoints(corners), reach)
        if shapely.is_valid(snapped) and not shapely.is_empty(snapped):
            result[row] = snapped
    return result


def _snap_reach(shape: BaseGeometry) -> float:
    """Return how close a neighbor's corner must be to count as on an edge.

    Args:
        shape: The shape that would receive the corners.

    Returns:
        float: ``ROUNDING_STEPS`` of the size of the shape's coordinates.

    Examples:
        >>> from shapely.geometry import box
        >>> _snap_reach(box(0, 0, 1e6, 1)) == float(ROUNDING_STEPS * 1e6)
        True
    """
    west, south, east, north = shape.bounds
    return float(
        ROUNDING_STEPS * max(abs(west), abs(south), abs(east), abs(north), 1.0)
    )


def _shared_edge_corners(
    shape: BaseGeometry, neighbors: np.ndarray, reach: float
) -> np.ndarray:
    """Return the neighbors' corners that sit on an edge they share with a shape.

    A stretch of a neighbor's edge counts as shared when it stays within
    ``reach`` of the shape's edge for more than ``SHARED_RUN`` reaches. A
    crossing or a touch at one point stays that close for only a few.

    Args:
        shape: The shape that would receive the corners.
        neighbors: The shapes that touch it.
        reach: How close to the shape's edge a corner must be.

    Returns:
        np.ndarray: An array of x, y rows, empty when nothing is shared.

    Examples:
        >>> from shapely.geometry import Polygon, box
        >>> north = Polygon([(0, 1), (1, 1), (2, 1), (2, 2), (0, 2)])
        >>> _shared_edge_corners(box(0, 0, 2, 1), np.array([north]), 1e-12)
        array([[0., 1.],
               [1., 1.],
               [2., 1.]])
    """
    edge = shapely.boundary(shape)
    near_edge = shapely.buffer(edge, reach)
    runs = shapely.get_parts(
        shapely.line_merge(shapely.intersection(shapely.boundary(neighbors), near_edge))
    )
    runs = runs[shapely.length(runs) > SHARED_RUN * reach]
    if not len(runs):
        return np.empty((0, 2))
    corners = shapely.get_coordinates(neighbors)
    on_run = shapely.dwithin(
        shapely.points(corners), shapely.union_all(runs), reach
    ) & shapely.dwithin(shapely.points(corners), edge, reach)
    return np.unique(corners[on_run], axis=0)
