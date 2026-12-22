"""Measure the real surface area of polygons on the Earth."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import shapely
from pyproj import CRS, Geod

from population_exposure._coverage import _JUST_BELOW_ONE, RasterCoverage
from population_exposure._crs import as_crs, transform_geometries

if TYPE_CHECKING:
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

_WGS84_GEOD = Geod(ellps="WGS84")
_MAX_GEODESIC_SEGMENT_DEGREES = 0.1
_WGS84_ECCENTRICITY = math.sqrt(1 - (_WGS84_GEOD.b / _WGS84_GEOD.a) ** 2)
_WGS84_HALF_SURFACE_AREA = (
    math.pi
    * _WGS84_GEOD.a**2
    * (
        1
        + (1 - _WGS84_ECCENTRICITY**2)
        * math.atanh(_WGS84_ECCENTRICITY)
        / _WGS84_ECCENTRICITY
    )
)
_HALF_SURFACE_TOLERANCE = 1e-12
_SURFACE_AREA_CRS = CRS.from_epsg(4326)
_SURFACE_AREA_TOLERANCE = 1e-7


@dataclass(frozen=True, slots=True)
class GeodesicMeasurer:
    """Measure polygon areas on the WGS84 ellipsoid, a standard model of the Earth.

    Attributes:
        max_added_points: A cap on the extra points added while cutting long
            edges in longitude and latitude into short pieces. These points
            are used for the calculation only.

    Examples:
        >>> GeodesicMeasurer().max_added_points
        100000
    """

    max_added_points: int = 100_000

    @staticmethod
    def polygonal_geometry(geometry: BaseGeometry) -> BaseGeometry:
        """Return the polygon parts of the overlap between two shapes.

        Args:
            geometry: A shape made by overlapping two shapes.

        Returns:
            A polygon or multipolygon.

        Raises:
            RuntimeError: If the overlap has no polygon area.

        Examples:
            >>> from shapely.geometry import box
            >>> GeodesicMeasurer.polygonal_geometry(box(0, 0, 1, 1)).geom_type
            'Polygon'
        """
        if isinstance(geometry, (shapely.Polygon, shapely.MultiPolygon)):
            return geometry
        if geometry.is_empty:
            raise RuntimeError("The overlap with the population footprint has no area.")
        parts = [
            part
            for part in shapely.get_parts(geometry)
            if isinstance(part, (shapely.Polygon, shapely.MultiPolygon))
        ]
        if not parts:
            raise RuntimeError(
                "The overlap with the population footprint has no polygon area."
            )
        polygonal = shapely.union_all(parts)
        if not isinstance(polygonal, (shapely.Polygon, shapely.MultiPolygon)):
            raise RuntimeError(
                "The overlap with the population footprint has no polygon area."
            )
        return polygonal

    def area(self, geometry: BaseGeometry) -> float:
        """Return the real surface area of a polygon or multipolygon on the Earth.

        Helpers raise ``RuntimeError`` if the input shape has no polygon area.
        They raise ``ValueError`` if a polygon covers half or more of the Earth
        (which cannot be measured without ambiguity), if the measured area is
        zero, negative or not a real number, if the polygon is empty, if an
        outline has coordinates that are not real numbers, or if too many extra
        points are needed to cut long edges into short pieces.

        Args:
            geometry: Polygon or multipolygon in WGS84 longitude and latitude.

        Returns:
            The area, greater than zero, in square meters.

        Examples:
            >>> from shapely.geometry import box
            >>> GeodesicMeasurer().area(box(0, 0, 1, 1)) > 0
            True
        """
        normalized = shapely.orient_polygons(self.polygonal_geometry(geometry))
        densified = self.densify(normalized)
        polygons = (
            densified.geoms
            if isinstance(densified, shapely.MultiPolygon)
            else (densified,)
        )
        return float(sum(self._polygon_area(polygon) for polygon in polygons))

    @staticmethod
    def _polygon_area(polygon: shapely.Polygon) -> float:
        """Measure one polygon, and refuse areas that cannot be trusted.

        Args:
            polygon: A polygon in WGS84 longitude and latitude.

        Returns:
            The area, greater than zero, in square meters.

        Raises:
            ValueError: If the area is not a real number, covers half or more
                of the Earth, or is zero or less.

        Examples:
            >>> from shapely.geometry import box
            >>> GeodesicMeasurer._polygon_area(box(0, 0, 1, 1)) > 0
            True
        """
        area, _ = _WGS84_GEOD.geometry_area_perimeter(polygon)
        if not np.isfinite(area):
            raise ValueError(
                "Population coverage cannot be measured because a polygon "
                "part has an area that is not a real number."
            )
        if abs(area) >= _WGS84_HALF_SURFACE_AREA * (1 - _HALF_SURFACE_TOLERANCE):
            raise ValueError(
                "Population coverage cannot be measured for a polygon that "
                "covers half or more of the Earth. Split it into smaller "
                "polygons before assigning population."
            )
        if area <= 0:
            raise ValueError(
                "Population coverage cannot be measured because a polygon "
                "part has an area of zero or less."
            )
        return float(area)

    def densify(self, geometry: BaseGeometry) -> BaseGeometry:
        """Cut edges in longitude and latitude into short pieces before measuring area.

        The edges of the input are straight lines on a longitude and latitude
        map. But ``Geod.geometry_area_perimeter`` follows the shortest path
        over the Earth's surface between neighboring points. Cutting every edge
        into pieces of at most 0.1 degree keeps the difference below 1e-6 as a
        share of the area, for areas shaped like bands of latitude. It also
        limits an outline shaped like a rectangle around the whole world to
        10,801 points.

        Args:
            geometry: Polygon or multipolygon in WGS84 longitude and latitude.

        Returns:
            The shape, with its edges cut into short straight pieces.

        Raises:
            ValueError: If the shape or an outline is empty, has coordinates
                that are not real numbers, or would need more extra points than
                ``max_added_points``.
            RuntimeError: If cutting the edges does not produce a polygon
                shape.

        Examples:
            >>> from shapely.geometry import box
            >>> len(GeodesicMeasurer().densify(box(0, 0, 1, 1)).exterior.coords)
            41
        """
        if geometry.is_empty:
            raise ValueError(
                "Population coverage cannot be measured for an empty WGS84 polygon."
            )
        polygons = (
            geometry.geoms
            if isinstance(geometry, shapely.MultiPolygon)
            else (geometry,)
        )
        added_vertices = sum(
            self.added_ring_points(ring)
            for polygon in polygons
            for ring in (polygon.exterior, *polygon.interiors)
        )
        if added_vertices > self.max_added_points:
            raise ValueError(
                "Population coverage cannot be measured, because cutting the long "
                f"edges into short pieces would add {added_vertices:,} points. "
                f"The most allowed is {self.max_added_points:,}. Simplify "
                "unusually long edges, or split the footprint into smaller polygons."
            )
        densified = shapely.segmentize(geometry, _MAX_GEODESIC_SEGMENT_DEGREES)
        if not isinstance(densified, (shapely.Polygon, shapely.MultiPolygon)):
            raise RuntimeError(
                "Cutting the boundary into short pieces did not produce a polygon "
                "shape."
            )
        return densified

    def ring_point_count(self, ring: shapely.LinearRing) -> int:
        """Return the number of points in one outline after cutting its edges short.

        A helper raises ``ValueError`` if the outline is empty or has
        coordinates that are not real numbers.

        Args:
            ring: A closed outline in WGS84 longitude and latitude.

        Returns:
            The number of points Shapely will produce after cutting edges to at
            most 0.1 degree.

        Examples:
            >>> from shapely.geometry import box
            >>> GeodesicMeasurer().ring_point_count(box(0, 0, 1, 1).exterior)
            41
        """
        return int(self._segment_counts(ring).sum()) + 1

    def added_ring_points(self, ring: shapely.LinearRing) -> int:
        """Return how many points cutting the edges of one outline would add.

        A helper raises ``ValueError`` if the outline is empty or has
        coordinates that are not real numbers.

        Args:
            ring: A closed outline in WGS84 longitude and latitude.

        Returns:
            The number of extra points in the outline after Shapely cuts its
            edges.

        Examples:
            >>> from shapely.geometry import box
            >>> GeodesicMeasurer().added_ring_points(box(0, 0, 1, 1).exterior)
            36
        """
        return int(np.maximum(self._segment_counts(ring) - 1, 0).sum())

    @staticmethod
    def _segment_counts(ring: shapely.LinearRing) -> np.ndarray:
        """Return how many pieces each edge of one outline needs to be cut into.

        Args:
            ring: A closed outline in WGS84 longitude and latitude.

        Returns:
            The number of pieces of at most 0.1 degree for each edge.

        Raises:
            ValueError: If the outline is empty or has coordinates that are not
                real numbers.

        Examples:
            >>> from shapely.geometry import box
            >>> float(GeodesicMeasurer._segment_counts(box(0, 0, 1, 1).exterior).sum())
            40.0
        """
        coordinates = np.asarray(ring.coords, dtype=float)
        if coordinates.ndim != 2 or len(coordinates) < 2:
            raise ValueError(
                "Population coverage cannot be measured for an empty WGS84 outline."
            )
        coordinates = coordinates[:, :2]
        if not np.isfinite(coordinates).all():
            raise ValueError(
                "Population coverage cannot be measured for WGS84 coordinates that "
                "are not real numbers."
            )
        differences = np.diff(coordinates, axis=0)
        lengths = np.hypot(differences[:, 0], differences[:, 1])
        return np.ceil(lengths / _MAX_GEODESIC_SEGMENT_DEGREES)


class SurfaceCoverage:
    """Estimate how much of each feature's real surface area a raster covers.

    Examples:
        >>> from shapely.geometry import box
        >>> SurfaceCoverage.geographic_geometries([box(0, 0, 1, 1)], "EPSG:4326")[
        ...     0
        ... ].geom_type
        'Polygon'
    """

    @staticmethod
    def fractions(
        geometries: list[BaseGeometry],
        population: DatasetReader,
        population_crs: object,
        *,
        covered: np.ndarray,
        outside: np.ndarray,
        inside: BaseGeometry | None = None,
    ) -> np.ndarray:
        """Return the approximate share of each feature's real surface area that is covered.

        The strict coverage rule works on the flat map of the population grid. This
        separate calculation reports the share of real surface area on the Earth,
        which does not depend on the map system. It does not change the strict rule.
        Only partly covered features need a surface area calculation. Fully covered
        features report exactly 1, and features outside the raster report 0.

        Helper functions measure the area, so this function can raise
        ``RuntimeError`` if the part of a feature that overlaps the population
        raster has no polygon area. It can also raise ``ValueError`` if a polygon
        covers half or more of the Earth, which the area measuring routine cannot
        measure without ambiguity. It raises ``ValueError`` as well if the measured
        area is zero, negative or not a real number, if the polygon is empty, if an
        outline has coordinates that are not real numbers, or if more than 100,000
        extra points are needed to cut long edges into short pieces.

        Args:
            geometries: Footprint shapes in the coordinate system of the
                population raster.
            population: The open population raster.
            population_crs: The coordinate system of the population raster.
            covered: True for each feature that the strict rule counts as fully
                inside the population raster.
            outside: True for each feature entirely outside the population
                raster. These get a share of exactly 0.
            inside: An area, such as a grid, that also limits what counts as
                covered, in the population raster's coordinate system. None to
                count all of the raster.

        Returns:
            numpy.ndarray: One share between 0 and 1 for each feature, measured on
            the WGS84 ellipsoid (a standard model of the shape of the Earth). It is
            exactly 1 for a covered feature and less than 1 for any other.

        Examples:
            >>> import numpy as np
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     SurfaceCoverage.fractions(
            ...         [box(0, 0, 1, 1)],
            ...         raster,
            ...         raster.crs,
            ...         covered=np.array([True]),
            ...         outside=np.array([False]),
            ...     )
            array([1.])
        """
        fractions = covered.astype(float)
        measured = np.flatnonzero(~covered & ~outside)
        if not measured.size:
            return fractions

        measurer = GeodesicMeasurer()
        footprint = RasterCoverage(population).outline()
        if inside is not None:
            footprint = footprint.intersection(inside)
        partial = [geometries[position] for position in measured]
        covered_geometries = [
            GeodesicMeasurer.polygonal_geometry(geometry.intersection(footprint))
            for geometry in partial
        ]
        geographic_geometries = SurfaceCoverage.geographic_geometries(
            partial, population_crs
        )
        geographic_covered = SurfaceCoverage.geographic_geometries(
            covered_geometries, population_crs
        )
        full_areas = np.asarray(
            [measurer.area(geometry) for geometry in geographic_geometries],
            dtype=float,
        )
        covered_areas = np.asarray(
            [measurer.area(geometry) for geometry in geographic_covered],
            dtype=float,
        )
        # The surface measurement can round up to 1, which is reserved for features
        # the strict rule counted as covered.
        fractions[measured] = np.clip(covered_areas / full_areas, 0.0, _JUST_BELOW_ONE)
        return fractions

    @staticmethod
    def geographic_geometries(
        geometries: list[BaseGeometry],
        source_crs: object,
    ) -> list[BaseGeometry]:
        """Return polygon shapes in WGS84 longitude and latitude.

        WGS84 is the standard longitude and latitude system used by GPS.

        Args:
            geometries: Polygon or multipolygon shapes in ``source_crs``.
            source_crs: The coordinate system of the shapes.

        Returns:
            list[shapely.geometry.base.BaseGeometry]: The input shapes in WGS84
            longitude and latitude.

        Examples:
            >>> from shapely.geometry import box
            >>> SurfaceCoverage.geographic_geometries([box(0, 0, 1, 1)], "EPSG:4326")[
            ...     0
            ... ].geom_type
            'Polygon'
        """
        if as_crs(source_crs, parameter="population") == _SURFACE_AREA_CRS:
            return geometries
        return transform_geometries(
            geometries,
            source_crs=source_crs,
            target_crs=_SURFACE_AREA_CRS,
            tolerance=_SURFACE_AREA_TOLERANCE,
        )
