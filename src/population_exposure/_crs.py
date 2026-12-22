"""Coordinate system checks and shape conversion for all footprint types.

A coordinate system (also called a CRS) is the map system that gives
coordinates their meaning. By default, footprint and population data must use the
same one. This module checks that rule, writes the error that explains it, and
carefully converts shapes to another coordinate system when the caller allows
it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import shapely
from pyproj import CRS, Transformer
from shapely.affinity import translate

from population_exposure._errors import CrsMismatchError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

FootprintKind = Literal["vector", "raster"]

_MAX_REFINEMENTS = 16
_CELL_FRACTION = 0.1

_MANUAL_GUIDANCE: dict[FootprintKind, str] = {
    "vector": (
        "Convert the footprint yourself with "
        'footprint.to_crs("{population}") before assigning population'
    ),
    "raster": (
        "Convert one raster to the other's coordinate system yourself with "
        "rasterio.warp.reproject or gdalwarp before assigning population"
    ),
}
_AUTOMATIC_GUIDANCE: dict[FootprintKind, str] = {
    "vector": (
        "which adds enough points along every boundary to keep curves smooth "
        "when the map system changes"
    ),
    "raster": (
        "which moves the population onto the footprint grid by adding up source "
        "cells, so the total stays the same, and reports any small difference"
    ),
}


def as_crs(value: object, *, parameter: str) -> CRS:
    """Turn an input into a coordinate system object that can be compared.

    Args:
        value: A coordinate system from GeoPandas, Rasterio or PROJ, or
            any text that PROJ accepts, such as ``"EPSG:4326"``.
        parameter: The name of the input, used in the error message, such
            as ``"footprint"``.

    Returns:
        pyproj.CRS: The same coordinate system, in a form that can be compared.

    Raises:
        ValueError: If the value is missing or cannot be read as a coordinate
            system.

    Examples:
        >>> as_crs("EPSG:4326", parameter="footprint").to_epsg()
        4326
    """
    if value is None:
        raise ValueError(f"{parameter} must define a CRS.")
    try:
        return CRS.from_user_input(value)
    except Exception as error:
        raise ValueError(f"{parameter} CRS could not be read: {value!r}.") from error


def require_matching_crs(
    footprint_crs: object,
    population_crs: object,
    *,
    footprint_kind: FootprintKind,
    allow_reprojection: bool,
) -> bool:
    """Check that the footprint and population use the same coordinate system.

    Args:
        footprint_crs: The coordinate system of the footprint.
        population_crs: The coordinate system of the population raster.
        footprint_kind: Either ``"vector"`` or ``"raster"``. It picks which
            do-it-yourself advice goes in the error message.
        allow_reprojection: True when the caller asked for automatic
            conversion (reprojection).

    Returns:
        bool: True when the inputs must be converted (reprojected), False when
        they already share one coordinate system.

    Raises:
        CrsMismatchError: If the coordinate systems differ and the caller did
            not ask for automatic conversion.

    Examples:
        >>> require_matching_crs(
        ...     "EPSG:4326",
        ...     "EPSG:4326",
        ...     footprint_kind="vector",
        ...     allow_reprojection=False,
        ... )
        False
    """
    footprint = as_crs(footprint_crs, parameter="footprint")
    population = as_crs(population_crs, parameter="population")
    if footprint == population:
        return False
    if allow_reprojection:
        return True
    footprint_name = _crs_name(footprint)
    population_name = _crs_name(population)
    manual = _MANUAL_GUIDANCE[footprint_kind].format(population=population_name)
    automatic = _AUTOMATIC_GUIDANCE[footprint_kind]
    raise CrsMismatchError(
        "The footprint and population coordinate systems do not match. The footprint "
        f"uses {footprint_name} and the population uses {population_name}. By "
        "default they must match, because converting moves boundaries a "
        "little, and that can move population into or out of the result. "
        f"{manual}. Or allow automatic conversion with "
        "pe.assign_population(footprint, population, allow_reprojection=True), "
        f"{automatic}."
    )


def cell_size(population: DatasetReader) -> float:
    """Return the shorter side of one population cell.

    Converted boundaries are cut into pieces no longer than this, so that a
    long, gently curved side cannot drift across a whole row of cells.

    Args:
        population: An open population raster.

    Returns:
        float: The cell size, in the units the population raster uses.

    Raises:
        ValueError: If the population raster cell size cannot be used.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     cell_size(raster)
        1.0
    """
    transform = population.transform
    column = math.hypot(transform.a, transform.d)
    row = math.hypot(transform.b, transform.e)
    smaller = min(column, row)
    if not math.isfinite(smaller) or smaller <= 0:  # pragma: no cover
        raise ValueError(
            "The population raster must have a cell size greater than zero."
        )
    return smaller


def boundary_tolerance(population: DatasetReader) -> float:
    """Return how far a converted boundary may stray from the true curve.

    The allowance is one tenth of the shorter side of one population cell. This
    ties the accuracy to the size of the population grid cells, instead of to a
    fixed number of points.

    Args:
        population: An open population raster.

    Returns:
        float: The allowed distance, in the units the population raster uses.

    Note:
        ``cell_size`` raises ``ValueError`` if the population raster cell size
        cannot be used.

    Examples:
        >>> import rasterio
        >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
        ...     boundary_tolerance(raster)
        0.1
    """
    return _CELL_FRACTION * cell_size(population)


def transform_geometries(
    geometries: Iterable[BaseGeometry],
    *,
    source_crs: object,
    target_crs: object,
    tolerance: float,
    max_segment_length: float | None = None,
) -> list[BaseGeometry]:
    """Convert polygons to another coordinate system and keep their curves.

    A straight line in one coordinate system is usually a curve in another.
    Converting only the original corners would cut those curves off. This
    function adds points along every boundary until the converted edge is
    within ``tolerance`` of the true curve, then converts the result.

    A long side can bow less than ``tolerance`` and still shift a sliver of
    area big enough to matter. When ``max_segment_length`` is given, every
    side is also cut into pieces no longer than that once converted. The new
    points are spaced evenly along the side as it is written in the source
    coordinate system, so a side along a line of latitude stays on that line.

    Args:
        geometries: ``Polygon`` or ``MultiPolygon`` shapes in the source
            coordinate system.
        source_crs: The coordinate system the shapes are written in.
        target_crs: The coordinate system to convert into.
        tolerance: The allowed distance between the converted boundary and
            the true curve, in the units of the target coordinate system.
        max_segment_length: The longest a converted side may be, in the units
            of the target coordinate system, or None for no limit.

    Returns:
        list[shapely.geometry.base.BaseGeometry]: The converted shapes, in
        the same order as the input.

    Raises:
        ValueError: If ``tolerance`` or ``max_segment_length`` is not a real
            number greater than zero.

    Note:
        Helper functions raise ``CrsMismatchError`` when a coordinate system
        cannot be read, when a boundary cannot be shown in the target coordinate
        system, or when a boundary crosses the antimeridian and would wrap
        around the world. The antimeridian is the line where longitude jumps
        between 180 and -180.

    Examples:
        >>> from shapely.geometry import box
        >>> transformed = transform_geometries(
        ...     [box(-1, -1, 1, 1)],
        ...     source_crs="EPSG:4326",
        ...     target_crs="ESRI:54009",
        ...     tolerance=100.0,
        ... )
        >>> transformed[0].geom_type
        'Polygon'
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a real number greater than zero.")
    if max_segment_length is not None and not (
        math.isfinite(max_segment_length) and max_segment_length > 0
    ):
        raise ValueError("max_segment_length must be a real number greater than zero.")
    source = as_crs(source_crs, parameter="source")
    target = as_crs(target_crs, parameter="target")
    converter = GeometryTransformer(
        Transformer.from_crs(source, target, always_xy=True),
        tolerance,
        LongitudeCircle.from_crs(target, parameter="target"),
        max_segment_length,
    )
    return [converter.transform(geometry) for geometry in geometries]


def reject_wrapped_geometries(
    geometries: Iterable[BaseGeometry],
    *,
    footprint_crs: object,
) -> None:
    """Reject polygon outlines that cross the antimeridian without being split.

    Args:
        geometries: ``Polygon`` or ``MultiPolygon`` footprint shapes.
        footprint_crs: The coordinate system of the footprint shapes.

    Note:
        A helper raises ``ValueError`` if a polygon outline in longitude and
        latitude has two neighboring points more than 180 degrees of longitude
        apart (half a full circle), or if the unit of longitude is not
        available.

    Examples:
        >>> from shapely.geometry import box
        >>> reject_wrapped_geometries(
        ...     [box(0, 0, 1, 1)],
        ...     footprint_crs="EPSG:4326",
        ... )
    """
    crs = as_crs(footprint_crs, parameter="footprint")
    circle = LongitudeCircle.from_crs(crs, parameter="footprint")
    if circle is None:
        return
    for geometry in geometries:
        polygons = (
            geometry.geoms if isinstance(geometry, shapely.MultiPolygon) else [geometry]
        )
        for polygon in polygons:
            for ring in (polygon.exterior, *polygon.interiors):
                circle.reject_ring(
                    np.asarray(ring.coords, dtype=float), error_type=ValueError
                )


def split_wrapped_geometries(
    geometries: Iterable[BaseGeometry],
    *,
    footprint_crs: object,
    target_longitude_bounds: tuple[float, float] | None,
) -> list[BaseGeometry]:
    """Split polygons that cross the antimeridian so each piece stays in one range of longitude.

    Args:
        geometries: ``Polygon`` or ``MultiPolygon`` footprint shapes.
        footprint_crs: The longitude and latitude coordinate system of the footprint
            shapes.
        target_longitude_bounds: The left and right edges of the population
            raster in the same coordinate system, or None to use a range of
            longitude centered on zero.

    Returns:
        list[shapely.geometry.base.BaseGeometry]: Shapes to use for the calculation, in
        input order. A shape with no edge across the antimeridian is returned
        unchanged.

    Raises:
        ValueError: If the coordinate system is not in longitude and latitude, or if
            splitting cannot keep the same valid polygon area.

    Examples:
        >>> from shapely.geometry import Polygon
        >>> wrapped = Polygon([(170, -1), (-170, -1), (-170, 1), (170, 1), (170, -1)])
        >>> normalized = split_wrapped_geometries(
        ...     [wrapped],
        ...     footprint_crs="EPSG:4326",
        ...     target_longitude_bounds=(-180, 180),
        ... )
        >>> normalized[0].geom_type
        'MultiPolygon'
    """
    crs = as_crs(footprint_crs, parameter="footprint")
    circle = LongitudeCircle.from_crs(crs, parameter="footprint")
    if circle is None:
        raise ValueError(
            'antimeridian="split" requires vector footprints in a geographic CRS (longitude and latitude).'
        )
    splitter = AntimeridianSplitter(
        circle, circle.domain_center(target_longitude_bounds)
    )
    normalized = [splitter.split(geometry) for geometry in geometries]
    reject_wrapped_geometries(normalized, footprint_crs=crs)
    return normalized


@dataclass(frozen=True, slots=True)
class LongitudeCircle:
    """The size of one full turn of longitude in a coordinate system.

    Degrees give a half turn of 180. Other units, such as gradians, give other
    numbers. This knows how to spot edges that jump across the antimeridian.

    Attributes:
        half_turn: Half a full circle, in longitude units.

    Examples:
        >>> LongitudeCircle(180.0).period
        360.0
    """

    half_turn: float

    @property
    def period(self) -> float:
        """Return one full circle, in longitude units.

        Returns:
            Twice the half turn.

        Examples:
            >>> LongitudeCircle(180.0).period
            360.0
        """
        return 2.0 * self.half_turn

    @classmethod
    def from_crs(cls, crs: CRS, *, parameter: str) -> LongitudeCircle | None:
        """Read the longitude unit of a coordinate system.

        Args:
            crs: The coordinate system.
            parameter: Name of the input, used in error messages.

        Returns:
            The circle, or None if the coordinate system is not in longitude
            and latitude.

        Raises:
            ValueError: If a longitude and latitude coordinate system does not
                have exactly one usable longitude axis and angle unit.

        Examples:
            >>> LongitudeCircle.from_crs(CRS.from_epsg(4326), parameter="footprint")
            LongitudeCircle(half_turn=180.0)
            >>> circle = LongitudeCircle.from_crs(
            ...     CRS.from_epsg(4807), parameter="footprint"
            ... )
            >>> round(circle.half_turn, 6)
            200.0
        """
        if not crs.is_geographic:
            return None
        longitude_axes = [
            axis
            for axis in crs.axis_info
            if isinstance(axis.direction, str)
            and axis.direction.lower() in {"east", "west"}
        ]
        if len(longitude_axes) != 1:
            raise ValueError(
                f"The {parameter} geographic CRS must have exactly one east-west "
                "longitude axis, so that antimeridian crossings can be checked."
            )
        radians_per_unit = longitude_axes[0].unit_conversion_factor
        if (
            radians_per_unit is None
            or not math.isfinite(radians_per_unit)
            or radians_per_unit <= 0
        ):
            raise ValueError(
                f"The {parameter} geographic CRS longitude axis must give a unit "
                "conversion that is a real number above zero, so that antimeridian "
                "crossings can be checked."
            )
        half_turn = math.pi / radians_per_unit
        if not math.isfinite(half_turn) or half_turn <= 0:  # pragma: no cover
            raise ValueError(
                f"The {parameter} geographic CRS longitude unit does not give a "
                "usable value for half a full circle."
            )
        return cls(half_turn)

    def ring_wraps(self, points: np.ndarray) -> bool:
        """Say whether two neighboring points are more than half a circle apart.

        Args:
            points: An ``(n, 2)`` array of outline coordinates.

        Returns:
            True if the outline jumps across the antimeridian.

        Examples:
            >>> LongitudeCircle(180.0).ring_wraps(np.array([[170.0, 0], [-170.0, 0]]))
            True
        """
        if len(points) < 2:
            return False
        steps = np.abs(np.diff(points[:, 0]))
        return bool((steps > math.nextafter(self.half_turn, math.inf)).any())

    def geometry_wraps(self, geometry: BaseGeometry) -> bool:
        """Say whether any polygon outline in a shape jumps across the antimeridian.

        Args:
            geometry: A polygon or multipolygon shape.

        Returns:
            True when any two neighboring points cross the antimeridian.

        Examples:
            >>> from shapely.geometry import box
            >>> LongitudeCircle(180.0).geometry_wraps(box(0, 0, 1, 1))
            False
        """
        polygons = (
            geometry.geoms if isinstance(geometry, shapely.MultiPolygon) else [geometry]
        )
        return any(
            self.ring_wraps(np.asarray(ring.coords, dtype=float))
            for polygon in polygons
            for ring in (polygon.exterior, *polygon.interiors)
        )

    def reject_ring(
        self,
        points: np.ndarray,
        *,
        error_type: type[ValueError],
    ) -> None:
        """Reject a boundary that jumps across the antimeridian.

        Args:
            points: An ``(n, 2)`` array of outline coordinates.
            error_type: The ``ValueError`` type to raise for a boundary that
                wraps.

        Note:
            If two neighboring points are more than half a full circle apart,
            the boundary wraps the long way around the world instead of
            crossing the antimeridian. An error of type ``error_type`` is
            raised.

        Examples:
            >>> LongitudeCircle(180.0).reject_ring(
            ...     np.array([[0.0, 0.0], [1.0, 1.0]]), error_type=ValueError
            ... )
        """
        if self.ring_wraps(points):
            raise error_type(
                "The footprint geometry has an edge that crosses the antimeridian "
                "without being split, so it would wrap the long way around the "
                "world. Split the geometry at the antimeridian before assigning "
                'population, or pass antimeridian="split" to take the shorter '
                "way for the calculation only."
            )

    def domain_center(self, bounds: tuple[float, float] | None) -> float:
        """Return the center of the range of longitude used for the calculation.

        Args:
            bounds: Longitude edges of the population raster, or None.

        Returns:
            Center of a range of longitude one full circle wide.

        Raises:
            ValueError: If the edges are not real numbers in increasing order,
                or are wider than one full circle.

        Examples:
            >>> LongitudeCircle(180.0).domain_center((-180.0, 180.0))
            0.0
        """
        if bounds is None:
            return 0.0
        left, right = bounds
        if not math.isfinite(left) or not math.isfinite(right) or right <= left:
            raise ValueError(
                "The population raster longitude edges must be real numbers."
            )
        if right - left > self.period * (1.0 + 1e-12):
            raise ValueError(
                "The population raster cannot be wider than one full circle of "
                "longitude."
            )
        return 0.5 * (left + right)


@dataclass(frozen=True, slots=True)
class AntimeridianSplitter:
    """Cut polygons that cross the antimeridian into pieces inside one range of longitude.

    Attributes:
        circle: The longitude unit of the shapes.
        domain_center: Center of the target range of longitude.

    Examples:
        >>> AntimeridianSplitter(LongitudeCircle(180.0), 0.0).domain_center
        0.0
    """

    circle: LongitudeCircle
    domain_center: float

    def split(self, geometry: BaseGeometry) -> BaseGeometry:
        """Split one polygon or multipolygon that crosses the antimeridian.

        Args:
            geometry: A polygon shape in longitude and latitude.

        Returns:
            The polygon shape to use for the calculation. A shape with no edge
            across the antimeridian is returned unchanged.

        Raises:
            ValueError: If splitting produces an invalid shape or changes the
                area.

        Examples:
            >>> from shapely.geometry import box
            >>> AntimeridianSplitter(LongitudeCircle(180.0), 0.0).split(
            ...     box(0, 0, 1, 1)
            ... ).equals(box(0, 0, 1, 1))
            True
        """
        if not self.circle.geometry_wraps(geometry):
            return geometry
        polygons = (
            list(geometry.geoms)
            if isinstance(geometry, shapely.MultiPolygon)
            else [geometry]
        )
        if any(polygon.is_empty for polygon in polygons):
            raise ValueError("The footprint vector contains empty polygon parts.")
        for polygon in polygons:
            if isinstance(polygon, shapely.Polygon):
                self._reject_two_ways(polygon)
        unwrapped = [
            self._unwrap_polygon(polygon)
            for polygon in polygons
            if isinstance(polygon, shapely.Polygon)
        ]
        if len(unwrapped) != len(polygons):  # pragma: no cover
            raise ValueError(
                "Splitting at the antimeridian only works with polygon shapes."
            )
        source_area = math.fsum(polygon.area for polygon in unwrapped)
        parts = [
            part for polygon in unwrapped for part in self._pieces_in_domain(polygon)
        ]
        result = cast("BaseGeometry", shapely.union_all(parts))
        if (
            result.is_empty
            or result.geom_type not in {"Polygon", "MultiPolygon"}
            or not result.is_valid
            or not math.isclose(result.area, source_area, rel_tol=1e-10, abs_tol=1e-12)
        ):
            raise ValueError(
                "Splitting at the antimeridian could not keep a valid polygon with "
                "the same area. Split or repair the geometry before assigning "
                "population."
            )
        return result

    def _reject_two_ways(self, polygon: shapely.Polygon) -> None:
        """Refuse a shape that is a sensible world-wide band as drawn but a sliver the short way.

        Args:
            polygon: One polygon from the shape being split.

        Raises:
            ValueError: If the polygon is valid as drawn, spans almost a full
                circle of longitude as drawn, and would shrink to under half
                a degree wide (one 720th of a full circle) when every edge
                takes the shorter way.

        Note:
            Real outlines that cross the date line, such as Fiji or Russia,
            are not valid polygons as drawn, because their edges double back
            across the whole world. Only a shape drawn on purpose with long
            edges, such as a box from -179.9 to 179.9, passes the first test.
            A shape that is valid both ways but not this extreme, such as a
            box from 170 to -170, is still read the shorter way.

        Examples:
            >>> from shapely.geometry import box
            >>> splitter = AntimeridianSplitter(LongitudeCircle(180.0), 0.0)
            >>> splitter._reject_two_ways(box(170, 0, 190, 1))
            >>> splitter._reject_two_ways(  # doctest: +ELLIPSIS
            ...     box(-179.9, -60, 179.9, 80)
            ... )
            Traceback (most recent call last):
                ...
            ValueError: The footprint has edges longer than half the world, and ...
        """
        period = self.circle.period
        shell = np.asarray(polygon.exterior.coords, dtype=float)
        if not self.circle.ring_wraps(shell):
            return
        drawn_width = float(shell[:, 0].max() - shell[:, 0].min())
        if drawn_width < period * 350 / 360 or not polygon.is_valid:
            return
        short_way = self._unwrap_ring(shell)
        short_width = float(short_way[:, 0].max() - short_way[:, 0].min())
        if short_width >= period / 720:
            return
        raise ValueError(
            "The footprint has edges longer than half the world, and they can be "
            "read two ways. Read the straight way, the shape spans nearly the "
            "whole world. Read the shorter way, which is what "
            'antimeridian="split" does, it is a sliver less than half a degree wide '
            "at the date line. To use the shape as drawn, cut it into pieces "
            "that each cover less than half the world, such as a west half and "
            "an east half."
        )

    def _unwrap_polygon(self, polygon: shapely.Polygon) -> shapely.Polygon:
        """Return a polygon whose edges take the shorter way around the globe.

        Args:
            polygon: A polygon with one or more outlines that cross the
                antimeridian.

        Returns:
            The fixed polygon, with its holes moved to match.

        Raises:
            ValueError: If the fixed outlines no longer make a valid polygon.

        Examples:
            >>> from shapely.geometry import Polygon
            >>> polygon = Polygon([(170, 0), (-170, 0), (-170, 1), (170, 0)])
            >>> AntimeridianSplitter(LongitudeCircle(180.0), 0.0)._unwrap_polygon(
            ...     polygon
            ... ).bounds
            (170.0, 0.0, 190.0, 1.0)
        """
        period = self.circle.period
        shell = self._unwrap_ring(np.asarray(polygon.exterior.coords, dtype=float))
        shell_center = 0.5 * (float(shell[:, 0].min()) + float(shell[:, 0].max()))
        holes = []
        for interior in polygon.interiors:
            hole = self._unwrap_ring(np.asarray(interior.coords, dtype=float))
            hole_center = 0.5 * (float(hole[:, 0].min()) + float(hole[:, 0].max()))
            hole[:, 0] += round((shell_center - hole_center) / period) * period
            holes.append(hole)
        result = shapely.Polygon(shell, holes)
        if not result.is_valid:
            raise ValueError(
                "Splitting at the antimeridian could not keep the polygon outlines "
                "valid. Split or repair the geometry before assigning population."
            )
        return result

    def _unwrap_ring(self, points: np.ndarray) -> np.ndarray:
        """Return an outline where each point is moved to sit near the one before it.

        Args:
            points: Coordinates of a closed outline.

        Returns:
            A copy of the coordinates with the longitudes fixed.

        Examples:
            >>> ring = np.array([[170.0, 0.0], [-170.0, 0.0], [170.0, 0.0]])
            >>> AntimeridianSplitter(LongitudeCircle(180.0), 0.0)._unwrap_ring(ring)[
            ...     :, 0
            ... ]
            array([170., 190., 170.])
        """
        period = self.circle.period
        result = points.copy()
        for index in range(1, len(result)):
            previous = result[index - 1, 0]
            result[index, 0] += round((previous - result[index, 0]) / period) * period
        return result

    def _pieces_in_domain(self, polygon: shapely.Polygon) -> list[shapely.Polygon]:
        """Cut a polygon into pieces and shift each piece into one range of longitude.

        Args:
            polygon: A polygon that has already had its edges fixed.

        Returns:
            Polygon pieces shifted into the target range of longitude.

        Examples:
            >>> from shapely.geometry import box
            >>> len(
            ...     AntimeridianSplitter(LongitudeCircle(180.0), 0.0)._pieces_in_domain(
            ...         box(170, 0, 190, 1)
            ...     )
            ... )
            2
        """
        period = self.circle.period
        domain_left = self.domain_center - 0.5 * period
        min_x, min_y, max_x, max_y = polygon.bounds
        first = math.floor((min_x - domain_left) / period)
        last = math.floor((max_x - domain_left) / period)
        padding = max(1.0, max_y - min_y) * 1e-9
        parts: list[shapely.Polygon] = []
        for offset in range(first, last + 1):
            left = domain_left + offset * period
            strip = shapely.box(left, min_y - padding, left + period, max_y + padding)
            clipped = shapely.intersection(polygon, strip)
            shifted = translate(clipped, xoff=-offset * period)
            parts.extend(self._polygonal_parts(shifted))
        return parts

    @staticmethod
    def _polygonal_parts(geometry: BaseGeometry) -> list[shapely.Polygon]:
        """Return every part of a shape that is a polygon with an area above zero.

        Args:
            geometry: A shape produced by cutting a polygon.

        Returns:
            The polygon parts. Lines and points are left out.

        Examples:
            >>> from shapely.geometry import box
            >>> len(AntimeridianSplitter._polygonal_parts(box(0, 0, 1, 1)))
            1
        """
        if isinstance(geometry, shapely.Polygon):
            return [geometry] if geometry.area > 0 else []
        if isinstance(geometry, shapely.MultiPolygon):
            return [part for part in geometry.geoms if part.area > 0]
        if isinstance(geometry, shapely.GeometryCollection):
            return [
                part
                for component in geometry.geoms
                for part in AntimeridianSplitter._polygonal_parts(component)
            ]
        return []


def _crs_name(crs: CRS) -> str:
    """Return a short, readable name for a coordinate system.

    Args:
        crs: The coordinate system to name.

    Returns:
        str: A standard code such as ``"EPSG:4326"`` when one is known,
        otherwise the name of the coordinate system.

    Examples:
        >>> _crs_name(CRS.from_user_input("EPSG:3857"))
        'EPSG:3857'
    """
    authority = crs.to_authority()
    if authority is not None:
        return f"{authority[0]}:{authority[1]}"
    return crs.name


@dataclass(frozen=True, slots=True)
class GeometryTransformer:
    """Convert polygons to another coordinate system, adding points where edges curve.

    Attributes:
        transformer: The ready-to-use PROJ converter.
        tolerance: The allowed distance from the true curve, in the units of
            the target.
        circle: The longitude unit of the target, or None when the target is
            not in longitude and latitude.
        max_segment_length: The longest a converted side may be, in the units
            of the target, or None for no limit.
        measure_from_segment: Measure how far converted edges bend away from
            the straight segment even when they change scale along the segment.

    Examples:
        >>> transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        >>> GeometryTransformer(transformer, 1.0, None).tolerance
        1.0
    """

    transformer: Transformer
    tolerance: float
    circle: LongitudeCircle | None
    max_segment_length: float | None = None
    measure_from_segment: bool = False

    def transform(self, geometry: BaseGeometry) -> BaseGeometry:
        """Convert one polygon or multipolygon to the new coordinate system.

        Args:
            geometry: The ``Polygon`` or ``MultiPolygon`` to convert.

        Returns:
            The converted shape.

        Raises:
            CrsMismatchError: If the shape cannot be converted accurately.

        Examples:
            >>> from shapely.geometry import box
            >>> transformer = Transformer.from_crs(
            ...     "EPSG:4326", "EPSG:3857", always_xy=True
            ... )
            >>> GeometryTransformer(transformer, 1.0, None).transform(
            ...     box(0, 0, 1, 1)
            ... ).geom_type
            'Polygon'
        """
        if isinstance(geometry, shapely.MultiPolygon):
            return shapely.MultiPolygon(
                [self._transform_polygon(part) for part in geometry.geoms]
            )
        if isinstance(geometry, shapely.Polygon):
            return self._transform_polygon(geometry)
        raise CrsMismatchError(  # pragma: no cover
            "Only Polygon and MultiPolygon shapes can be reprojected. Got "
            f"{geometry.geom_type}."
        )

    def _transform_polygon(self, polygon: shapely.Polygon) -> shapely.Polygon:
        """Convert the outer boundary of a polygon and every hole in it.

        Args:
            polygon: The polygon to convert.

        Returns:
            The converted polygon, with its holes.

        Note:
            If a boundary cannot be converted accurately, the outline helper
            raises ``CrsMismatchError``.

        Examples:
            >>> from shapely.geometry import box
            >>> transformer = Transformer.from_crs(
            ...     "EPSG:4326", "EPSG:3857", always_xy=True
            ... )
            >>> GeometryTransformer(transformer, 1.0, None)._transform_polygon(
            ...     box(0, 0, 1, 1)
            ... ).is_valid
            True
        """
        shell = self._transform_ring(np.asarray(polygon.exterior.coords, dtype=float))
        holes = [
            self._transform_ring(np.asarray(interior.coords, dtype=float))
            for interior in polygon.interiors
        ]
        return shapely.Polygon(shell, holes)

    def _transform_ring(self, source_points: np.ndarray) -> np.ndarray:
        """Convert one closed outline, adding points where the boundary curves.

        First, when ``max_segment_length`` is set, every side longer than that
        once converted is cut into equal pieces. Equal steps in the source can
        convert to unequal lengths, so each later pass also splits any
        converted segment still longer than the limit. Each pass converts the
        middle point of every segment, and compares it
        with the middle of the converted segment. Where the two are farther
        apart than ``tolerance``, the converted middle point is kept and the
        segment is split again. If the shape stays straight, the work ends
        after the first pass.

        Args:
            source_points: An ``(n, 2)`` array of outline coordinates. The
                first and last points are the same.

        Returns:
            An ``(m, 2)`` array of converted outline coordinates, where ``m``
            is at least ``n``.

        Raises:
            CrsMismatchError: If the outline cannot be drawn within
                ``tolerance``, or if it wraps around the antimeridian.

        Examples:
            >>> transformer = Transformer.from_crs(
            ...     "EPSG:4326", "EPSG:4326", always_xy=True
            ... )
            >>> ring = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
            >>> GeometryTransformer(
            ...     transformer, 1.0, LongitudeCircle(180.0)
            ... )._transform_ring(ring).shape
            (4, 2)
        """
        target_points = self._transform_points(source_points)
        source_points, target_points = self._split_long_sides(
            source_points, target_points
        )
        for _ in range(_MAX_REFINEMENTS):
            middles = 0.5 * (source_points[:-1] + source_points[1:])
            transformed_middles = self._transform_points(middles)
            needed = self._needs_split(target_points, transformed_middles)
            if not needed.any():
                break
            positions = np.flatnonzero(needed) + 1
            source_points = np.insert(source_points, positions, middles[needed], axis=0)
            target_points = np.insert(
                target_points, positions, transformed_middles[needed], axis=0
            )
        else:
            self._reject_wrapped(target_points)
            raise CrsMismatchError(
                "The footprint boundary could not be converted accurately enough "
                "for the population grid. Convert the footprint yourself, or "
                "simplify shapes that touch the edge of the map system."
            )
        self._reject_wrapped(target_points)
        return target_points

    def _needs_split(self, points: np.ndarray, middles: np.ndarray) -> np.ndarray:
        """Find converted boundary segments that need another point.

        Args:
            points: Converted endpoints, with two coordinates along the last axis.
            middles: Converted source midpoints, one per pair of endpoints.

        Returns:
            A Boolean array marking each segment that is too long or curved.

        Examples:
            >>> transformer = Transformer.from_crs(4326, 3857, always_xy=True)
            >>> converter = GeometryTransformer(transformer, 0.1, None)
            >>> converter._needs_split(
            ...     np.array([[0, 0], [1, 0]]), np.array([[0.5, 1.0]])
            ... )
            array([ True])
        """
        starts = points[..., :-1, :]
        ends = points[..., 1:, :]
        if self.measure_from_segment:
            segments = ends - starts
            offsets = middles - starts
            squared_lengths = (segments * segments).sum(axis=-1)
            projection = np.divide(
                (offsets * segments).sum(axis=-1),
                squared_lengths,
                out=np.zeros_like(squared_lengths, dtype=float),
                where=squared_lengths > 0,
            )
            # The closest point must lie on the segment, including the endpoints.
            offsets -= np.clip(projection, 0, 1)[..., None] * segments
        else:
            offsets = middles - 0.5 * (starts + ends)
        needed = np.hypot(offsets[..., 0], offsets[..., 1]) > self.tolerance
        if self.max_segment_length is not None:
            steps = ends - starts
            needed |= np.hypot(steps[..., 0], steps[..., 1]) > self.max_segment_length
        return needed

    def transform_rectangles(self, rings: np.ndarray) -> np.ndarray:
        """Convert closed rectangles with a shared batch transform for straight edges.

        Args:
            rings: A ``(n, 5, 2)`` array with four corners and the repeated
                starting corner for each footprint rectangle.

        Returns:
            A one-dimensional array of converted polygons.

        Examples:
            >>> transformer = Transformer.from_crs(4326, 3857, always_xy=True)
            >>> ring = np.array(
            ...     [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
            ... )
            >>> GeometryTransformer(transformer, 1.0, None).transform_rectangles(
            ...     ring
            ... ).shape
            (1,)
        """
        rings = np.asarray(rings, dtype=float)
        targets = self._transform_points(rings.reshape(-1, 2)).reshape(rings.shape)
        middles = 0.5 * (rings[:, :-1, :] + rings[:, 1:, :])
        target_middles = self._transform_points(middles.reshape(-1, 2)).reshape(
            middles.shape
        )
        curved = self._needs_split(targets, target_middles).any(axis=-1)
        if self.circle is not None:
            # Let the individual conversion confirm ambiguous longitude jumps.
            max_step = math.nextafter(self.circle.half_turn, math.inf)
            curved |= (np.abs(np.diff(targets[:, :, 0], axis=-1)) > max_step).any(
                axis=-1
            )
        converted = shapely.polygons(shapely.linearrings(targets))
        for index in np.flatnonzero(curved):
            converted[index] = shapely.Polygon(self._transform_ring(rings[index]))
        return converted

    def _split_long_sides(
        self, source_points: np.ndarray, target_points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cut every side that is too long once converted into equal pieces.

        The new points are spaced evenly in the source coordinates, so each
        side keeps the meaning it has in the source map system.

        Args:
            source_points: An ``(n, 2)`` array of outline coordinates in the
                source coordinate system.
            target_points: The same points, converted.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: The source and converted
            points, with the new points added. When no side is too long, or
            there is no limit, the inputs come back unchanged.

        Examples:
            >>> transformer = Transformer.from_crs(
            ...     "EPSG:4326", "EPSG:4326", always_xy=True
            ... )
            >>> ring = np.array([[0, 0], [4, 0], [4, 1], [0, 1], [0, 0]], dtype=float)
            >>> converter = GeometryTransformer(transformer, 1.0, None, 2.0)
            >>> source, target = converter._split_long_sides(ring, ring)
            >>> source.tolist()
            [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [4.0, 1.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.0]]
        """
        if self.max_segment_length is None:
            return source_points, target_points
        steps = np.diff(target_points, axis=0)
        lengths = np.hypot(steps[:, 0], steps[:, 1])
        pieces = np.maximum(np.ceil(lengths / self.max_segment_length), 1).astype(int)
        if (pieces == 1).all():
            return source_points, target_points
        side = np.repeat(np.arange(pieces.size), pieces)
        first = np.repeat(np.cumsum(pieces) - pieces, pieces)
        fraction = (np.arange(side.size) - first) / pieces[side]
        starts = source_points[:-1][side]
        ends = source_points[1:][side]
        split = np.vstack(
            [starts + fraction[:, None] * (ends - starts), source_points[-1:]]
        )
        return split, self._transform_points(split)

    def _transform_points(self, points: np.ndarray) -> np.ndarray:
        """Convert an array of coordinates and reject results that cannot be used.

        Args:
            points: An ``(n, 2)`` array of source coordinates.

        Returns:
            An ``(n, 2)`` array of converted coordinates.

        Raises:
            CrsMismatchError: If any point falls outside the area the target
                coordinate system can show.

        Examples:
            >>> transformer = Transformer.from_crs(
            ...     "EPSG:4326", "EPSG:3857", always_xy=True
            ... )
            >>> GeometryTransformer(transformer, 1.0, None)._transform_points(
            ...     np.array([[0.0, 0.0]])
            ... ).round(3)
            array([[0., 0.]])
        """
        x_values, y_values = self.transformer.transform(points[:, 0], points[:, 1])
        transformed = np.column_stack(
            [
                np.asarray(x_values, dtype=float),
                np.asarray(y_values, dtype=float),
            ]
        )
        if not np.isfinite(transformed).all():
            raise CrsMismatchError(
                "The footprint geometry reaches outside the area the population "
                "coordinate system can represent. Clip the footprint to that "
                "area, or convert it yourself."
            )
        return transformed

    def _reject_wrapped(self, points: np.ndarray) -> None:
        """Reject a converted boundary that jumps across the antimeridian.

        Args:
            points: An ``(n, 2)`` array of converted outline coordinates.

        Note:
            Nothing is checked when the target is not in longitude and
            latitude. A wrapped boundary raises ``CrsMismatchError``.

        Examples:
            >>> transformer = Transformer.from_crs(
            ...     "EPSG:4326", "EPSG:4326", always_xy=True
            ... )
            >>> GeometryTransformer(transformer, 1.0, None)._reject_wrapped(
            ...     np.array([[0.0, 0.0], [1.0, 1.0]])
            ... )
        """
        if self.circle is not None:
            self.circle.reject_ring(points, error_type=CrsMismatchError)
