"""Work with the polygon parts of footprint shapes."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import geopandas as gpd
import shapely

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry


class PolygonParts:
    """Pick out, merge and group the polygon parts of footprint shapes.

    Examples:
        >>> from shapely.geometry import box
        >>> PolygonParts.combine([box(0, 0, 1, 1), box(1, 0, 2, 1)]).geom_type
        'Polygon'
    """

    @staticmethod
    def only_polygons(
        footprint: gpd.GeoDataFrame,
        *,
        merge: bool = True,
    ) -> tuple[gpd.GeoDataFrame, list[object]]:
        """Replace each GeometryCollection with only its polygon parts.

        Nested collections are flattened. Lines, points and empty parts are
        dropped, never widened into polygons. Other shapes, and rows with no
        geometry, are left as they are for the usual checks.

        Args:
            footprint: The loaded footprint features. This table is not changed.
            merge: True to merge the polygon parts of each collection into one
                clean shape. False to only group them, so they can be split at the
                antimeridian one by one and merged afterwards.

        Returns:
            tuple[geopandas.GeoDataFrame, list[object]]: A copy of the table with
            collections replaced by a Polygon or MultiPolygon, and the index
            labels of the rows that lost parts.

        Raises:
            ValueError: If a collection has no polygon parts at all.

        Examples:
            >>> import geopandas as gpd
            >>> from shapely.geometry import GeometryCollection, LineString, box
            >>> footprint = gpd.GeoDataFrame(
            ...     geometry=[
            ...         GeometryCollection(
            ...             [box(0, 0, 1, 1), LineString([(0, 0), (1, 1)])]
            ...         )
            ...     ],
            ...     crs="EPSG:3857",
            ... )
            >>> cleaned, dropped = PolygonParts.only_polygons(footprint)
            >>> cleaned.geometry.iloc[0].geom_type, dropped
            ('Polygon', [0])
        """
        geometries = list(footprint.geometry.to_numpy())
        dropped: list[object] = []
        for position, geometry in enumerate(geometries):
            if not isinstance(geometry, shapely.GeometryCollection):
                continue
            polygons, other_parts = PolygonParts.flat(geometry)
            label = footprint.index[position]
            if not polygons:
                raise ValueError(
                    f"The footprint vector has a GeometryCollection at row {label!r} "
                    "with no polygon parts, so there is nothing to count."
                )
            if other_parts:
                dropped.append(label)
            if merge:
                geometries[position] = PolygonParts.combine(polygons)
            elif len(polygons) == 1:
                geometries[position] = polygons[0]
            else:
                geometries[position] = shapely.MultiPolygon(polygons)
        cleaned = cast("gpd.GeoDataFrame", footprint.copy())
        cleaned[footprint.geometry.name] = gpd.GeoSeries(
            geometries, index=footprint.index, crs=footprint.crs
        )
        return cleaned, dropped

    @staticmethod
    def merge_split(parts: list[BaseGeometry]) -> BaseGeometry:
        """Merge shapes that were split one by one back into a single shape.

        Args:
            parts: Polygons or MultiPolygons, already split at the antimeridian.

        Returns:
            BaseGeometry: One Polygon or MultiPolygon.

        Examples:
            >>> from shapely.geometry import box
            >>> PolygonParts.merge_split([box(0, 0, 1, 1), box(1, 0, 2, 1)]).geom_type
            'Polygon'
        """
        polygons: list[shapely.Polygon] = []
        for part in parts:
            polygons.extend(
                part.geoms if isinstance(part, shapely.MultiPolygon) else [part]
            )
        return PolygonParts.combine(polygons)

    @staticmethod
    def combine(polygons: list[shapely.Polygon]) -> BaseGeometry:
        """Join polygon parts into one Polygon or MultiPolygon.

        Valid parts are merged, so parts that share an edge or overlap become one
        clean shape and no area is counted twice. If any part is itself invalid,
        the parts are only grouped, so the usual invalid-geometry check still
        refuses the row.

        Args:
            polygons: The non-empty polygon parts. At least one is required.

        Returns:
            BaseGeometry: A Polygon for one part, otherwise a Polygon or
            MultiPolygon.

        Examples:
            >>> from shapely.geometry import box
            >>> PolygonParts.combine([box(0, 0, 1, 1), box(1, 0, 2, 1)]).geom_type
            'Polygon'
            >>> PolygonParts.combine([box(0, 0, 1, 1), box(5, 5, 6, 6)]).geom_type
            'MultiPolygon'
        """
        if len(polygons) == 1:
            return polygons[0]
        if all(polygon.is_valid for polygon in polygons):
            return cast("BaseGeometry", shapely.union_all(polygons))
        return shapely.MultiPolygon(polygons)

    @staticmethod
    def flat(geometry: BaseGeometry) -> tuple[list[shapely.Polygon], int]:
        """Return every non-empty polygon inside a shape, looking through nesting.

        Args:
            geometry: Any shape.

        Returns:
            tuple[list[shapely.Polygon], int]: The polygons found, and how many
            non-empty lines or points were left out.

        Examples:
            >>> from shapely.geometry import GeometryCollection, Point, box
            >>> polygons, left_out = PolygonParts.flat(
            ...     GeometryCollection([box(0, 0, 1, 1), Point(0, 0)])
            ... )
            >>> len(polygons), left_out
            (1, 1)
        """
        if isinstance(geometry, shapely.Polygon):
            return ([] if geometry.is_empty else [geometry]), 0
        if hasattr(geometry, "geoms"):
            polygons: list[shapely.Polygon] = []
            left_out = 0
            for item in geometry.geoms:
                found, skipped = PolygonParts.flat(item)
                polygons.extend(found)
                left_out += skipped
            return polygons, left_out
        return [], 0 if geometry.is_empty else 1
