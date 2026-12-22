"""Shapes with edges longer than half the world are refused when they read two ways.

A box drawn from -179.9 to 179.9 can mean a band around the whole world, or,
if every edge takes the shorter way, a sliver less than half a degree wide at the
date line. ``antimeridian="split"`` reads the sliver and used to return a wrong
count without a warning. These tests check that such a box is now refused, that
shapes that cross the date line the ordinary way still work, and that outlines
like Fiji and Russia, drawn without being cut at the date line, still work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_bounds
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, box

from population_exposure import assign_population

if TYPE_CHECKING:
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

pytestmark = pytest.mark.component

TWO_WAYS = "can be read two ways"


def world_raster(path: Path) -> Path:
    """Write a world raster of 10 degree cells that each hold one person.

    Args:
        path: Where to write the raster.

    Returns:
        The path that was written.

    Examples:
        Used by every test in this file.
    """
    values = np.ones((18, 36))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=18,
        width=36,
        count=1,
        dtype="float64",
        crs="EPSG:4326",
        transform=from_bounds(-180, -90, 180, 90, 36, 18),
        nodata=-9999,
    ) as dataset:
        dataset.write(values, 1)
    return path


def wrap_longitudes(geometry: Polygon | MultiPolygon) -> Polygon | MultiPolygon:
    """Redraw a shape so longitudes above 180 come back around from -180.

    This is how an outline such as Fiji is often stored: one continuous shape
    with no cut at the date line, so some edges jump from near 180 to near -180.

    Args:
        geometry: A shape whose longitudes may run past 180.

    Returns:
        The same shape with every longitude above 180 lowered by 360.

    Examples:
        wrap_longitudes(box(179, 0, 181, 1)).bounds is (-180.0 + 0.0, ...).
    """

    def fix(points: object) -> np.ndarray:
        """Lower longitudes above 180 by 360.

        Args:
            points: Outline coordinates.

        Returns:
            The fixed coordinates.

        Examples:
            fix([(181, 0)]) gives [[-179, 0]].
        """
        array = np.array(points, dtype=float)
        array[:, 0] = np.where(array[:, 0] > 180, array[:, 0] - 360, array[:, 0])
        return array

    polygons = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
    wrapped = [
        Polygon(fix(p.exterior.coords), [fix(i.coords) for i in p.interiors])
        for p in polygons
    ]
    return wrapped[0] if len(wrapped) == 1 else MultiPolygon(wrapped)


def blob(
    center: tuple[float, float], radius: tuple[float, float], count: int, seed: int
) -> Polygon:
    """Draw a lumpy, valid outline around a point, like an island or a coast.

    Args:
        center: Longitude and latitude of the middle.
        radius: Half the width and half the height, in degrees.
        count: How many corners to draw.
        seed: Seed so the lumps are the same every run.

    Returns:
        A polygon with ``count`` corners.

    Examples:
        blob((0, 0), (1, 1), 8, 1).is_valid is True.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    scale = 1 + rng.uniform(-0.25, 0.25, count)
    return Polygon(
        np.column_stack(
            [
                center[0] + radius[0] * scale * np.cos(angles),
                center[1] + radius[1] * scale * np.sin(angles),
            ]
        )
    )


def cut_at_date_line(geometry: Polygon | MultiPolygon) -> BaseGeometry:
    """Cut a shape that runs past 180 into a west piece and an east piece.

    Args:
        geometry: A shape whose longitudes may run past 180.

    Returns:
        The same area as a shape inside -180 to 180.

    Examples:
        cut_at_date_line(box(179, 0, 181, 1)).bounds is (-180.0, 0.0, 180.0, 1.0).
    """
    west = shapely.intersection(geometry, box(-180, -90, 180, 90))
    east = shapely.intersection(geometry, box(180, -90, 540, 90))
    return shapely.union_all([west, translate(east, xoff=-360)])


FIJI = shapely.union_all(
    [
        blob((178.0, -17.8), (0.6, 0.4), 40, 1),
        blob((179.2, -16.6), (0.9, 0.35), 60, 2),
        blob((180.0, -16.8), (0.3, 0.25), 30, 3),
        blob((180.4, -16.2), (0.2, 0.2), 24, 4),
    ]
)
RUSSIA = shapely.union_all(
    [
        blob((100.0, 62.0), (60.0, 10.0), 400, 5),
        blob((178.0, 67.0), (14.0, 3.5), 300, 6),
        blob((182.0, 71.2), (3.0, 0.5), 40, 7),
    ]
)


@pytest.mark.parametrize(
    "geometry",
    [
        box(-180, -60, 180, 80),
        box(-179.9, -60, 179.9, 80),
        box(-180, -60, 179.9, 80),
        box(-179.7, 10, 179.9, 80),
    ],
)
def test_world_wide_boxes_are_refused_instead_of_given_a_wrong_count(
    tmp_path: Path, geometry: Polygon
) -> None:
    """Refuse a band around the whole world instead of counting a sliver.

    Args:
        tmp_path: Temporary directory supplied by pytest.
        geometry: A box that spans nearly or exactly the whole world.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_antimeridian_two_ways.py -k world_wide``.
    """
    population = world_raster(tmp_path / "population.tif")
    footprint = gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:4326")

    with pytest.raises(ValueError, match=TWO_WAYS) as caught:
        assign_population(footprint, population, antimeridian="split")

    assert "west half and an east half" in str(caught.value)
    with pytest.raises(ValueError, match="without being split"):
        assign_population(footprint, population)


def test_box_over_half_the_world_still_counts_when_it_does_not_wrap(
    tmp_path: Path,
) -> None:
    """Count a wide box that has no long edges the same in both modes.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_antimeridian_two_ways.py -k does_not_wrap``.
    """
    population = world_raster(tmp_path / "population.tif")
    footprint = gpd.GeoDataFrame(geometry=[box(-180, -60, 0, 80)], crs="EPSG:4326")

    error = assign_population(footprint, population)
    split = assign_population(footprint, population, antimeridian="split")

    assert error["population"].item() == pytest.approx(252)
    assert split["population"].item() == pytest.approx(252)


def test_narrow_box_across_the_date_line_is_still_read_the_shorter_way(
    tmp_path: Path,
) -> None:
    """Keep counting a modest box that crosses the date line.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_antimeridian_two_ways.py -k narrow_box``.
    """
    population = world_raster(tmp_path / "population.tif")
    wrapped = Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)])
    footprint = gpd.GeoDataFrame(geometry=[wrapped], crs="EPSG:4326")

    result = assign_population(footprint, population, antimeridian="split")

    assert result["population"].item() == pytest.approx(4)


def test_thin_box_across_the_date_line_is_still_read_the_shorter_way(
    tmp_path: Path,
) -> None:
    """Keep counting a box 0.8 degrees wide that straddles the date line.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_antimeridian_two_ways.py -k thin_box``.
    """
    population = world_raster(tmp_path / "population.tif")
    wrapped = Polygon([(179.6, -10), (-179.6, -10), (-179.6, 10), (179.6, 10)])
    footprint = gpd.GeoDataFrame(geometry=[wrapped], crs="EPSG:4326")

    result = assign_population(footprint, population, antimeridian="split")

    assert result["population"].item() == pytest.approx(2 * 0.08)


@pytest.mark.parametrize(("name", "shape"), [("Fiji", FIJI), ("Russia", RUSSIA)])
def test_outlines_that_cross_the_date_line_are_still_split(
    tmp_path: Path, name: str, shape: Polygon | MultiPolygon
) -> None:
    """Count Fiji and Russia the same as when they are cut at the date line.

    Args:
        tmp_path: Temporary directory supplied by pytest.
        name: Which outline is being tested, for the failure message.
        shape: The outline, with some longitudes past 180.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_antimeridian_two_ways.py -k still_split``.
    """
    population = world_raster(tmp_path / "population.tif")
    drawn = wrap_longitudes(shape)
    polygons = list(drawn.geoms) if isinstance(drawn, MultiPolygon) else [drawn]
    jumps = sum(
        int((np.abs(np.diff(np.asarray(p.exterior.coords)[:, 0])) > 180).sum())
        for p in polygons
    )
    # The premise: it jumps across the date line and is not valid as drawn.
    assert jumps > 0, name
    assert not drawn.is_valid, name

    split = assign_population(
        gpd.GeoDataFrame(geometry=[drawn], crs="EPSG:4326"),
        population,
        antimeridian="split",
    )
    cut = assign_population(
        gpd.GeoDataFrame(geometry=[cut_at_date_line(shape)], crs="EPSG:4326"),
        population,
    )

    assert split["population"].item() == pytest.approx(cut["population"].item()), name
    assert split["population"].item() > 0, name
