"""Long straight sides keep their curve when shapes are converted to another map system.

A quarter-degree square near Council Bluffs, Iowa, has north-south sides about
34 km long in World Mollweide. They bow only about 17 meters there, less than
the one-tenth-of-a-cell allowance on a 1 km grid, yet the thin sliver they cut
off held hundreds of people in a dense place. These tests check that a whole
square and the pieces it is cut into get the same count, and that both match
a count made with very finely cut sides.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
import shapely.ops
from pyproj import Transformer
from rasterio.transform import from_origin

from population_exposure import assign_population
from population_exposure._crs import transform_geometries

if TYPE_CHECKING:
    from pathlib import Path

MOLLWEIDE = "ESRI:54009"
WEST, SOUTH, EAST, NORTH = -96.0, 41.0, -95.75, 41.25
CELL = 1_000.0


def write_city_population(path: Path) -> Path:
    """Write a 1 km Mollweide raster with a dense strip along the square's west side.

    The northern part is denser too, so a sliver gained on one side is not
    cancelled by one lost on the other.

    Args:
        path: Where to write the GeoTIFF.

    Returns:
        pathlib.Path: The raster path.

    Examples:
        >>> write_city_population(tmp_path / "population.tif")  # doctest: +SKIP
    """
    to_mollweide = Transformer.from_crs("EPSG:4326", MOLLWEIDE, always_xy=True)
    xs, ys = to_mollweide.transform(
        [WEST - 0.1, EAST + 0.1, WEST - 0.1, EAST + 0.1],
        [SOUTH - 0.1, SOUTH - 0.1, NORTH + 0.1, NORTH + 0.1],
    )
    left = np.floor(min(xs) / CELL) * CELL
    top = np.ceil(max(ys) / CELL) * CELL
    width = int(np.ceil((max(xs) - left) / CELL))
    height = int(np.ceil((top - min(ys)) / CELL))
    columns, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    to_degrees = Transformer.from_crs(MOLLWEIDE, "EPSG:4326", always_xy=True)
    longitude, latitude = to_degrees.transform(left + columns * CELL, top - rows * CELL)
    values = np.random.default_rng(42).uniform(20, 80, size=(height, width))
    values[np.abs(longitude - WEST) < 0.03] += 3_000
    values[latitude > NORTH - 0.05] += 1_500
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float64",
        crs=MOLLWEIDE,
        transform=from_origin(left, top, CELL, CELL),
        nodata=-1.0,
    ) as dataset:
        dataset.write(values, 1)
    return path


def square_and_halves() -> tuple[shapely.Polygon, list[shapely.Polygon]]:
    """Return the square and the two halves left by a wiggly east-west cut.

    The cut crosses both north-south sides, so each half has shorter versions
    of those long sides.

    Returns:
        tuple: The whole square, then a list of its southern and northern
        halves.

    Examples:
        >>> whole, halves = square_and_halves()
        >>> len(halves)
        2
    """
    whole = shapely.box(WEST, SOUTH, EAST, NORTH)
    longitudes = np.linspace(WEST - 0.01, EAST + 0.01, 60)
    latitudes = 41.15 + 0.03 * np.sin(np.linspace(0, 6 * np.pi, longitudes.size))
    cut = shapely.LineString(np.column_stack([longitudes, latitudes]))
    halves = sorted(
        shapely.ops.split(whole, cut).geoms, key=lambda shape: shape.centroid.y
    )
    return whole, list(halves)


def count(shapes: list[shapely.Polygon], population: Path) -> list[float]:
    """Count the people in each longitude and latitude shape.

    Args:
        shapes: Polygons in longitude and latitude.
        population: The Mollweide population raster.

    Returns:
        list[float]: One total for each shape.

    Examples:
        >>> count([shapely.box(0, 0, 1, 1)], population)  # doctest: +SKIP
        [123.0]
    """
    footprint = gpd.GeoDataFrame(geometry=shapes, crs="EPSG:4326")
    result = assign_population(footprint, population, allow_reprojection=True)
    return [float(value) for value in result["population"]]


@pytest.mark.component
def test_whole_square_and_its_pieces_add_up(tmp_path: Path) -> None:
    """Count the same people in a square as in the two halves cut from it.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_long_edges.py -k add_up``.
    """
    population = write_city_population(tmp_path / "population.tif")
    whole, halves = square_and_halves()

    (whole_total,) = count([whole], population)
    halves_total = sum(count(halves, population))
    finely_cut = shapely.segmentize(whole, max_segment_length=0.00005)
    (best_total,) = count([finely_cut], population)

    # Before sides were cut to about one cell, the halves came out 714 people
    # above the whole, and the whole about 1,075 below the best answer.
    assert halves_total == pytest.approx(whole_total, abs=1.0)
    assert whole_total == pytest.approx(best_total, abs=5.0)


@pytest.mark.unit
def test_long_sides_are_cut_to_the_requested_length() -> None:
    """Cut a converted side into pieces no longer than the limit.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_long_edges.py -k requested_length``.
    """
    (converted,) = transform_geometries(
        [shapely.box(WEST, SOUTH, EAST, NORTH)],
        source_crs="EPSG:4326",
        target_crs=MOLLWEIDE,
        tolerance=100.0,
        max_segment_length=CELL,
    )
    points = np.asarray(converted.exterior.coords)
    steps = np.hypot(*np.diff(points, axis=0).T)

    assert steps.max() <= CELL
    assert len(points) > 60


@pytest.mark.unit
def test_side_limit_holds_where_the_map_scale_changes() -> None:
    """Keep every converted side under the limit when the map stretches unevenly.

    In Web Mercator, a degree of latitude near 50 degrees north is longer than
    one near 40 degrees north, so equal steps in degrees convert to unequal
    lengths. Equal cuts alone left pieces of about 1,095 meters here.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_long_edges.py -k map_scale``.
    """
    (converted,) = transform_geometries(
        [shapely.box(0, 40, 1, 50)],
        source_crs="EPSG:4326",
        target_crs="EPSG:3857",
        tolerance=100.0,
        max_segment_length=CELL,
    )
    points = np.asarray(converted.exterior.coords)
    steps = np.hypot(*np.diff(points, axis=0).T)

    assert steps.max() <= CELL


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_max_segment_length_must_be_positive(bad: float) -> None:
    """Reject a side length limit that is not a real number greater than zero.

    Args:
        bad: A limit that cannot be used.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_long_edges.py -k positive``.
    """
    with pytest.raises(ValueError, match="max_segment_length"):
        transform_geometries(
            [shapely.box(0, 0, 1, 1)],
            source_crs="EPSG:4326",
            target_crs=MOLLWEIDE,
            tolerance=1.0,
            max_segment_length=bad,
        )
