"""Neighbors that share an edge are not overlaps, even after a change of projection.

Converting shapes to another coordinate system adds points along long edges so
they follow the new projection. Two neighbors whose shared edge has different
points on each side get slightly different curves, which leaves a thin sliver
where they seem to overlap. These tests check that such neighbors are accepted,
that their totals still add up, and that real overlaps are still refused.
"""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from shapely.geometry import Polygon, box

from population_exposure import assign_population
from population_exposure._crs import transform_geometries

# California, Arizona and Nevada from the Census Bureau's 2023 state outlines
# at 1:20 million (cb_2023_us_state_20m), converted to EPSG:4326.
STATES = Path(__file__).resolve().parent / "data" / "shared_edges" / "ca_az_nv.geojson"


def write_grid(
    path: Path,
    *,
    crs: str,
    bounds: tuple[float, float, float, float],
    cell: float,
) -> Path:
    """Write a population raster of uneven counts that covers some bounds.

    Args:
        path: Where to write the GeoTIFF.
        crs: The raster's coordinate system.
        bounds: West, south, east and north edges, in longitude and latitude.
        cell: The cell size, in the raster's units.

    Returns:
        Path: The path that was written.

    Examples:
        >>> write_grid(  # doctest: +SKIP
        ...     Path("p.tif"), crs="EPSG:3035", bounds=(9, 48, 13, 52), cell=10_000
        ... )
    """
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bounds)
    west, south = west - 2 * cell, south - 2 * cell
    width = int(np.ceil((east - west) / cell)) + 2
    height = int(np.ceil((north - south) / cell)) + 2
    values = np.random.default_rng(0).gamma(0.5, 200, size=(height, width))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float64",
        crs=crs,
        transform=from_origin(west, south + height * cell, cell, cell),
        nodata=-9999,
    ) as dataset:
        dataset.write(values, 1)
    return path


def the_issue_pair() -> gpd.GeoDataFrame:
    """Return the two neighbors from issue 199.

    The second shape has an extra point on the shared edge at longitude 10.31.

    Returns:
        geopandas.GeoDataFrame: Two shapes that share one edge, in EPSG:4326.

    Examples:
        >>> len(the_issue_pair())
        2
    """
    return gpd.GeoDataFrame(
        geometry=[
            box(10, 49, 12, 50),
            Polygon([(10, 50), (10.31, 50), (12, 50), (12, 51), (10, 51)]),
        ],
        crs="EPSG:4326",
    )


def assert_adds_up(
    parts: gpd.GeoDataFrame, population: Path, *, relative: float = 1e-6
) -> None:
    """Check that the parts add up to their union.

    Args:
        parts: Neighboring shapes.
        population: The population raster.
        relative: The largest allowed difference, as a share of the union's total.

    Examples:
        >>> assert_adds_up(the_issue_pair(), Path("p.tif"))  # doctest: +SKIP
    """
    each = assign_population(parts, population, allow_reprojection=True)
    union = gpd.GeoDataFrame(geometry=[parts.union_all()], crs=parts.crs)
    whole = assign_population(union, population, allow_reprojection=True)
    total = float(whole["population"].iloc[0])
    assert float(each["population"].sum()) == pytest.approx(total, rel=relative)


def test_the_issue_pair_makes_a_sliver_once_converted() -> None:
    """Show the problem the check must ignore: conversion leaves a thin sliver."""
    converted = transform_geometries(
        list(the_issue_pair().geometry),
        source_crs="EPSG:4326",
        target_crs="EPSG:3035",
        tolerance=1_000.0,
        max_segment_length=10_000.0,
    )
    assert shapely.area(shapely.intersection(*converted)) > 0


def test_neighbors_are_accepted_after_conversion(tmp_path: Path) -> None:
    """The issue's two neighbors pass by default, and their parts add up."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3035",
        bounds=(9, 48, 13, 52),
        cell=10_000,
    )

    assert_adds_up(the_issue_pair(), population)


def test_neighbors_drawn_in_opposite_directions_are_accepted(tmp_path: Path) -> None:
    """Reversing one shape's ring does not change the result."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3035",
        bounds=(9, 48, 13, 52),
        cell=10_000,
    )
    parts = the_issue_pair()
    parts.loc[1, "geometry"] = shapely.reverse(parts.geometry.iloc[1])

    assert_adds_up(parts, population)


def test_a_narrow_real_overlap_is_still_refused(tmp_path: Path) -> None:
    """A strip about 15 meters wide is a real overlap, not rounding."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3035",
        bounds=(9, 48, 13, 52),
        cell=10_000,
    )
    strip = 15 / 111_000
    parts = gpd.GeoDataFrame(
        geometry=[box(10, 49, 12, 50), box(10, 50 - strip, 12, 51)], crs="EPSG:4326"
    )

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_reprojection=True)


def test_a_slanted_shared_edge_with_extra_points_is_accepted(tmp_path: Path) -> None:
    """Extra points on one side of a slanted edge leave only rounding error."""
    population = write_grid(
        tmp_path / "population.tif", crs="EPSG:4326", bounds=(0, 0, 3, 3), cell=0.5
    )
    # Seven equal steps from (0.1, 0.3) to (2.3, 2.6). Rounding puts the middle
    # points a hair off the straight line, so the two shapes share a tiny area.
    edge = [(0.1 + (2.3 - 0.1) * k / 7, 0.3 + (2.6 - 0.3) * k / 7) for k in range(8)]
    left = Polygon([edge[0], edge[-1], (0.05, 2.95)])
    right = Polygon([*edge, (2.95, 0.05)])
    assert shapely.area(shapely.intersection(left, right)) > 0
    parts = gpd.GeoDataFrame(geometry=[left, right], crs="EPSG:4326")

    result = assign_population(parts, population)

    # Compare with the clean outline of both halves. Merging the halves with
    # union_all would leave hair-thin holes along the slanted edge.
    outline = Polygon([edge[0], (2.95, 0.05), edge[-1], (0.05, 2.95)])
    whole = gpd.GeoDataFrame(geometry=[outline], crs="EPSG:4326")
    total = float(assign_population(whole, population)["population"].iloc[0])
    assert float(result["population"].sum()) == pytest.approx(total, rel=1e-6)


def test_census_states_are_accepted_in_mollweide(tmp_path: Path) -> None:
    """Census state outlines converted to Mollweide no longer count as overlaps.

    On a 1 km grid, converting California, Arizona and Nevada leaves slivers
    along their shared borders, as it did for the docs example with GHS-POP.
    """
    states = gpd.read_file(STATES)
    population = write_grid(
        tmp_path / "population.tif",
        crs="ESRI:54009",
        bounds=tuple(states.total_bounds),
        cell=1_000,
    )

    assert_adds_up(states, population)


def the_issue_pair_flipped() -> gpd.GeoDataFrame:
    """Return the issue's neighbors with the extra point on the southern shape.

    Returns:
        geopandas.GeoDataFrame: Two shapes that share one edge, in EPSG:4326.

    Examples:
        >>> len(the_issue_pair_flipped())
        2
    """
    return gpd.GeoDataFrame(
        geometry=[
            Polygon([(10, 49), (12, 49), (12, 50), (10.31, 50), (10, 50)]),
            box(10, 50, 12, 51),
        ],
        crs="EPSG:4326",
    )


@pytest.mark.parametrize("pair", [the_issue_pair, the_issue_pair_flipped])
def test_people_along_the_border_differ_only_by_the_slivers_and_gaps(
    tmp_path: Path, pair
) -> None:
    """Bound the difference when people crowd the shared edge.

    Converting each neighbor on its own can bend their shared edge apart, which
    leaves a sliver counted twice or a gap counted by neither. Whichever shape
    holds the extra point decides which one. With every person in the cell at the
    border, the parts can differ from their union by at most the people in the
    slivers and gaps inside that cell.
    """
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3035",
        bounds=(9, 48, 13, 52),
        cell=10_000,
    )
    parts = pair()
    union = gpd.GeoDataFrame(geometry=[parts.union_all()], crs=parts.crs)

    def converted(shapes: gpd.GeoDataFrame) -> list:
        return transform_geometries(
            list(shapes.geometry),
            source_crs="EPSG:4326",
            target_crs="EPSG:3035",
            tolerance=1_000.0,
            max_segment_length=10_000.0,
        )

    first, second = converted(parts)
    (whole_shape,) = converted(union)
    sliver = shapely.intersection(first, second)
    gap = shapely.symmetric_difference(whole_shape, shapely.union(first, second))
    with rasterio.open(population, "r+") as dataset:
        border = shapely.union(sliver, gap)
        row, column = dataset.index(*shapely.centroid(border).coords[0])
        values = np.zeros((dataset.height, dataset.width))
        values[row, column] = 100_000.0
        dataset.write(values, 1)
        west, north = dataset.xy(row, column, offset="ul")
        cell = box(west, north - 10_000, west + 10_000, north)

    each = assign_population(parts, population, allow_reprojection=True)
    whole = assign_population(union, population, allow_reprojection=True)

    difference = abs(float(each["population"].sum() - whole["population"].iloc[0]))
    in_cell = shapely.area(shapely.intersection(sliver, cell)) + shapely.area(
        shapely.intersection(gap, cell)
    )
    assert difference > 0
    assert difference <= 100_000.0 * in_cell / 10_000**2 * 1.01


@pytest.mark.parametrize("size", [(1.0, 1.0), (0.002, 0.06)])
def test_longitudes_that_land_on_the_same_place_are_refused(
    tmp_path: Path, size: tuple[float, float]
) -> None:
    """Longitudes -10 and 350 are one place once converted, so they overlap.

    The small copy is narrower than the allowance for conversion slivers, but
    the two shapes never touched as drawn, so no allowance applies.
    """
    width, height = size
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3857",
        bounds=(-10, 0, -10 + width, height),
        cell=10_000,
    )
    parts = gpd.GeoDataFrame(
        geometry=[box(-10, 0, -10 + width, height), box(350, 0, 350 + width, height)],
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_reprojection=True)


def test_a_small_overlap_between_huge_shapes_is_refused(tmp_path: Path) -> None:
    """A 20 meter square shared by two huge features is still an overlap."""
    population = write_population_square(tmp_path / "population.tif")
    shared = box(0, 0, 20, 20)
    first = shapely.MultiPolygon([box(-2e6, -2e6, -1e6, -1e6), shared])
    second = shapely.MultiPolygon([box(1e6, 1e6, 2e6, 2e6), shared])
    parts = gpd.GeoDataFrame(geometry=[first, second], crs="EPSG:3857")

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_partial_coverage=True)


def write_population_square(path: Path) -> Path:
    """Write one 20 meter EPSG:3857 cell holding 1,000 people at the origin.

    Args:
        path: Where to write the GeoTIFF.

    Returns:
        Path: The path that was written.

    Examples:
        >>> write_population_square(Path("p.tif"))  # doctest: +SKIP
    """
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="float64",
        crs="EPSG:3857",
        transform=from_origin(0, 20, 20, 20),
        nodata=-9999,
    ) as dataset:
        dataset.write(np.full((1, 1), 1_000.0), 1)
    return path


def test_a_thin_overlap_far_from_the_origin_is_refused(tmp_path: Path) -> None:
    """A 1 cm strip shared by boxes 10,000 km east is still an overlap.

    The rounding allowance grows with the size of the coordinates, but stays far
    below a centimeter there.
    """
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3857",
        bounds=(89, -1, 91, 1),
        cell=10_000,
    )
    parts = gpd.GeoDataFrame(
        geometry=[
            box(10_000_000, 0, 10_010_000, 1),
            box(10_000_000, 0.99, 10_010_000, 2),
        ],
        crs="EPSG:3857",
    )

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population)


def test_a_duplicate_with_a_thin_spur_is_refused(tmp_path: Path) -> None:
    """A thin spur cannot hide a wide shared square in the same polygon."""
    population = write_population_square(tmp_path / "population.tif")
    spur = box(20, 9.99995, 1_000_020, 10.00005)
    shape = shapely.union(box(0, 0, 20, 20), spur)
    parts = gpd.GeoDataFrame(geometry=[shape, shape], crs="EPSG:3857")

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_partial_coverage=True)


@pytest.mark.parametrize("touching", [False, True])
def test_a_small_longitude_alias_is_refused(tmp_path: Path, touching: bool) -> None:
    """Tiny copies at longitudes -10 and 350 overlap, even with touching parts.

    With ``touching``, each feature also holds a one degree square, and those
    squares share an edge, so the two features touch somewhere else as drawn.
    """
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3857",
        bounds=(-12, 0, -9, 2),
        cell=1_000,
    )
    first = box(-10, 0, -9.9999, 0.0001)
    second = box(350, 0, 350.0001, 0.0001)
    if touching:
        first = shapely.MultiPolygon([first, box(-12, 1, -11, 2)])
        second = shapely.MultiPolygon([second, box(-11, 1, -10, 2)])
    parts = gpd.GeoDataFrame(geometry=[first, second], crs="EPSG:4326")

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(
            parts, population, allow_reprojection=True, allow_partial_coverage=True
        )


def test_a_copy_two_turns_away_is_refused(tmp_path: Path) -> None:
    """Longitudes -370 and 350 land on the same place once converted."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3857",
        bounds=(-10, 0, -9.998, 0.06),
        cell=10_000,
    )
    parts = gpd.GeoDataFrame(
        geometry=[box(-370, 0, -369.998, 0.06), box(350, 0, 350.002, 0.06)],
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_reprojection=True)


def test_a_projected_copy_one_world_away_is_refused(tmp_path: Path) -> None:
    """Web Mercator boxes one world-width apart land on the same longitudes."""
    x, _ = Transformer.from_crs(4326, 3857, always_xy=True).transform(-10, 0)
    world = 2 * math.pi * 6_378_137
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:4326",
        bounds=(-10.01, -0.01, -9.91, 0.09),
        cell=0.1,
    )
    parts = gpd.GeoDataFrame(
        geometry=[box(x, 0, x + 200, 6_000), box(x + world, 0, x + world + 200, 6_000)],
        crs="EPSG:3857",
    )

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_reprojection=True)


def test_touching_bands_that_wrap_onto_each_other_are_refused(tmp_path: Path) -> None:
    """Shapes that touch at one edge can still overlap far from it.

    Two thin Web Mercator bands at 80 degrees north meet at longitude 0. Each
    spans 240 degrees, so in a polar projection they wrap around the pole and
    overlap near the antimeridian. Only overlap near the shared edge is a
    conversion sliver.
    """
    y = Transformer.from_crs(4326, 3857, always_xy=True).transform(0, 80)[1]

    def band(west: int, east: int) -> Polygon:
        xs = [lon * math.pi / 180 * 6_378_137 for lon in range(west, east + 1, 10)]
        return Polygon([(x, y) for x in xs] + [(x, y + 1_000) for x in reversed(xs)])

    population = tmp_path / "population.tif"
    with rasterio.open(
        population,
        "w",
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="float64",
        crs="EPSG:3413",
        transform=from_origin(-1_500_000, 1_500_000, 3_000_000, 3_000_000),
        nodata=-9999,
    ) as dataset:
        dataset.write(np.full((1, 1), 100_000.0), 1)
    parts = gpd.GeoDataFrame(geometry=[band(-240, 0), band(0, 240)], crs="EPSG:3857")

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_reprojection=True)
