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
from shapely.geometry import MultiPolygon, Polygon, box

from population_exposure import assign_population
from population_exposure._crs import transform_geometries
from population_exposure._vector_checks import OverlapCheck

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
def test_people_along_the_border_add_up(tmp_path: Path, pair) -> None:
    """Neighbors add up to their union even when people crowd the shared edge.

    Converting each neighbor on its own would bend their shared edge apart,
    leaving a sliver counted twice or a gap counted by neither. Both neighbors
    now carry the same points along the edge, so they meet exactly. Put 100,000
    people in the cell where the edge bends most, with the extra point on
    either side.
    """
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3035",
        bounds=(9, 48, 13, 52),
        cell=10_000,
    )
    parts = pair()
    union = gpd.GeoDataFrame(geometry=[parts.union_all()], crs=parts.crs)
    # Where converting each neighbor on its own would leave a sliver or a gap.
    first, second, whole_shape = transform_geometries(
        [*parts.geometry, union.geometry.iloc[0]],
        source_crs="EPSG:4326",
        target_crs="EPSG:3035",
        tolerance=1_000.0,
        max_segment_length=10_000.0,
    )
    bend = shapely.union(
        shapely.intersection(first, second),
        shapely.symmetric_difference(whole_shape, shapely.union(first, second)),
    )
    with rasterio.open(population, "r+") as dataset:
        row, column = dataset.index(*shapely.centroid(bend).coords[0])
        values = np.zeros((dataset.height, dataset.width))
        values[row, column] = 100_000.0
        dataset.write(values, 1)

    each = assign_population(parts, population, allow_reprojection=True)
    whole = assign_population(union, population, allow_reprojection=True)

    total = float(whole["population"].iloc[0])
    assert total > 0
    assert float(each["population"].sum()) == pytest.approx(total, rel=1e-6)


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


def test_overlap_wider_than_the_rounding_limit_is_refused(tmp_path: Path) -> None:
    """An inward buffer removes half the permitted width from each side."""
    west = 10_000_000
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3857",
        bounds=(89, -1, 91, 1),
        cell=10_000,
    )
    shift = 150 * np.finfo(float).eps * west
    parts = gpd.GeoDataFrame(
        geometry=[box(west - 1, 0, west, 1), box(west - shift, 0, west + 1, 1)],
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


def write_one_cell(path: Path, *, crs: str, bounds: tuple[float, ...]) -> Path:
    """Write a one-cell raster holding 100,000 people.

    Args:
        path: Where to write the GeoTIFF.
        crs: The raster's coordinate system.
        bounds: West, south, east and north edges, in the raster's units.

    Returns:
        Path: The path that was written.

    Examples:
        >>> write_one_cell(  # doctest: +SKIP
        ...     Path("p.tif"), crs="EPSG:3413", bounds=(-1, -1, 1, 1)
        ... )
    """
    west, south, east, north = bounds
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="float64",
        crs=crs,
        transform=from_origin(west, north, east - west, north - south),
        nodata=-9999,
    ) as dataset:
        dataset.write(np.full((1, 1), 100_000.0), 1)
    return path


def polar_band(west: int, east: int, latitude: float, lift: float = 0.0) -> Polygon:
    """Return a 1 km tall Web Mercator band along a line of latitude.

    Args:
        west: West end, in degrees of longitude.
        east: East end, in degrees of longitude.
        latitude: The band's southern edge, in degrees.
        lift: Meters to raise both corners at longitude 0, so a neighbor touches
            this band at a single point.

    Returns:
        Polygon: The band in EPSG:3857.

    Examples:
        >>> polar_band(0, 20, 80).geom_type
        'Polygon'
    """
    y = Transformer.from_crs(4326, 3857, always_xy=True).transform(0, latitude)[1]
    lons = range(west, east + 1, 10)
    bottom = [
        (lon * math.pi / 180 * 6_378_137, y + (lift if lon == 0 else 0)) for lon in lons
    ]
    top = [(x, py + 1_000) for x, py in reversed(bottom)]
    return Polygon(bottom + top)


@pytest.mark.parametrize("point_only", [False, True])
def test_bands_wrapping_near_their_shared_edge_are_refused(
    tmp_path: Path, point_only: bool
) -> None:
    """At 84 degrees, wrapped bands overlap close to the edge they share."""
    population = write_one_cell(
        tmp_path / "population.tif",
        crs="EPSG:3413",
        bounds=(-4_000_000, -4_000_000, 4_000_000, 4_000_000),
    )
    right = polar_band(0, 240, 84, lift=1_000.0 if point_only else 0.0)
    parts = gpd.GeoDataFrame(geometry=[polar_band(-240, 0, 84), right], crs="EPSG:3857")

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_reprojection=True)


@pytest.mark.parametrize(
    ("first", "second", "crs", "bounds"),
    [
        (
            box(-45, 89, 0, 90),
            box(0, 89, 45, 90),
            "EPSG:3413",
            (-500_000, -500_000, 500_000, 500_000),
        ),
        (
            box(178, 0, 180, 1),
            box(178, 1, 180, 2),
            "EPSG:3857",
            (19_600_000, -200_000, 20_600_000, 800_000),
        ),
        (
            box(-180, 0, -178, 1),
            box(-180, 1, -178, 2),
            "EPSG:3857",
            (-20_600_000, -200_000, -19_600_000, 800_000),
        ),
    ],
)
def test_neighbors_at_a_projection_edge_are_accepted(
    tmp_path: Path, first: Polygon, second: Polygon, crs: str, bounds: tuple
) -> None:
    """Neighbors at the pole or at longitude 180 convert and add up."""
    population = write_one_cell(tmp_path / "population.tif", crs=crs, bounds=bounds)
    parts = gpd.GeoDataFrame(geometry=[first, second], crs="EPSG:4326")

    assert_adds_up(parts, population)


def test_neighbors_split_at_the_antimeridian_are_accepted(tmp_path: Path) -> None:
    """Two neighbors that both cross longitude 180 are split, then accepted."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3857",
        bounds=(-180, -5, 180, 5),
        cell=50_000,
    )
    parts = gpd.GeoDataFrame(
        geometry=[
            Polygon([(175, 0), (-175, 0), (-175, 1), (175, 1)]),
            Polygon([(175, 1), (-175, 1), (-175, 2), (175, 2)]),
        ],
        crs="EPSG:4326",
    )

    result = assign_population(
        parts,
        population,
        allow_reprojection=True,
        allow_partial_coverage=True,
        antimeridian="split",
    )

    assert (result["population"] > 0).all()


@pytest.mark.parametrize(
    ("crs", "first", "second"),
    [
        (
            "EPSG:3857",
            box(10_000_000, 0, 10_000_000.00001, 0.00001),
            box(10_000_000, 0, 10_000_000.00001, 0.00001),
        ),
        (
            "+proj=tmerc +lon_0=0 +x_0=1e12 +ellps=WGS84 +units=m +no_defs",
            box(1e12, 0, 1e12 + 1, 1),
            box(1e12, 0, 1e12 + 1, 1),
        ),
    ],
)
def test_tiny_duplicates_far_from_the_origin_are_refused(
    tmp_path: Path, crs: str, first: Polygon, second: Polygon
) -> None:
    """Rounding never forgives a duplicate, however small or far out."""
    west, south, east, north = first.bounds
    population = write_one_cell(
        tmp_path / "population.tif", crs=crs, bounds=(west, south, east, north)
    )
    parts = gpd.GeoDataFrame(geometry=[first, second], crs=crs)

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population)


def test_same_crs_longitude_values_are_not_wrapped(tmp_path: Path) -> None:
    """Without conversion, a shape at longitude 350 is simply off the raster."""
    population = write_grid(
        tmp_path / "population.tif", crs="EPSG:4326", bounds=(-12, -1, -7, 2), cell=1
    )
    parts = gpd.GeoDataFrame(
        geometry=[box(-10, 0, -9, 1), box(350, 0, 351, 1)], crs="EPSG:4326"
    )

    result = assign_population(parts, population, allow_partial_coverage=True)

    assert result["population"].iloc[0] > 0
    assert result["population_coverage_fraction"].iloc[1] == 0


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (box(-10, 0, -9, 1), box(350, 0, 351, 1)),
        (box(-370, 0, -369, 1), box(350, 0, 351, 1)),
        (box(-550, 0, -549, 1), box(530, 0, 531, 1)),
    ],
)
def test_longitude_copies_one_to_three_turns_apart_are_refused(
    tmp_path: Path, first: Polygon, second: Polygon
) -> None:
    """Copies one, two and three turns apart land on one place once converted."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3857",
        bounds=(-180, -2, 180, 2),
        cell=100_000,
    )
    parts = gpd.GeoDataFrame(geometry=[first, second], crs="EPSG:4326")

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(
            parts, population, allow_reprojection=True, allow_partial_coverage=True
        )


def test_a_t_junction_and_a_filled_hole_are_accepted(tmp_path: Path) -> None:
    """A corner on a neighbor's edge, and a shape filling a hole, both add up."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3035",
        bounds=(9, 48, 13, 52),
        cell=10_000,
    )
    ring = Polygon(
        box(10, 49, 12, 51).exterior.coords,
        [box(10.5, 49.5, 11.5, 50.5).exterior.coords],
    )
    parts = gpd.GeoDataFrame(
        geometry=[
            ring,
            box(10.5, 49.5, 11.5, 50.5),
            box(12, 49, 12.5, 50),
            box(12, 50, 12.5, 51),
        ],
        crs="EPSG:4326",
    )

    assert_adds_up(parts, population)


def test_many_duplicates_fail_fast(tmp_path: Path) -> None:
    """300 copies of one box are refused before anything is converted."""
    population = write_grid(
        tmp_path / "population.tif", crs="EPSG:3857", bounds=(0, 0, 1, 1), cell=1_000
    )
    parts = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)] * 300, crs="EPSG:4326")

    with pytest.raises(ValueError, match="row positions 0 and 1"):
        assign_population(parts, population, allow_reprojection=True)


@pytest.mark.parametrize(
    "shape",
    [box(1e7, 0, 1e7 + 1e-7, 1e-7), box(0, 0, 1e6, 0.01)],
    ids=["tiny-far-out", "long-and-thin"],
)
def test_duplicates_are_refused_whatever_their_shape(
    tmp_path: Path, shape: Polygon
) -> None:
    """Two copies of one shape overlap, however small or thin."""
    population = write_one_cell(
        tmp_path / "population.tif", crs="EPSG:3857", bounds=shape.bounds
    )
    parts = gpd.GeoDataFrame(geometry=[shape, shape], crs="EPSG:3857")
    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population)


def test_a_long_thin_real_overlap_is_refused(tmp_path: Path) -> None:
    """A 1 cm strip shared along a 1,000 km edge is a real overlap."""
    population = write_one_cell(
        tmp_path / "population.tif", crs="EPSG:3857", bounds=(0, 0, 1e6, 2)
    )
    parts = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1e6, 1), box(0, 0.99, 1e6, 2)], crs="EPSG:3857"
    )
    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population)


@pytest.mark.parametrize(
    "crossing",
    [
        Polygon([(10.31, 50), (11, 49.5), (11, 50.5)]),
        Polygon([(10.31, 50), (11, 49.9999), (11, 50.0001)]),
        Polygon([(10, 50), (10.31, 50), (11, 50), (11, 51), (10, 51)]),
    ],
    ids=["steep", "shallow", "shared-edge"],
)
def test_allowed_overlaps_leave_each_shape_alone(
    tmp_path: Path, crossing: Polygon
) -> None:
    """With overlaps allowed, no other shape changes how one is converted."""
    population = write_grid(
        tmp_path / "population.tif",
        crs="EPSG:3035",
        bounds=(9, 48, 13, 52),
        cell=10_000,
    )
    with rasterio.open(population, "r+") as dataset:
        values = np.zeros((dataset.height, dataset.width))
        values[24, 9] = 100_000
        dataset.write(values, 1)
    square = box(10, 49, 12, 50)
    options = {"allow_reprojection": True, "allow_overlaps": True}
    alone = assign_population(
        gpd.GeoDataFrame(geometry=[square], crs="EPSG:4326"), population, **options
    )
    both = assign_population(
        gpd.GeoDataFrame(geometry=[square, crossing], crs="EPSG:4326"),
        population,
        **options,
    )
    assert both["population"].iloc[0] == alone["population"].iloc[0]


def test_a_duplicated_part_is_refused(tmp_path: Path) -> None:
    """A part copied into two features overlaps, however small it is."""
    small = box(1e7, 0, 1e7 + 1e-7, 1e-7)
    population = write_one_cell(
        tmp_path / "population.tif", crs="EPSG:3857", bounds=small.bounds
    )
    parts = gpd.GeoDataFrame(
        geometry=[
            MultiPolygon([small, box(1e7 + 10, 10, 1e7 + 11, 11)]),
            MultiPolygon([small, box(1e7 + 12, 10, 1e7 + 13, 11)]),
        ],
        crs="EPSG:3857",
    )
    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(parts, population, allow_partial_coverage=True)


def test_only_shapes_that_touched_may_share_a_rounding_sliver() -> None:
    """After conversion, a sliver counts only between shapes that touched."""
    left = Polygon([(0, 0), (1, 0), (1 + 1e-15, 1), (0, 1)])
    right = box(1, 0, 2, 1)
    assert OverlapCheck([left, right]).first_overlap() is None
    assert OverlapCheck([left, right], frozenset({(0, 1)})).first_overlap() is None
    assert OverlapCheck([left, right], frozenset()).first_overlap() == (0, 1)
