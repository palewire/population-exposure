"""Show how long square edges drift when converted into World Mollweide.

A quarter-degree square near Council Bluffs, Iowa, is cut in two by a wiggly
east-west line. Both halves and the whole square are counted against a
synthetic population raster in World Mollweide (ESRI:54009) with 1 km cells
and a dense "city" strip along the square's west side.

The package already adds points to an edge when the converted edge strays
more than a tenth of a population cell (100 m here) from the true curve.
A 28 km north-south side bows only about 17 m in Mollweide, so no points
are added, and the whole square and its two halves draw that side
differently. The halves then do not add up to the whole.

The script prints the totals four ways:

1. As the package works today.
2. With every edge first cut into 0.001-degree pieces (``shapely.segmentize``).
3. With the package's allowance tightened from 1/10 to 1/1000 of a cell.
4. With a very fine 0.00005-degree cut, as the best answer we can get.

Nothing is downloaded. Run it with:

    uv run --no-env-file python scripts/reproduce_long_edge_drift.py
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

import population_exposure as pe
from population_exposure import _crs

if TYPE_CHECKING:
    from collections.abc import Generator

MOLLWEIDE = "ESRI:54009"
WEST, SOUTH, EAST, NORTH = -96.0, 41.0, -95.75, 41.25
CELL = 1_000.0


def write_population(path: Path) -> Path:
    """Write a 1 km Mollweide raster with a dense strip near the square's west side.

    Args:
        path: Where to write the GeoTIFF.

    Returns:
        Path: The same path, for convenience.

    Examples:
        >>> write_population(Path("population.tif"))  # doctest: +SKIP
        PosixPath('population.tif')
    """
    to_moll = Transformer.from_crs("EPSG:4326", MOLLWEIDE, always_xy=True)
    xs, ys = to_moll.transform(
        [WEST - 0.1, EAST + 0.1, WEST - 0.1, EAST + 0.1],
        [SOUTH - 0.1, SOUTH - 0.1, NORTH + 0.1, NORTH + 0.1],
    )
    left = np.floor(min(xs) / CELL) * CELL
    top = np.ceil(max(ys) / CELL) * CELL
    width = int(np.ceil((max(xs) - left) / CELL))
    height = int(np.ceil((top - min(ys)) / CELL))
    transform = from_origin(left, top, CELL, CELL)

    # Cell centers back in longitude and latitude, to place the "city".
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    to_lonlat = Transformer.from_crs(MOLLWEIDE, "EPSG:4326", always_xy=True)
    lon, lat = to_lonlat.transform(left + cols * CELL, top - rows * CELL)
    rng = np.random.default_rng(42)
    values = rng.uniform(20, 80, size=(height, width))  # countryside
    city = np.abs(lon - WEST) < 0.03  # a strip about 2.5 km either side of the edge
    values[city] += 3_000
    values[lat > NORTH - 0.05] += 1_500  # a denser northern half, so drift is lopsided

    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": "float64",
        "crs": MOLLWEIDE,
        "transform": transform,
        "nodata": -1.0,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values, 1)
    return path


def pieces() -> tuple[shapely.Polygon, list[shapely.Polygon]]:
    """Return the whole square and the two halves left by a wiggly east-west cut.

    Returns:
        tuple: The whole square, then a list of the southern and northern halves.

    Examples:
        >>> whole, halves = pieces()
        >>> len(halves)
        2
    """
    whole = shapely.box(WEST, SOUTH, EAST, NORTH)
    lons = np.linspace(WEST - 0.01, EAST + 0.01, 60)
    lats = 41.15 + 0.03 * np.sin(np.linspace(0, 6 * np.pi, lons.size))
    cut = shapely.LineString(np.column_stack([lons, lats]))
    halves = list(shapely.ops.split(whole, cut).geoms)
    halves.sort(key=lambda shape: shape.centroid.y)
    return whole, halves


@contextmanager
def cell_fraction(value: float) -> Generator[None]:
    """Temporarily change the package's edge allowance, a fraction of one cell.

    Args:
        value: The fraction to use while the block runs.

    Yields:
        None.

    Examples:
        >>> with cell_fraction(0.001):
        ...     _crs._CELL_FRACTION
        0.001
    """
    saved = _crs._CELL_FRACTION
    _crs._CELL_FRACTION = value
    try:
        yield
    finally:
        _crs._CELL_FRACTION = saved


def count(
    shapes: list[shapely.Polygon], population: Path, step: float | None
) -> list[float]:
    """Count people in each shape, optionally cutting edges into pieces first.

    Args:
        shapes: Polygons in longitude and latitude.
        population: The Mollweide population raster.
        step: Longest edge piece in degrees, or None to leave edges alone.

    Returns:
        list[float]: One total for each shape.

    Examples:
        >>> count(
        ...     [shapely.box(0, 0, 1, 1)], Path("population.tif"), None
        ... )  # doctest: +SKIP
        [123.0]
    """
    geometry = list(shapes)
    if step is not None:
        geometry = list(shapely.segmentize(np.array(geometry), max_segment_length=step))
    frame = gpd.GeoDataFrame(geometry=geometry, crs="EPSG:4326")
    result = pe.assign_population(frame, population, allow_reprojection=True)
    return [float(value) for value in result["population"]]


def main() -> None:
    """Print the totals for the whole square and its halves, four ways.

    Examples:
        >>> main()  # doctest: +SKIP
    """
    to_moll = Transformer.from_crs("EPSG:4326", MOLLWEIDE, always_xy=True)
    a = np.array(to_moll.transform(WEST, SOUTH))
    b = np.array(to_moll.transform(WEST, NORTH))
    m = np.array(to_moll.transform(WEST, (SOUTH + NORTH) / 2))
    print(f"West side length in Mollweide: {np.linalg.norm(b - a) / 1000:.1f} km")
    print(
        f"How far the true curve bows from a straight line: {np.linalg.norm(m - (a + b) / 2):.1f} m"
    )
    print(
        f"Package allowance today (1/10 of a {CELL:.0f} m cell): {0.1 * CELL:.0f} m\n"
    )

    whole, halves = pieces()
    with tempfile.TemporaryDirectory() as folder:
        population = write_population(Path(folder) / "population.tif")
        runs: list[tuple[str, float, float | None]] = [
            ("1. Package as it is today", 0.1, None),
            ("2. Edges cut every 0.001 degrees first", 0.1, 0.001),
            ("3. Allowance tightened to 1/1000 cell", 0.001, None),
            ("4. Best answer (0.00005-degree cut)", 0.1, 0.00005),
        ]
        print(
            f"{'Method':42} {'Whole':>10} {'Halves':>10} {'Gap':>8} {'Whole vs best':>14}"
        )
        rows = []
        for label, fraction, step in runs:
            with cell_fraction(fraction):
                (whole_total,) = count([whole], population, step)
                halves_total = sum(count(halves, population, step))
            rows.append((label, whole_total, halves_total))
        best = rows[-1][1]
        for label, whole_total, halves_total in rows:
            print(
                f"{label:42} {whole_total:10.1f} {halves_total:10.1f} "
                f"{halves_total - whole_total:8.1f} {whole_total - best:14.1f}"
            )


if __name__ == "__main__":
    main()
