"""Tests for the distance-based coverage tolerance at the edge of a world grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import Affine, from_origin
from shapely.geometry import box

import population_exposure as pe
from population_exposure import PartialCoverageError
from population_exposure._coverage import COVERAGE_TOLERANCE, RasterCoverage

if TYPE_CHECKING:
    from pathlib import Path

CELL = 10.0
EAST_GAP = 1.4e-8  # what the LandScan file stops short of +180 degrees
SOUTH_GAP = 7e-10  # what the LandScan file stops short of -90 degrees
FRACTION = "population_coverage_fraction"
COMPLETE = "population_coverage_complete"


def write_world(
    path: Path,
    *,
    east_gap: float = EAST_GAP,
    south_gap: float = SOUTH_GAP,
) -> Path:
    """Write a coarse world grid that stops a hair short of 180 and -90.

    Args:
        path: Where to write the raster.
        east_gap: How far the grid stops short of +180 degrees.
        south_gap: How far the grid stops short of -90 degrees.

    Returns:
        pathlib.Path: The raster path.

    Examples:
        >>> write_world(tmp_path / "world.tif")  # doctest: +SKIP
    """
    width, height = 36, 18
    transform = from_origin(
        -180.0,
        90.0,
        (360.0 - east_gap) / width,
        (180.0 - south_gap) / height,
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float64",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999,
    ) as dataset:
        dataset.write(np.ones((1, height, width)))
    return path


def write_corner_footprint(path: Path) -> Path:
    """Write a small footprint grid that reaches exactly to +180 and -90.

    Args:
        path: Where to write the raster.

    Returns:
        pathlib.Path: The raster path.

    Examples:
        >>> write_corner_footprint(tmp_path / "footprint.tif")  # doctest: +SKIP
    """
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=from_origin(160.0, -70.0, CELL, CELL),
        nodata=-1,
    ) as dataset:
        dataset.write(np.ones((1, 2, 2), dtype="int16"))
    return path


def test_vector_at_the_world_edge_is_covered(tmp_path: Path) -> None:
    population = write_world(tmp_path / "world.tif")
    footprint = gpd.GeoDataFrame(geometry=[box(160, -90, 180, -70)], crs="EPSG:4326")

    result = pe.assign_population(footprint, population)
    allowed = pe.assign_population(footprint, population, allow_partial_coverage=True)

    assert result["population"].iloc[0] == pytest.approx(allowed["population"].iloc[0])
    assert allowed[COMPLETE].iloc[0]
    assert allowed[FRACTION].iloc[0] == 1.0
    assert allowed["population_data_complete"].iloc[0]


def test_raster_at_the_world_edge_is_covered(tmp_path: Path) -> None:
    population = write_world(tmp_path / "world.tif")
    footprint = write_corner_footprint(tmp_path / "footprint.tif")

    result = pe.assign_population(footprint, population)

    assert result.attrs["population_assignment"]["population_coverage_complete"]
    assert result.attrs["population_assignment"]["population_coverage_fraction"] == 1.0
    assert result.attrs["population_assignment"]["population_data_complete"]


def test_vector_past_the_edge_by_a_real_amount_is_refused(tmp_path: Path) -> None:
    population = write_world(tmp_path / "world.tif")
    # One hundredth of a cell past the east edge is real, not rounding.
    footprint = gpd.GeoDataFrame(
        geometry=[box(160, -90, 180 + 0.01 * CELL, -70)], crs="EPSG:4326"
    )

    with pytest.raises(PartialCoverageError) as error:
        pe.assign_population(footprint, population)
    assert "past the east edge" in str(error.value)

    allowed = pe.assign_population(footprint, population, allow_partial_coverage=True)
    assert not allowed[COMPLETE].iloc[0]
    assert allowed[FRACTION].iloc[0] < 1.0


def test_message_shows_enough_digits_and_the_missing_distance(tmp_path: Path) -> None:
    population = write_world(tmp_path / "world.tif")
    overhang = 2e-3
    footprint = gpd.GeoDataFrame(
        geometry=[box(160, -90, 180 + overhang, -70)], crs="EPSG:4326"
    )

    with pytest.raises(PartialCoverageError) as error:
        pe.assign_population(footprint, population)

    message = str(error.value)
    assert "100.0%" not in message
    assert "99.99" in message
    assert "degrees past the east edge" in message
    assert "0.002 degrees" in message


def test_raster_past_the_edge_by_a_real_amount_is_refused(tmp_path: Path) -> None:
    population = write_world(tmp_path / "world.tif", east_gap=0.5)

    with pytest.raises(PartialCoverageError) as error:
        pe.assign_population(
            write_corner_footprint(tmp_path / "footprint.tif"), population
        )
    assert "degrees past the east edge" in str(error.value)

    allowed = pe.assign_population(
        write_corner_footprint(tmp_path / "footprint2.tif"),
        population,
        allow_partial_coverage=True,
    )
    assert not allowed.attrs["population_assignment"]["population_coverage_complete"]
    assert allowed.attrs["population_assignment"]["population_coverage_fraction"] < 1.0


def test_format_percent_never_shows_a_refused_share_as_one_hundred() -> None:
    assert RasterCoverage.format_percent(0.5) == "50.0%"
    assert RasterCoverage.format_percent(1.0) == "100.0%"
    assert RasterCoverage.format_percent(1 - 1e-7) == "99.99999%"
    assert RasterCoverage.format_percent(float(np.nextafter(1.0, 0.0))) != "100.0%"


@settings(max_examples=40, deadline=None)
@given(
    gap=st.floats(min_value=1e-12, max_value=5 * CELL, allow_nan=False),
    side=st.sampled_from(["east", "south"]),
)
def test_gaps_under_the_tolerance_pass_and_gaps_over_fail(
    gap: float,
    side: str,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A footprint reaching past the grid passes only if the gap is a tiny distance."""
    allowed = COVERAGE_TOLERANCE * CELL
    if 0.5 * allowed < gap < 2 * allowed:
        return  # too close to the line to judge without rounding trouble
    path = (
        write_world(tmp_path_factory.mktemp("world"), east_gap=0.0, south_gap=0.0)
        if False
        else None
    )
    assert path is None
    with rasterio.MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            height=18,
            width=36,
            count=1,
            dtype="float64",
            crs="EPSG:4326",
            transform=Affine(CELL, 0, -180, 0, -CELL, 90),
        ) as dataset:
            dataset.write(np.ones((1, 18, 36)))
        with memory.open() as dataset:
            footprint = box(160, -90, 180, -70)
            if side == "east":
                footprint = box(160, -90, 180 + gap, -70)
            else:
                footprint = box(160, -90 - gap, 180, -70)
            covered = RasterCoverage(dataset).covered(
                np.asarray([footprint], dtype=object)
            )[0]
    assert bool(covered) == (gap <= allowed)


def test_shape_wholly_outside_the_edge_is_not_forgiven(tmp_path: Path) -> None:
    population = write_world(tmp_path / "world.tif")
    # Past the east edge by 0.0002 degrees: inside the allowance, but with no
    # area on the raster at all.
    outside = box(180.0002, -80, 180.0005, -70)

    with rasterio.open(population) as dataset:
        covered = RasterCoverage(dataset).covered(np.asarray([outside], dtype=object))[
            0
        ]
    assert not covered

    footprint = gpd.GeoDataFrame(geometry=[outside], crs="EPSG:4326")
    with pytest.raises(PartialCoverageError):
        pe.assign_population(footprint, population)


def test_incomplete_raster_message_never_says_one_hundred_percent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    population = write_world(tmp_path / "world.tif")
    # Pretend the allowance does not apply, with a footprint whose share rounds
    # to exactly 1. The message must still not claim 100.0%.
    monkeypatch.setattr(
        RasterCoverage,
        "covered",
        lambda self, geometries: np.zeros(len(geometries), dtype=bool),
    )
    with rasterio.open(population) as dataset:
        with pytest.raises(PartialCoverageError) as error:
            RasterCoverage(dataset).require_covered(
                box(0, 0, 10, 10), allow_partial_coverage=False
            )
    assert "100.0%" not in str(error.value)


def write_half_empty(path: Path) -> Path:
    """Write a 2 by 1 raster of one-degree cells: people on the left, no data on the right.

    Args:
        path: Where to write the raster.

    Returns:
        pathlib.Path: The raster path.

    Examples:
        >>> write_half_empty(tmp_path / "half.tif")  # doctest: +SKIP
    """
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=2,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0.0, 1.0, 1.0, 1.0),
        nodata=-1,
    ) as dataset:
        dataset.write(np.array([[10.0, -1.0]], dtype="float32"), 1)
    return path


@pytest.mark.parametrize(
    ("sliver", "complete"),
    [(5e-4, True), (5e-3, False)],
)
def test_vector_missing_area_is_judged_in_source_pixels(
    tmp_path: Path, sliver: float, complete: bool
) -> None:
    """Missing area under 0.001 of one source pixel is noise, over it is a real gap."""
    path = write_half_empty(tmp_path / "half.tif")
    shape = gpd.GeoDataFrame(
        geometry=[box(0.0, 0.0, 1.0 + sliver, 1.0)], crs="EPSG:4326"
    )

    result = pe.assign_population(shape, path)

    assert result["population_data_complete"].tolist() == [complete]
    fraction = result["population_data_fraction"].iloc[0]
    assert bool(fraction == 1.0) is complete
    assert fraction >= 1 / (1 + sliver) - 1e-12


@pytest.mark.parametrize("pixel", [1.0, 1000.0])
def test_the_tolerance_is_the_same_at_any_pixel_size(
    tmp_path: Path, pixel: float
) -> None:
    """One thousandth of a source pixel is the line, whatever the pixel measures."""
    path = tmp_path / "one.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_origin(0.0, pixel, pixel, pixel),
    ) as dataset:
        dataset.write(np.array([[1.0]], dtype="float32"), 1)
    shape = np.asarray([box(0.0, 0.0, pixel, pixel)], dtype=object)
    with rasterio.open(path) as raster:
        coverage = RasterCoverage(raster)
        almost = np.array([1.0 - 5e-4])
        short = np.array([1.0 - 5e-3])
        assert coverage.data_complete(almost, shape).tolist() == [True]
        assert coverage.data_complete(short, shape).tolist() == [False]
