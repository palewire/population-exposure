"""Footprint grids that are shifted from the population grid get exact cell counts."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from exactextract import exact_extract
from rasterio.transform import from_origin
from shapely.geometry import box

import population_exposure as pe
from population_exposure import _blocks
from population_exposure._blocks import ShiftedPopulation, grids_are_aligned
from tests.test_raster import write_raster

if TYPE_CHECKING:
    from pathlib import Path

_CELL = 1000.0
_ORIGIN_X = 500_000.0
_ORIGIN_Y = 6_000_000.0


def _expected_counts(
    population: Path, rows: int, columns: int, size: float, west: float, north: float
) -> np.ndarray:
    """Measure the population under each footprint cell with exactextract.

    Args:
        population: The population GeoTIFF.
        rows: Number of footprint rows.
        columns: Number of footprint columns.
        size: Footprint cell size in meters.
        west: West edge of the footprint grid.
        north: North edge of the footprint grid.

    Returns:
        Expected population counts in the shape of the footprint grid.

    Examples:
        Used by the tests in this file.
    """
    cells = [
        box(
            west + column * size,
            north - (row + 1) * size,
            west + (column + 1) * size,
            north - row * size,
        )
        for row in range(rows)
        for column in range(columns)
    ]
    frame = gpd.GeoDataFrame({"id": range(len(cells))}, geometry=cells, crs=3857)
    summary = exact_extract(
        str(population), frame, ["sum"], include_cols="id", output="pandas"
    )
    return (
        summary.assign(id=summary["id"].astype(int))
        .sort_values("id")["sum"]
        .to_numpy()
        .reshape(rows, columns)
    )


@pytest.mark.parametrize("size", [130.0, 200.0, 370.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shifted_fine_footprint_matches_exactextract(
    tmp_path: Path, size: float, seed: int
) -> None:
    """Every footprint cell gets what exactextract measures on a shifted finer grid.

    Args:
        tmp_path: Directory for the rasters.
        size: Footprint cell size in meters.
        seed: Seed for the random population and shift.

    Examples:
        Run with ``pytest tests/test_shifted_grids.py -k shifted_fine``.
    """
    rng = np.random.default_rng(seed)
    population = write_raster(
        tmp_path / "population.tif",
        rng.gamma(2.0, 100.0, size=(8, 8)),
        transform=from_origin(_ORIGIN_X, _ORIGIN_Y, _CELL, _CELL),
        nodata=-9999.0,
    )
    shift_x, shift_y = rng.uniform(0, _CELL, size=2)
    west = _ORIGIN_X + 1000 + shift_x
    north = _ORIGIN_Y - 1000 - shift_y
    rows = columns = int(3000 // size)
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((rows, columns)),
        transform=from_origin(west, north, size, size),
        nodata=-9999.0,
    )

    result = pe.assign_population(footprint, population)

    assert result.attrs["population_assignment"]["method"] == (
        "raster_source_cell_overlap"
    )
    expected = _expected_counts(population, rows, columns, size, west, north)
    np.testing.assert_allclose(result["population"].to_numpy(), expected, rtol=1e-6)


def test_four_small_cells_on_uniform_density_get_forty_each(tmp_path: Path) -> None:
    """Four 200 m cells inside uniform 1,000 m cells hold 40 people each.

    Args:
        tmp_path: Directory for the rasters.

    Examples:
        Run with ``pytest tests/test_shifted_grids.py -k forty``.
    """
    population = write_raster(
        tmp_path / "population.tif",
        np.full((4, 4), 1000.0),
        transform=from_origin(_ORIGIN_X, _ORIGIN_Y, _CELL, _CELL),
        nodata=-9999.0,
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((2, 2)),
        transform=from_origin(_ORIGIN_X + 1230.0, _ORIGIN_Y - 1470.0, 200.0, 200.0),
        nodata=-9999.0,
    )

    result = pe.assign_population(footprint, population)

    np.testing.assert_allclose(result["population"].to_numpy(), 40.0, rtol=1e-6)


def test_aligned_grid_keeps_the_fast_path_and_matches(tmp_path: Path) -> None:
    """A footprint of whole population cells on cell edges still matches exactextract.

    Args:
        tmp_path: Directory for the rasters.

    Examples:
        Run with ``pytest tests/test_shifted_grids.py -k aligned_grid``.
    """
    rng = np.random.default_rng(7)
    population = write_raster(
        tmp_path / "population.tif",
        rng.gamma(2.0, 100.0, size=(8, 8)),
        transform=from_origin(_ORIGIN_X, _ORIGIN_Y, _CELL, _CELL),
        nodata=-9999.0,
    )
    west, north = _ORIGIN_X + 1000.0, _ORIGIN_Y - 2000.0
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((3, 3)),
        transform=from_origin(west, north, 2000.0, 2000.0),
        nodata=-9999.0,
    )

    result = pe.assign_population(footprint, population)

    assert result.attrs["population_assignment"]["method"] == "raster_sum_resampling"
    expected = _expected_counts(population, 3, 3, 2000.0, west, north)
    np.testing.assert_allclose(result["population"].to_numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("size", "west", "north", "aligned"),
    [
        (1000.0, 501_000.0, 5_999_000.0, True),
        (3000.0, 502_000.0, 5_998_000.0, True),
        (1000.0, 501_000.5, 5_999_000.0, False),
        (1000.0, 501_000.0, 5_999_000.5, False),
        (1500.0, 501_000.0, 5_999_000.0, False),
        (500.0, 501_000.0, 5_999_000.0, False),
    ],
)
def test_grids_are_aligned_rule(
    size: float, west: float, north: float, aligned: bool
) -> None:
    """Whole-multiple cells starting on population cell edges count as aligned.

    Args:
        size: Footprint cell size in meters.
        west: West edge of the footprint grid.
        north: North edge of the footprint grid.
        aligned: The expected answer.

    Examples:
        Run with ``pytest tests/test_shifted_grids.py -k aligned_rule``.
    """
    population = from_origin(_ORIGIN_X, _ORIGIN_Y, _CELL, _CELL)
    footprint = from_origin(west, north, size, size)
    assert grids_are_aligned(population, footprint) is aligned


def test_shifted_grid_keeps_missing_population_missing(tmp_path: Path) -> None:
    """A footprint cell over only no-data stays NaN; a partly covered one keeps its sum.

    Args:
        tmp_path: Directory for the rasters.
    """
    values = np.array([[-9999.0, 100.0], [-9999.0, 100.0]])
    population = write_raster(
        tmp_path / "population.tif",
        values,
        transform=from_origin(_ORIGIN_X, _ORIGIN_Y, _CELL, _CELL),
    )
    # Four 400 m cells per row, starting 100 m into the no-data column.
    size, west = 400.0, _ORIGIN_X + 100.0
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((2, 4)),
        transform=from_origin(west, _ORIGIN_Y, size, size),
    )

    result = pe.assign_population(
        footprint, population, allow_missing_population_data=True
    )
    counts = result["population"].to_numpy()

    np.testing.assert_array_equal(np.isnan(counts[:, :2]), True)
    # The third cell spans 900 to 1,300 m: 300 m of the column with people.
    np.testing.assert_allclose(counts[:, 2], 100.0 * 0.3 * 0.4)
    np.testing.assert_allclose(counts[:, 3], 100.0 * 0.4 * 0.4)


def test_coarse_shifted_cells_read_bounded_source_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coarse cells combine several source reads and retain their data support.

    Args:
        tmp_path: Directory for the synthetic population raster.
        monkeypatch: Forces source reads smaller than one footprint cell.

    Examples:
        Run with ``pytest tests/test_shifted_grids.py -k bounded_source_tiles``.
    """
    nodata = -9999
    values = np.arange(17 * 18, dtype="int16").reshape(17, 18)
    values[:6, :6] = nodata
    values[1:9, 7:9] = nodata
    values[:6, 11:] = 0
    source = write_raster(
        tmp_path / "population.tif",
        values,
        transform=from_origin(0, 17, 1, 1),
        nodata=nodata,
    )
    west, north, size = 0.125, 16.75, 5.5
    footprint = from_origin(west, north, size, size)
    shape = (2, 3)
    limit = 3
    monkeypatch.setattr(_blocks, "_SHIFTED_SOURCE_SIDE", limit)

    with rasterio.open(source) as reader:
        tracked = Mock(
            wraps=reader,
            transform=reader.transform,
            width=reader.width,
            height=reader.height,
        )
        counts = ShiftedPopulation(tracked, footprint).read_grid(shape)

    windows = [call.kwargs["window"] for call in tracked.read.call_args_list]
    assert len(windows) > np.prod(shape)
    assert all(0 < window.width <= limit for window in windows)
    assert all(0 < window.height <= limit for window in windows)

    expected = np.full(shape, np.nan)
    for row, column in np.ndindex(shape):
        target = box(
            west + column * size,
            north - (row + 1) * size,
            west + (column + 1) * size,
            north - row * size,
        )
        parts = []
        for raster_row, raster_column in np.ndindex(values.shape):
            if values[raster_row, raster_column] == nodata:
                continue
            pixel = box(
                raster_column, 16 - raster_row, raster_column + 1, 17 - raster_row
            )
            area = target.intersection(pixel).area
            if area > 0:
                parts.append(area * values[raster_row, raster_column])
        if parts:
            expected[row, column] = sum(parts)

    assert np.isnan(counts[0, 0])
    assert counts[0, 2] == 0
    np.testing.assert_allclose(counts, expected, rtol=1e-12)


def test_world_scale_shifted_cell_does_not_request_its_whole_source() -> None:
    """Inspect the first read without creating the world-size raster.

    Examples:
        Run with ``pytest tests/test_shifted_grids.py -k world_scale``.
    """
    source = Mock(
        transform=from_origin(-180, 90, 1 / 120, 1 / 120),
        width=43_200,
        height=21_600,
    )
    # Stop before any source pixels are allocated.
    source.read.side_effect = StopIteration
    footprint = from_origin(-170.123, 70.321, 80, 80)

    with pytest.raises(StopIteration):
        ShiftedPopulation(source, footprint).read_grid((1, 1))

    window = source.read.call_args.kwargs["window"]
    assert window.width == window.height == _blocks._SHIFTED_SOURCE_SIDE
