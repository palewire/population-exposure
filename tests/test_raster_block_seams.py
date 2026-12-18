"""Tests that moving population onto a footprint grid loses nothing at block seams."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from population_exposure.raster import assign_raster_population

if TYPE_CHECKING:
    from pathlib import Path


def write_tiled(
    path: Path, values: np.ndarray, resolution: float, block: int, dtype: str
) -> Path:
    """Write a world-anchored GeoTIFF read in tiles of ``block`` cells."""
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(-180, 90, resolution, resolution),
        tiled=True,
        blockxsize=block,
        blockysize=block,
        nodata=-1,
    ) as dataset:
        dataset.write(values.astype(dtype), 1)
    return path


@pytest.mark.parametrize(
    ("footprint_resolution", "footprint_block"),
    [(0.6, 256), (0.9, 128), (1.5, 64)],
)
def test_every_block_seam_keeps_all_population(
    tmp_path: Path, footprint_resolution: float, footprint_block: int
) -> None:
    """Every person is kept, including those in cells beside block seams."""
    rng = np.random.default_rng(70)
    population_values = rng.integers(1, 1000, size=(600, 1200))
    population = write_tiled(
        tmp_path / "population.tif", population_values, 0.3, 512, "int32"
    )
    width = round(360 / footprint_resolution)
    height = round(180 / footprint_resolution)
    footprint = write_tiled(
        tmp_path / "footprint.tif",
        np.ones((height, width)),
        footprint_resolution,
        footprint_block,
        "float32",
    )

    result = assign_raster_population(
        footprint,
        population,
        population_column="population",
        footprint_band=None,
        conservation_tolerance=1e-12,
        allow_reprojection=False,
        allow_partial_coverage=False,
        allow_missing_population_data=False,
    )

    expected = float(population_values.sum())
    assert result.attrs["population_assignment"]["aligned_total"] == pytest.approx(
        expected, abs=1
    )

    # Check each column of the finished grid, so a person lost at a block seam
    # shows up in the column where it happened.
    columns = np.nansum(result["population"].to_numpy(), axis=0)
    ratio = round(footprint_resolution / 0.3)
    by_column = population_values.sum(axis=0).reshape(width, ratio).sum(axis=1)
    np.testing.assert_allclose(columns, by_column, atol=1e-3)
    assert columns.sum() == pytest.approx(expected, abs=1)


def write_strips(path: Path, values: np.ndarray, resolution: float) -> Path:
    """Write a world-anchored GeoTIFF stored one row at a time, like GPW."""
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-180, 90, resolution, resolution),
        tiled=False,
        blockysize=1,
        nodata=-1,
    ) as dataset:
        dataset.write(values.astype("float32"), 1)
    return path


def test_a_file_stored_one_row_at_a_time_is_not_read_one_row_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiny source blocks must not mean tiny reads, or the world takes 24 minutes."""
    import population_exposure as pe
    from population_exposure import _blocks

    rng = np.random.default_rng(124)
    values = rng.integers(1, 1000, size=(600, 1200))
    strips = write_strips(tmp_path / "strips.tif", values, 0.3)
    tiles = write_tiled(tmp_path / "tiles.tif", values, 0.3, 256, "float32")

    reads: list[int] = []
    original = _blocks.AlignedPopulation.view

    def counting_reader(*args, **kwargs):
        reads.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_blocks.AlignedPopulation, "view", counting_reader)
    strip_total = pe.assign_population(strips, strips).attrs["population_assignment"][
        "aligned_total"
    ]
    strip_reads = len(reads)
    reads.clear()
    tile_total = pe.assign_population(tiles, tiles).attrs["population_assignment"][
        "aligned_total"
    ]

    assert strip_total == pytest.approx(float(values.sum()))
    assert strip_total == pytest.approx(tile_total)
    assert strip_reads <= 4 * len(reads)
