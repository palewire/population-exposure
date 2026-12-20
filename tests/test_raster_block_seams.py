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


@pytest.mark.parametrize("factor", [3, 5, 10])
def test_coarse_footprint_cells_match_a_block_sum_when_blocks_are_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factor: int
) -> None:
    """Cutting blocks to limit memory keeps every cell's count exact."""
    import population_exposure as pe
    from population_exposure import _blocks

    rng = np.random.default_rng(158)
    values = rng.integers(1, 1000, size=(600, 1200))
    population = write_tiled(tmp_path / "population.tif", values, 0.3, 512, "int32")
    shape = (600 // factor, 1200 // factor)
    footprint = write_tiled(
        tmp_path / "footprint.tif", np.ones(shape), 0.3 * factor, 256, "float32"
    )

    views: list[int] = []
    original = _blocks.AlignedPopulation.view

    def counting_view(*args, **kwargs):
        views.append(1)
        return original(*args, **kwargs)

    # A tiny limit forces many cuts on a small test file.
    monkeypatch.setattr(_blocks, "_MOST_SOURCE_CELLS", 400)
    monkeypatch.setattr(_blocks.AlignedPopulation, "view", counting_view)
    result = pe.assign_population(footprint, population)

    expected = values.reshape(shape[0], factor, shape[1], factor).sum(axis=(1, 3))
    np.testing.assert_allclose(result["population"].to_numpy(), expected, atol=1e-6)
    assert len(views) > 1


def test_reprojected_batches_stay_within_the_conservation_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check conservation when the reprojected cells are processed in many batches.

    Args:
        tmp_path: Directory for the population and footprint GeoTIFFs.
        monkeypatch: Sets a small batch size for the footprint cells.

    Examples:
        Run with ``pytest tests/test_raster_block_seams.py -k reprojected_batches``.
    """
    import population_exposure as pe
    from population_exposure import _blocks

    rng = np.random.default_rng(159)
    values = rng.integers(1, 1000, size=(600, 1200))
    population = write_tiled(tmp_path / "population.tif", values, 0.3, 512, "int32")
    footprint = tmp_path / "footprint.tif"
    with rasterio.open(
        footprint,
        "w",
        driver="GTiff",
        height=40,
        width=60,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(-3_000_000, 6_000_000, 100_000, 100_000),
    ) as dataset:
        dataset.write(np.ones((40, 60), dtype="uint8"), 1)

    monkeypatch.setattr(_blocks, "_REPROJECT_BLOCK_SHAPE", (5, 7))
    cut = pe.assign_population(footprint, population, allow_reprojection=True)
    record = cut.attrs["population_assignment"]

    assert record["conservation_relative_difference"] < 1e-3
    assert record["aligned_total"] == pytest.approx(record["covered_total"], rel=1e-3)


def test_pieces_cover_the_block_and_never_cut_one_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pieces add up to the block, and a single cell is kept whole."""
    from rasterio.windows import Window

    from population_exposure import _blocks

    rng = np.random.default_rng(160)
    population = write_tiled(
        tmp_path / "population.tif",
        rng.integers(1, 10, size=(600, 1200)),
        0.3,
        512,
        "int32",
    )
    monkeypatch.setattr(_blocks, "_MOST_SOURCE_CELLS", 400)
    with rasterio.open(population) as reader:
        # Each footprint cell is 3 degrees, so it covers 10 by 10 population cells.
        aligned = _blocks.AlignedPopulation(
            reader, reader.crs, from_origin(-180, 90, 3.0, 3.0)
        )
        pieces = list(aligned.pieces(Window(0, 0, 37, 23)))
        assert len(pieces) > 1
        assert sum(int(p.width) * int(p.height) for p in pieces) == 37 * 23
        assert all(aligned.source_cells(p) <= 400 for p in pieces)

        # One 30-degree cell covers 100 by 100 population cells, over the limit,
        # but a single cell is never cut.
        coarse = _blocks.AlignedPopulation(
            reader, reader.crs, from_origin(-180, 90, 30.0, 30.0)
        )
        one_cell = Window(0, 0, 1, 1)
        assert coarse.source_cells(one_cell) == pytest.approx(10_000)
        assert list(coarse.pieces(one_cell)) == [one_cell]

        # A block entirely past the edge of the population raster reaches over nothing.
        assert aligned.source_cells(Window(500, 500, 1, 1)) == 0.0
