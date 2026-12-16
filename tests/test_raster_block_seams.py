"""Tests that moving population onto a footprint grid loses nothing at block seams."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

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
    assert result.attrs["population_aligned_total"] == pytest.approx(expected, abs=1)

    # Add up every block read the way a user would, and check each column.
    columns = np.zeros(width)
    for window, _, people in result.iter_blocks():
        columns[window.col_off : window.col_off + window.width] += people.filled(0).sum(
            axis=0
        )
    ratio = round(footprint_resolution / 0.3)
    by_column = population_values.sum(axis=0).reshape(width, ratio).sum(axis=1)
    np.testing.assert_allclose(columns, by_column, atol=1e-3)
    assert columns.sum() == pytest.approx(expected, abs=1)


def test_reading_a_window_across_a_seam_matches_the_whole_grid(
    tmp_path: Path,
) -> None:
    """A window that straddles a block seam has the same values as a full read."""
    rng = np.random.default_rng(7)
    values = rng.integers(1, 1000, size=(600, 1200))
    population = write_tiled(tmp_path / "population.tif", values, 0.3, 256, "int32")
    footprint = write_tiled(
        tmp_path / "footprint.tif", np.ones((300, 600)), 0.6, 256, "float32"
    )
    result = assign_raster_population(
        footprint,
        population,
        population_column="population",
        footprint_band=None,
        conservation_tolerance=None,
        allow_reprojection=False,
        allow_partial_coverage=False,
        allow_missing_population_data=False,
    )

    _, whole = result.read()
    _, strip = result.read(Window(250, 0, 12, 300))

    np.testing.assert_allclose(strip.filled(0), whole[:, 250:262].filled(0))


def _small_result(tmp_path: Path):
    """Return a lazy result on a 300 by 600 footprint grid with a 600 by 1200 source."""
    rng = np.random.default_rng(11)
    values = rng.integers(1, 1000, size=(600, 1200))
    population = write_tiled(tmp_path / "population.tif", values, 0.3, 256, "int32")
    footprint = write_tiled(
        tmp_path / "footprint.tif", np.ones((300, 600)), 0.6, 256, "float32"
    )
    return assign_raster_population(
        footprint,
        population,
        population_column="population",
        footprint_band=None,
        conservation_tolerance=None,
        allow_reprojection=False,
        allow_partial_coverage=False,
        allow_missing_population_data=False,
    )


def test_a_window_the_size_of_the_grid_matches_the_blockwise_read(
    tmp_path: Path,
) -> None:
    """Reading the whole grid as one window loses nobody."""
    result = _small_result(tmp_path)

    _, whole = result.read()
    _, as_window = result.read(Window(0, 0, 600, 300))

    np.testing.assert_allclose(as_window.filled(0), whole.filled(0))
    assert as_window.filled(0).sum() == pytest.approx(
        result.attrs["population_aligned_total"], abs=1
    )


def test_a_window_past_the_edge_is_trimmed_to_the_grid(tmp_path: Path) -> None:
    """Footprint and population arrays always have the same shape."""
    result = _small_result(tmp_path)

    _, whole = result.read()
    footprint, people = result.read(Window(590, 0, 20, 10))

    assert footprint.shape == people.shape == (10, 10)
    np.testing.assert_allclose(people.filled(0), whole[0:10, 590:600].filled(0))


def test_a_window_wholly_off_the_grid_reads_nothing(tmp_path: Path) -> None:
    """A window with no cells on the grid gives two empty arrays that agree."""
    result = _small_result(tmp_path)

    footprint, people = result.read(Window(700, 0, 20, 10))

    assert footprint.shape == people.shape


@pytest.mark.parametrize(
    "window",
    [
        Window(0.25, 0.25, 4, 4),
        Window(1.0, 1.0, 4.0, 4.0),
        Window(0.6, 0.6, 3.5, 3.5),
        Window(1.5, 1.5, 3.2, 3.2),
        Window(594.5, 295.5, 20.4, 10.7),
        Window(-0.25, 0, 1, 1),
        Window(-0.25, 0, 3, 3),
        Window(598.6, 298.6, 5, 5),
    ],
)
def test_fractional_windows_read_the_same_cells_as_the_footprint(
    tmp_path: Path, window: Window
) -> None:
    """Windows with fractions are rounded once, so both arrays line up."""
    rng = np.random.default_rng(5)
    values = rng.integers(1, 1000, size=(600, 1200))
    population = write_tiled(tmp_path / "population.tif", values, 0.3, 256, "int32")
    # Each footprint cell holds its own number, so a read shows which cells it got.
    numbered = np.arange(300 * 600).reshape(300, 600)
    footprint = write_tiled(tmp_path / "footprint.tif", numbered, 0.6, 256, "float64")
    result = assign_raster_population(
        footprint,
        population,
        population_column="population",
        footprint_band=None,
        conservation_tolerance=None,
        allow_reprojection=False,
        allow_partial_coverage=False,
        allow_missing_population_data=False,
    )
    _, whole = result.read()

    cells, people = result.read(window)

    assert cells.shape == people.shape
    first = int(cells[0, 0])
    row, column = divmod(first, 600)
    np.testing.assert_allclose(
        people.filled(0),
        whole[row : row + cells.shape[0], column : column + cells.shape[1]].filled(0),
    )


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
    from population_exposure import raster

    rng = np.random.default_rng(124)
    values = rng.integers(1, 1000, size=(600, 1200))
    strips = write_strips(tmp_path / "strips.tif", values, 0.3)
    tiles = write_tiled(tmp_path / "tiles.tif", values, 0.3, 256, "float32")

    reads: list[int] = []
    original = raster._aligned_population_reader

    def counting_reader(*args, **kwargs):
        reads.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(raster, "_aligned_population_reader", counting_reader)
    strip_total = pe.assign_population(strips, strips).attrs["population_aligned_total"]
    strip_reads = len(reads)
    reads.clear()
    tile_total = pe.assign_population(tiles, tiles).attrs["population_aligned_total"]

    assert strip_total == pytest.approx(float(values.sum()))
    assert strip_total == pytest.approx(tile_total)
    assert strip_reads <= 4 * len(reads)
