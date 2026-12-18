"""Tests that a wide footprint grid loses no population in the raster path.

The GDAL inside Rasterio 1.4.x dropped part of the last source column when one
very large view was warped in a single step. The package now requires Rasterio
1.5, which fixes that, and this test guards against it coming back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from population_exposure import assign_population

if TYPE_CHECKING:
    from pathlib import Path


def write_world_rasters(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    """Write a fine population raster and a wide, aligned 0.25-degree footprint raster.

    Args:
        tmp_path: The folder to write both files into.

    Returns:
        tuple[pathlib.Path, pathlib.Path, numpy.ndarray]: The footprint path, the
        population path, and the population values.

    Examples:
        >>> write_world_rasters(tmp_path)  # doctest: +SKIP
        (PosixPath('footprint.tif'), PosixPath('population.tif'), array(...))
    """
    rng = np.random.default_rng(70)
    values = rng.integers(0, 50, size=(2880, 5760)).astype("float32")
    values[:64, :64] = -9999
    population = tmp_path / "population.tif"
    with rasterio.open(
        population,
        "w",
        driver="GTiff",
        height=2880,
        width=5760,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-180, 90, 0.0625, 0.0625),
        nodata=-9999,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        zlevel=1,
    ) as dataset:
        dataset.write(values, 1)
    footprint = tmp_path / "footprint.tif"
    with rasterio.open(
        footprint,
        "w",
        driver="GTiff",
        height=720,
        width=1440,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-180, 90, 0.25, 0.25),
    ) as dataset:
        dataset.write(np.zeros((720, 1440), dtype="float32"), 1)
    return footprint, population, np.where(values == -9999, 0, values)


def test_wide_footprint_grid_keeps_every_person(tmp_path: Path) -> None:
    """The population total and every column survive the move to a wide grid."""
    footprint_path, population_path, values = write_world_rasters(tmp_path)

    with rasterio.open(footprint_path) as footprint:
        result = assign_population(footprint, population_path)

        expected = float(values.sum(dtype="float64"))
        assert result.attrs["population_aligned_total"] == pytest.approx(
            expected, abs=1
        )

        by_column = values.sum(axis=0, dtype="float64").reshape(1440, 4).sum(axis=1)
        columns = np.zeros(1440)
        for window, _, people in result.iter_blocks():
            columns[window.col_off : window.col_off + window.width] += people.filled(
                0
            ).sum(axis=0)
        np.testing.assert_allclose(columns, by_column, atol=1e-3)
