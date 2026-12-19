"""Tests for rows with missing data and for shapes entirely outside the grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

import population_exposure as pe
from population_exposure import _blocks
from tests.raster_arrays import raster_arrays

if TYPE_CHECKING:
    from pathlib import Path

NODATA = -9999.0
# Row one (top) is real counts, row two (bottom) has no values at all.
GRID = np.array([[1.0, 2.0], [NODATA, NODATA]])


def write_grid(
    path: Path,
    values: np.ndarray,
    *,
    nodata: float,
    transform=None,
    dtype: str = "float64",
) -> Path:
    """Write a tiny one-band raster.

    Args:
        path: Where to write the raster.
        values: The cell values.
        nodata: The no-data value to record.
        transform: An explicit transform, or None for one-unit cells at the origin.
        dtype: The cell type.

    Returns:
        pathlib.Path: The raster path.

    Examples:
        >>> write_grid(tmp_path / "a.tif", GRID, nodata=NODATA)  # doctest: +SKIP
    """
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:3857",
        transform=transform or from_origin(0, values.shape[0], 1, 1),
        nodata=nodata,
    ) as dataset:
        dataset.write(values.astype(dtype), 1)
    return path


def shapes(*boxes) -> gpd.GeoDataFrame:
    """Make a table of box-shaped footprints.

    Args:
        *boxes: Shapely boxes.

    Returns:
        geopandas.GeoDataFrame: One row per box.

    Examples:
        >>> len(shapes(box(0, 0, 1, 1)))
        1
    """
    return gpd.GeoDataFrame(geometry=list(boxes), crs="EPSG:3857")


def test_only_the_rows_without_values_are_nan(tmp_path: Path) -> None:
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)
    footprint = shapes(box(0, 1, 1, 2), box(0, 0, 2, 1), box(1, 1, 2, 2))

    result = pe.assign_population(
        footprint, population, allow_missing_population_data=True
    )

    assert result["population"].iloc[0] == 1.0
    assert np.isnan(result["population"].iloc[1])
    assert result["population"].iloc[2] == 2.0
    assert result["population_data_fraction"].tolist() == [1.0, 0.0, 1.0]
    assert result["population_data_complete"].tolist() == [True, False, True]


def test_missing_rows_raise_without_the_option(tmp_path: Path) -> None:
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)
    footprint = shapes(box(0, 1, 2, 2), box(0, 0, 2, 1))

    with pytest.raises(pe.MissingPopulationDataError):
        pe.assign_population(footprint, population)


def test_shape_outside_the_grid_gets_zero_coverage_and_nan(tmp_path: Path) -> None:
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)
    footprint = shapes(box(10, 10, 11, 11))

    result = pe.assign_population(footprint, population, allow_partial_coverage=True)

    assert np.isnan(result["population"].iloc[0])
    assert result["population_coverage_fraction"].iloc[0] == 0.0
    assert not result["population_coverage_complete"].iloc[0]
    assert result["population_data_fraction"].iloc[0] == 0.0
    assert not result["population_data_complete"].iloc[0]


def test_shape_outside_the_grid_still_raises_by_default(tmp_path: Path) -> None:
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)

    with pytest.raises(pe.PartialCoverageError, match="allow_partial_coverage=True"):
        pe.assign_population(shapes(box(10, 10, 11, 11)), population)


def test_mixed_batch_of_inside_partial_and_outside_rows(tmp_path: Path) -> None:
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)
    footprint = shapes(box(0, 1, 1, 2), box(1, 1, 3, 2), box(10, 10, 11, 11))

    result = pe.assign_population(footprint, population, allow_partial_coverage=True)

    assert result["population"].iloc[0] == 1.0
    assert result["population"].iloc[1] == 2.0
    assert np.isnan(result["population"].iloc[2])
    assert result["population_coverage_complete"].tolist() == [True, False, False]
    fractions = result["population_coverage_fraction"].to_numpy()
    assert fractions[0] == 1.0
    assert 0.0 < fractions[1] < 1.0
    assert fractions[2] == 0.0


def test_outside_rows_do_not_need_the_missing_data_option(tmp_path: Path) -> None:
    """Outside is allowed by partial coverage. A no-data row inside still raises."""
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)

    pe.assign_population(
        shapes(box(0, 1, 2, 2), box(10, 10, 11, 11)),
        population,
        allow_partial_coverage=True,
    )
    with pytest.raises(pe.MissingPopulationDataError):
        pe.assign_population(
            shapes(box(0, 0, 2, 1), box(10, 10, 11, 11)),
            population,
            allow_partial_coverage=True,
        )


def test_outside_and_no_data_rows_together_with_both_options(tmp_path: Path) -> None:
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)
    footprint = shapes(box(0, 1, 2, 2), box(0, 0, 2, 1), box(10, 10, 11, 11))

    result = pe.assign_population(
        footprint,
        population,
        allow_partial_coverage=True,
        allow_missing_population_data=True,
    )

    assert result["population"].iloc[0] == 3.0
    assert result["population"].iloc[1:].isna().all()
    assert result["population_coverage_complete"].tolist() == [True, True, False]


def test_footprint_raster_outside_the_grid_with_partial_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> float:
        raise AssertionError("A footprint outside the grid should not be warped.")

    monkeypatch.setattr(_blocks.AlignedPopulation, "read_grid", fail)
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)
    footprint = write_grid(
        tmp_path / "h.tif",
        np.ones((2, 2)),
        nodata=-32768,
        transform=from_origin(10, 12, 1, 1),
        dtype="int16",
    )

    result = pe.assign_population(footprint, population, allow_partial_coverage=True)

    assert result.attrs["population_assignment"]["population_coverage_fraction"] == 0.0
    assert result.attrs["population_assignment"]["aligned_total"] == 0.0
    assert result.attrs["population_assignment"]["covered_total"] == 0.0
    assert (
        result.attrs["population_assignment"]["population_coverage_complete"] is False
    )
    assert result.attrs["population_assignment"]["population_data_fraction"] == 0.0
    assert result.attrs["population_assignment"]["population_data_complete"] is False
    _, aligned = raster_arrays(result)
    assert aligned.mask.all()


def test_footprint_raster_outside_the_grid_still_raises_by_default(
    tmp_path: Path,
) -> None:
    population = write_grid(tmp_path / "p.tif", GRID, nodata=NODATA)
    footprint = write_grid(
        tmp_path / "h.tif",
        np.ones((2, 2)),
        nodata=-32768,
        transform=from_origin(10, 12, 1, 1),
        dtype="int16",
    )

    with pytest.raises(pe.PartialCoverageError, match="allow_partial_coverage=True"):
        pe.assign_population(footprint, population)


def test_rounding_the_column_keeps_nan(tmp_path: Path) -> None:
    population = write_grid(
        tmp_path / "p.tif", np.array([[0.4, 0.4], [NODATA, NODATA]]), nodata=NODATA
    )
    footprint = shapes(box(0, 1, 2, 2), box(10, 10, 11, 11))

    result = pe.assign_population(footprint, population, allow_partial_coverage=True)
    rounded = result["population"].round()

    assert rounded.iloc[0] == 1.0
    assert np.isnan(rounded.iloc[1])
