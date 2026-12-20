"""Independent cellwise validation for cross-CRS raster assignment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import rasterio
import xarray as xr
from pyproj import Transformer
from rasterio.transform import from_bounds, from_origin
from shapely.geometry import box
from shapely.ops import transform as transform_geometry

import population_exposure as pe
from population_exposure import _blocks
from population_exposure._crs import GeometryTransformer
from tests.test_data_array_footprint import spatial_ref
from tests.test_raster import write_raster

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("as_array", [False, True], ids=["geotiff", "data_array"])
def test_mercator_split_uses_source_latitude_area(
    tmp_path: Path, as_array: bool
) -> None:
    """From 60° to 80° N, two equal Mercator cells cover different shares of the source.

    Args:
        tmp_path: Directory for the population and footprint GeoTIFFs.
        as_array: Use a DataArray for the footprint instead of a GeoTIFF.

    Examples:
        Run with ``pytest tests/test_raster_cross_crs_cellwise.py -k mercator_split``.
    """
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[100.0]]),
        crs="EPSG:4326",
        transform=from_bounds(0, 60, 10, 80, 1, 1),
    )
    forward = Transformer.from_crs(4326, 3857, always_xy=True)
    backward = Transformer.from_crs(3857, 4326, always_xy=True)
    west, south = forward.transform(0, 60)
    east, north = forward.transform(10, 80)
    midpoint = (north + south) / 2
    _, dividing_latitude = backward.transform(0, midpoint)
    expected_north = 100 * (80 - dividing_latitude) / 20
    expected_south = 100 * (dividing_latitude - 60) / 20
    values = np.array([[35.0], [20.0]])
    transform = from_bounds(west, south, east, north, 1, 2)
    if as_array:
        footprint = xr.DataArray(
            values,
            dims=("y", "x"),
            coords={
                "x": [(west + east) / 2],
                "y": [(north + midpoint) / 2, (midpoint + south) / 2],
                "spatial_ref": spatial_ref(rasterio.CRS.from_epsg(3857)),
            },
        )
        footprint["spatial_ref"].attrs["GeoTransform"] = " ".join(
            map(str, transform.to_gdal())
        )
    else:
        footprint = write_raster(
            tmp_path / "footprint.tif",
            values,
            crs="EPSG:3857",
            transform=transform,
        )

    result = pe.assign_population(footprint, population, allow_reprojection=True)
    record = result.attrs["population_assignment"]
    assert record["reprojected"] is True
    assert record["population_coverage_complete"] is True
    assert record["population_data_complete"] is True
    assert record["method"] == "raster_source_cell_overlap"
    np.testing.assert_array_equal(result["footprint"], values)
    np.testing.assert_allclose(
        result["population"], [[expected_north], [expected_south]], rtol=0, atol=5e-6
    )
    exposed = result["population"].where(result["footprint"] >= 30).sum(min_count=1)
    assert exposed.item() == pytest.approx(expected_north, rel=0, abs=5e-6)
    assert result["population"].sum().item() == pytest.approx(100, rel=0, abs=5e-6)


def test_curved_non_aligned_cells_match_source_grid_intersections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check source-coordinate overlaps and confirm that batching preserves every cell.

    The source is a 2-by-2 longitude/latitude grid. The footprint uses
    EPSG:3035 (Lambert azimuthal equal-area) and covers the entire source.
    Densify each footprint edge in meters before converting it, then intersect
    it with each source cell in degrees using Shapely.

    Args:
        tmp_path: Directory for the population and footprint GeoTIFFs.
        monkeypatch: Changes the extraction batch size for a second run.

    Examples:
        Run with ``pytest tests/test_raster_cross_crs_cellwise.py -k curved``.
    """
    source_counts = np.array([[11.0, 17.0], [29.0, 43.0]])
    source_transform = from_origin(9.5, 52.5, 0.5, 0.5)
    footprint_shape = (2, 3)
    footprint_transform = from_origin(4_280_000, 3_270_000, 80_000 / 3, 60_000)
    backward = Transformer.from_crs(3035, 4326, always_xy=True)

    source_cells = {}
    for row, col in np.ndindex(source_counts.shape):
        west, north = source_transform @ (col, row)
        east, south = source_transform @ (col + 1, row + 1)
        source_cells[row, col] = box(west, south, east, north)

    expected = np.zeros(footprint_shape)
    for row, col in np.ndindex(footprint_shape):
        west, north = footprint_transform @ (col, row)
        east, south = footprint_transform @ (col + 1, row + 1)
        rectangle = box(west, south, east, north)
        curved = transform_geometry(backward.transform, rectangle.segmentize(50))
        corners = transform_geometry(backward.transform, rectangle)
        assert curved.hausdorff_distance(corners) > 0.0001
        expected[row, col] = sum(
            source_counts[index] * cell.intersection(curved).area / cell.area
            for index, cell in source_cells.items()
        )

    population = write_raster(
        tmp_path / "population.tif",
        source_counts,
        crs="EPSG:4326",
        transform=source_transform,
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones(footprint_shape),
        crs="EPSG:3035",
        transform=footprint_transform,
    )
    result = pe.assign_population(
        footprint, population, allow_reprojection=True, allow_partial_coverage=True
    )
    monkeypatch.setattr(_blocks, "_REPROJECT_BLOCK_SHAPE", (1, 2))
    batched = pe.assign_population(
        footprint, population, allow_reprojection=True, allow_partial_coverage=True
    )

    np.testing.assert_allclose(result["population"], expected, rtol=0, atol=2e-4)
    np.testing.assert_allclose(
        batched["population"], result["population"], rtol=0, atol=1e-12
    )
    assert (
        result.attrs["population_assignment"]["population_coverage_complete"] is False
    )
    assert result["population"].sum().item() == pytest.approx(100, rel=0, abs=5e-6)


def test_fine_high_latitude_grid_preserves_zero_and_missing_data(
    tmp_path: Path,
) -> None:
    """Compare each non-aligned high-latitude cell against rectangular overlap.

    The source uses 30-arc-second cells at 60° N. Two shifted rows of four
    Mercator cells cut the source cells at unequal fractions. The first
    footprint column reaches past the population grid. The last two overlap
    the source's zero and no-data cells.

    Args:
        tmp_path: Directory for the population and footprint GeoTIFFs.

    Examples:
        Run with ``pytest tests/test_raster_cross_crs_cellwise.py -k fine``.
    """
    step = 1 / 120
    source_counts = np.array([[12.0, 0.0, -1.0], [4.0, 0.0, -1.0]])
    source_transform = from_origin(5, 60, step, step)
    forward = Transformer.from_crs(4326, 3857, always_xy=True)
    backward = Transformer.from_crs(3857, 4326, always_xy=True)
    west, south = forward.transform(5 - step / 2, 60 - 1.8 * step)
    east, north = forward.transform(5 + 2.9 * step, 60 - 0.2 * step)
    shape = (2, 4)
    transform = from_bounds(west, south, east, north, shape[1], shape[0])

    expected = np.full(shape, np.nan)
    for row, col in np.ndindex(shape):
        northwest = backward.transform(*(transform @ (col, row)))
        southeast = backward.transform(*(transform @ (col + 1, row + 1)))
        coverage = box(northwest[0], southeast[1], southeast[0], northwest[1])
        for (source_row, source_col), count in np.ndenumerate(source_counts):
            if count < 0:
                continue
            left, top = source_transform @ (source_col, source_row)
            right, bottom = source_transform @ (source_col + 1, source_row + 1)
            source = box(left, bottom, right, top)
            fraction = source.intersection(coverage).area / source.area
            if fraction > 0:
                expected[row, col] = np.nansum([expected[row, col], count * fraction])

    population = write_raster(
        tmp_path / "population.tif",
        source_counts,
        crs="EPSG:4326",
        transform=source_transform,
        nodata=-1,
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones(shape),
        crs="EPSG:3857",
        transform=transform,
    )
    result = pe.assign_population(
        footprint, population, allow_reprojection=True, allow_partial_coverage=True
    )

    np.testing.assert_allclose(result["population"], expected, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(result["population"][:, 2], [0.0, 0.0])
    assert np.isnan(result["population"][:, 3]).all()
    assert result.attrs["population_assignment"]["population_data_complete"] is False
    assert result["population"].sum().item() == pytest.approx(
        np.nansum(expected), rel=0, abs=2e-6
    )


@pytest.mark.parametrize("nodata", [None, 0.0], ids=["mask", "overrides_nodata"])
def test_reprojected_counts_honor_the_population_mask(
    tmp_path: Path, nodata: float | None
) -> None:
    """A population mask can mark 77 as missing and zero as a real count.

    Args:
        tmp_path: Directory for the population and footprint GeoTIFFs.
        nodata: A band no-data value, if set. The explicit mask overrides it.

    Examples:
        Run with ``pytest tests/test_raster_cross_crs_cellwise.py -k mask``.
    """
    path = tmp_path / "masked.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=5,
        count=1,
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_bounds(0, 59, 5, 60, 5, 1),
        nodata=nodata,
    ) as dataset:
        dataset.write(np.array([[0, 77, 77, 77, 7]], dtype="uint16"), 1)
        dataset.write_mask(np.array([[255, 0, 0, 0, 255]], dtype="uint8"))

    forward = Transformer.from_crs(4326, 3857, always_xy=True)
    west, south = forward.transform(0, 59)
    east, north = forward.transform(5, 60)
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((1, 3)),
        crs="EPSG:3857",
        transform=from_bounds(west, south, east, north, 3, 1),
    )

    result = pe.assign_population(footprint, path, allow_reprojection=True)
    np.testing.assert_allclose(result["population"], [[0.0, np.nan, 7.0]])
    record = result.attrs["population_assignment"]
    assert record["population_data_fraction"] == pytest.approx(2 / 5)
    assert record["covered_total"] == pytest.approx(7.0)
    assert record["aligned_total"] == pytest.approx(7.0)


def test_curved_shifted_shared_edges_join_without_gaps() -> None:
    """Neighbors trace the same shared boundary in opposite directions.

    Examples:
        Run with ``pytest tests/test_raster_cross_crs_cellwise.py -k shared_edges``.
    """
    backward = Transformer.from_crs(3035, 4326, always_xy=True)
    converter = GeometryTransformer(
        backward, 1e-6, None, max_segment_length=0.25, measure_from_segment=True
    )
    left, middle, right = 4_280_000, 4_315_000, 4_360_000
    bottom, top = 3_150_000, 3_270_000
    western = np.asarray(box(left, bottom, middle, top).exterior.coords)
    eastern = np.asarray(box(middle, bottom, right, top).exterior.coords)
    cells = converter.transform_rectangles(np.stack((western, eastern)))
    # Each cell traverses the vertical interface in the other direction.
    reversed_cells = converter.transform_rectangles(
        np.stack((western[::-1], eastern[::-1]))
    )

    assert cells[0].intersection(cells[1]).area < 1e-12
    assert cells[0].distance(cells[1]) < 1e-12
    for cell, reversed_cell in zip(cells, reversed_cells, strict=True):
        assert cell.symmetric_difference(reversed_cell).area < 1e-12
