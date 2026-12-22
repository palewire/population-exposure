"""Tests for taking the grid cells from an xarray DataArray with ``grid=``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

import population_exposure as pe

NODATA = -1.0
ICELAND = Path(__file__).parent / "data" / "gpwv4_r11_iceland_tabular"
# The function without its type hints, to check what happens with wrong types.
assign_anything = cast("Any", pe.assign_population_by_cell)


def write_raster(
    path: Path, values: np.ndarray, *, west: float, north: float, size: float
) -> Path:
    """Write a one-band population GeoTIFF in longitude and latitude.

    Args:
        path: Where to write it.
        values: The pixel values, row by row from the north.
        west: The west edge.
        north: The north edge.
        size: The width and height of one pixel.

    Returns:
        The path.
    """
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float64",
        crs="EPSG:4326",
        transform=from_origin(west, north, size, size),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("float64"), 1)
    return path


def grid_array(
    x: np.ndarray,
    y: np.ndarray,
    *,
    names: tuple[str, str] = ("latitude", "longitude"),
    crs: str | None = "EPSG:4326",
) -> xr.DataArray:
    """Build a DataArray with the given cell centers, like a day of weather data.

    Args:
        x: The column centers, growing.
        y: The row centers, shrinking.
        names: The row and column dimension names.
        crs: The coordinate system to record, or None for none.

    Returns:
        The DataArray, filled with zeros.
    """
    coords: dict[str, Any] = {names[0]: y, names[1]: x}
    if crs is not None:
        coords["spatial_ref"] = xr.DataArray(
            0, attrs={"crs_wkt": CRS.from_string(crs).to_wkt()}
        )
    return xr.DataArray(np.zeros((len(y), len(x))), dims=names, coords=coords)


def frame(shapes: list) -> gpd.GeoDataFrame:
    """Build a footprint table in longitude and latitude.

    Args:
        shapes: The polygons.

    Returns:
        The table.
    """
    return gpd.GeoDataFrame(geometry=shapes, crs="EPSG:4326")


@pytest.fixture
def issue_raster(tmp_path: Path) -> Path:
    """The 4 by 4 raster from issue 258."""
    values = np.arange(1, 17, dtype="float64").reshape(4, 4) * 10
    return write_raster(tmp_path / "pop.tif", values, west=0, north=4, size=1)


@pytest.fixture
def world_raster(tmp_path: Path) -> Path:
    """A whole-world raster of one-degree pixels with varied values."""
    rng = np.random.default_rng(258)
    values = rng.integers(0, 1000, size=(180, 360)).astype("float64")
    return write_raster(tmp_path / "world.tif", values, west=-180, north=90, size=1)


def test_labels_are_the_arrays_own_values(issue_raster: Path) -> None:
    # Half-degree cells centered on .25 and .75, as in many climate model
    # grids, stored as float32 the way netCDF files often store them.
    x = np.arange(0.25, 4, 0.5, dtype="float32")
    y = np.arange(3.75, 0, -0.5, dtype="float32")
    grid = grid_array(x, y, names=("lat", "lon"))
    result = pe.assign_population_by_cell(
        frame([box(1, 1, 3, 3)]), issue_raster, grid=grid
    )
    assert result.columns[:2].tolist() == ["lon", "lat"]
    assert result["lon"].dtype == np.dtype("float32")
    assert set(result["lon"]) <= set(x.tolist())
    # Each one-degree pixel splits into four equal cells.
    assert len(result) == 16
    assert result["population"].sum() == pytest.approx(340.0)
    by_place = result.set_index(["lon", "lat"])["population"]
    assert by_place.loc[(np.float32(1.25), np.float32(2.75))] == pytest.approx(60 / 4)
    table = grid.to_dataframe(name="value").reset_index()
    merged = result.merge(table, on=["lon", "lat"], how="left", validate="many_to_one")
    assert merged["value"].notna().all()
    assert result.attrs["population_grid"] == {
        "x_dimension": "lon",
        "y_dimension": "lat",
        "cell_width": 0.5,
        "cell_height": 0.5,
    }


def test_an_era5_style_grid_matches_cell_size(world_raster: Path) -> None:
    # ERA5 puts centers on multiples of 0.25 and includes both poles.
    x = np.arange(-180, 180, 0.25)
    y = np.linspace(90, -90, 721)
    regions = frame([box(-10.3, 40.1, 3.7, 51.9), box(178.2, -20.2, 180.0, -15.1)])
    from_grid = pe.assign_population_by_cell(
        regions, world_raster, grid=grid_array(x, y)
    )
    from_size = pe.assign_population_by_cell(regions, world_raster, grid=0.25)
    pd.testing.assert_frame_equal(
        from_grid.reset_index(drop=True),
        from_size.reset_index(drop=True),
        check_exact=False,
        rtol=1e-9,
    )


@pytest.mark.parametrize(
    ("step", "first", "wider"),
    [(0.1, 0.05, True), (1 / 12, 1 / 24, True), (0.1, -180.0, False)],
)
def test_a_float32_whole_world_grid_is_one_turn(
    world_raster: Path, step: float, first: float, wider: bool
) -> None:
    # Centers stored as float32 put the outer edges a hair more, or less, than
    # 360 degrees apart. That is rounding: the grid is still one turn, with no
    # ground covered twice and no sliver left out at the seam.
    count = round(360 / step)
    x = (first + np.arange(count) * step).astype("float32")
    y = (90 - (np.arange(round(180 / step)) + 0.5) * step).astype("float32")
    assert (float(x[-1]) - float(x[0]) + step > 360.0) == wider
    regions = frame(
        [box(-100, 10, -90, 20), box(179.0, -10, 180, 10), box(-180, -10, -179, 10)]
    )
    result = pe.assign_population_by_cell(regions, world_raster, grid=grid_array(x, y))
    direct = pe.assign_population(regions, world_raster)
    totals = result.groupby(level=0)["population"].sum()
    np.testing.assert_allclose(totals, direct["population"], rtol=1e-6)


def test_a_float32_fine_whole_world_grid_without_transform(
    world_raster: Path,
) -> None:
    # 15-arcsecond centers stored as float32 with no GeoTransform. The span
    # worked out from rounded centers is a few millionths of a degree over
    # 360, within the rounding the spacing check already accepts.
    x = ((np.arange(86400) + 0.5) / 240).astype("float32")
    y = (1 / 60 - (np.arange(4) + 0.5) / 240).astype("float32")
    regions = frame([box(10, 0.001, 10.01, 0.015)])
    result = pe.assign_population_by_cell(regions, world_raster, grid=grid_array(x, y))
    direct = pe.assign_population(regions, world_raster)
    assert result["population"].sum() == pytest.approx(
        direct["population"].iloc[0], rel=1e-6
    )


def test_a_cell_size_too_fine_for_the_world_is_refused(world_raster: Path) -> None:
    with pytest.raises(ValueError, match="too fine"):
        pe.assign_population_by_cell(
            frame([box(1, 1, 1.001, 1.001)]), world_raster, grid=1e-5
        )


def test_a_grid_wider_than_one_turn_is_refused(world_raster: Path) -> None:
    x = np.arange(0.5, 361.5, 1.0)
    y = np.arange(89.5, -90, -1.0)
    with pytest.raises(ValueError, match="more than 360 degrees"):
        pe.assign_population_by_cell(
            frame([box(1, 1, 3, 3)]), world_raster, grid=grid_array(x, y)
        )


def test_a_grid_numbered_from_zero(world_raster: Path) -> None:
    # The grid runs from 0 to 360 while the raster runs from -180 to 180.
    x = np.arange(0, 360, 0.5)
    y = np.arange(89.75, -90, -0.5)
    regions = frame([box(-10.3, 40.1, 3.7, 51.9)])
    result = pe.assign_population_by_cell(regions, world_raster, grid=grid_array(x, y))
    assert result["longitude"].between(0, 360).all()
    assert 359.5 in set(result["longitude"])
    direct = pe.assign_population(regions, world_raster)
    assert result["population"].sum() == pytest.approx(direct["population"].iloc[0])


def test_gpw_edges_reproduce_the_published_one_degree_grid() -> None:
    """GPW's coarse cells have edges on whole degrees, and its 1 degree file adds them up."""
    metadata = json.loads((ICELAND / "metadata.json").read_text(encoding="utf-8"))
    with rasterio.open(ICELAND / "population_1_deg.tif") as coarse:
        published = coarse.read(1)
        transform = coarse.transform
        x = transform.c + (np.arange(coarse.width) + 0.5) * transform.a
        y = transform.f + (np.arange(coarse.height) + 0.5) * transform.e
        bounds = coarse.bounds
    grid = grid_array(x, y)
    footprint = frame([box(*bounds)])
    result = pe.assign_population_by_cell(
        footprint, ICELAND / "population_30_sec.tif", grid=grid
    )
    assert len(result) == 4
    by_place = result.set_index(["longitude", "latitude"])["population"]
    window_column, window_row = metadata["fixture_grid"]["coarse_window"][:2]
    for oracle in metadata["published_oracle"]["cells"]:
        _, row, _, column = oracle["parent_1_degree_cell"].split("-")
        row, column = int(row) - window_row, int(column) - window_column
        assert float(published[row, column]) == oracle["published_population"]
        assert by_place.loc[(x[column], y[row])] == pytest.approx(
            oracle["published_population"], rel=0, abs=oracle["absolute_tolerance"]
        )


def test_regional_grid_reports_area_outside_it(issue_raster: Path) -> None:
    # The grid covers only the western half of the raster.
    grid = grid_array(np.array([0.5, 1.5]), np.array([3.5, 2.5, 1.5, 0.5]))
    inside = pe.assign_population_by_cell(
        frame([box(0, 0, 2, 4)]), issue_raster, grid=grid
    )
    assert inside["population"].sum() == pytest.approx(
        10 + 20 + 50 + 60 + 90 + 100 + 130 + 140
    )
    reaching = frame([box(1, 1, 3, 3)])
    with pytest.raises(pe.PartialCoverageError, match="outside the grid"):
        pe.assign_population_by_cell(reaching, issue_raster, grid=grid)
    result = pe.assign_population_by_cell(
        reaching, issue_raster, grid=grid, allow_partial_coverage=True
    )
    assert set(result["longitude"]) == {1.5}
    assert result["population"].sum() == pytest.approx(60 + 100)
    assert (result["population_coverage_fraction"] < 1.0).all()
    assert result["population_coverage_fraction"].iloc[0] == pytest.approx(
        0.5, abs=1e-3
    )


def test_footprint_wholly_outside_a_regional_grid(issue_raster: Path) -> None:
    grid = grid_array(np.array([0.5, 1.5]), np.array([3.5, 2.5, 1.5, 0.5]))
    regions = frame([box(0, 0, 1, 1), box(3, 3, 4, 4)])
    result = pe.assign_population_by_cell(
        regions, issue_raster, grid=grid, allow_partial_coverage=True
    )
    assert set(result.index) == {0}
    assert (result["population_coverage_fraction"] == 1.0).all()


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        (
            grid_array(np.array([0.5, 1.5, 3.5]), np.array([3.5, 2.5])),
            "grid DataArray's 'longitude' values are not evenly spaced",
        ),
        (
            grid_array(np.array([0.5, 1.5]), np.array([3.5, 2.5]), crs=None),
            "grid DataArray has no 'spatial_ref' coordinate",
        ),
        (
            grid_array(np.array([0.5, 1.5]), np.array([3.5, 2.5]), crs="EPSG:3857"),
            "population raster's coordinate system",
        ),
        (
            grid_array(np.array([0.5, 1.5]), np.array([2.5, 3.5])),
            "must shrink from north to south",
        ),
        (
            grid_array(
                np.array([0.5, 1.5]), np.array([3.5, 2.5]), names=("row", "col")
            ),
            "grid DataArray's dimensions must be named",
        ),
    ],
)
def test_grids_that_cannot_be_used(
    issue_raster: Path, grid: xr.DataArray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        pe.assign_population_by_cell(frame([box(1, 1, 2, 2)]), issue_raster, grid=grid)


def test_data_array_grid_cannot_take_a_longitude_range(issue_raster: Path) -> None:
    grid = grid_array(np.array([0.5, 1.5]), np.array([3.5, 2.5]))
    with pytest.raises(ValueError, match="longitude_range only applies"):
        pe.assign_population_by_cell(
            frame([box(1, 1, 2, 2)]),
            issue_raster,
            grid=grid,
            longitude_range="starts_at_zero",
        )


def test_dataset_grid_is_refused_with_a_hint(issue_raster: Path) -> None:
    grid = grid_array(np.array([0.5, 1.5]), np.array([3.5, 2.5])).to_dataset(name="t2m")
    with pytest.raises(TypeError, match="Pass one of its layers"):
        assign_anything(frame([box(1, 1, 2, 2)]), issue_raster, grid=grid)


def test_population_column_cannot_be_a_grid_label(issue_raster: Path) -> None:
    grid = grid_array(np.array([0.5, 1.5]), np.array([3.5, 2.5]), names=("lat", "lon"))
    with pytest.raises(ValueError, match="holds the grid cell labels"):
        pe.assign_population_by_cell(
            frame([box(1, 3, 2, 4)]), issue_raster, grid=grid, population_column="lat"
        )


@pytest.mark.parametrize(
    ("rows", "columns"),
    [
        (slice(1, 2), slice(None)),
        (slice(None), slice(2, 3)),
        (slice(0, 1), slice(1, 2)),
    ],
    ids=["one row", "one column", "one cell"],
)
def test_a_sliced_grid_keeps_its_stored_cell_size(
    issue_raster: Path, rows: slice, columns: slice
) -> None:
    whole = grid_array(np.array([0.5, 1.5, 2.5, 3.5]), np.array([3.5, 2.5, 1.5, 0.5]))
    whole.coords["spatial_ref"].attrs["GeoTransform"] = "0 1 0 4 0 -1"
    part = whole.isel(latitude=rows, longitude=columns)
    regions = frame([box(0, 0, 4, 4)])
    result = pe.assign_population_by_cell(
        regions, issue_raster, grid=part, allow_partial_coverage=True
    )
    expected = pe.assign_population_by_cell(regions, issue_raster, grid=whole)
    keep = expected["longitude"].isin(part["longitude"].to_numpy()) & expected[
        "latitude"
    ].isin(part["latitude"].to_numpy())
    assert len(result) == int(keep.sum()) > 0
    np.testing.assert_allclose(
        result["population"].to_numpy(),
        expected.loc[keep.to_numpy(), "population"].to_numpy(),
        rtol=1e-9,
    )


def test_a_single_cell_grid_without_a_stored_size_is_refused(
    issue_raster: Path,
) -> None:
    grid = grid_array(np.array([0.5]), np.array([3.5, 2.5]))
    with pytest.raises(ValueError, match="only one cell along 'longitude'"):
        pe.assign_population_by_cell(frame([box(0, 2, 1, 4)]), issue_raster, grid=grid)


def test_a_grid_edge_through_a_pixel_keeps_the_measured_share(tmp_path: Path) -> None:
    # The grid's cells run from 0 to 0.4, so its east edge cuts the
    # 100-person pixel. The footprint lies wholly inside the grid.
    path = write_raster(
        tmp_path / "one.tif", np.full((1, 1), 100.0), west=0, north=1, size=1
    )
    grid = grid_array(np.array([0.1, 0.3]), np.array([0.75, 0.25]))
    regions = frame([box(0.1, 0, 0.3, 1)])
    result = pe.assign_population_by_cell(regions, path, grid=grid)
    direct = pe.assign_population(regions, path)
    assert result["population"].sum() == pytest.approx(
        direct["population"].iloc[0], rel=1e-12
    )


def test_a_footprint_over_the_grid_but_off_the_raster_is_outside(
    tmp_path: Path,
) -> None:
    # The raster covers x from 0 to 1 and the grid x from 2 to 3. The
    # footprint touches both, but nothing lies in both at once.
    path = write_raster(
        tmp_path / "one.tif", np.full((1, 1), 100.0), west=0, north=1, size=1
    )
    grid = grid_array(np.array([2.5]), np.array([0.5]))
    grid.coords["spatial_ref"].attrs["GeoTransform"] = "2 1 0 1 0 -1"
    regions = frame([box(0, 0, 3, 1)])
    result = pe.assign_population_by_cell(
        regions, path, grid=grid, allow_partial_coverage=True
    )
    assert result.empty


def test_a_pixel_reaching_the_grid_by_a_sliver_keeps_its_people(
    tmp_path: Path,
) -> None:
    # The pixel edges sit 2e-6 of a pixel east of the grid's west edge, as
    # LandScan's drift away from quarter-degree edges does, so the first
    # pixel reaches the grid only by a sliver.
    shift = 2e-6
    path = write_raster(
        tmp_path / "drift.tif",
        np.full((2, 3), 1000.0),
        west=-1 + shift,
        north=2,
        size=1,
    )
    grid = grid_array(np.array([0.5, 1.5]), np.array([1.5, 0.5]))
    regions = frame([box(-0.5, 0, 1.5, 2)])
    result = pe.assign_population_by_cell(
        regions, path, grid=grid, allow_partial_coverage=True
    )
    clipped = frame([box(0, 0, 1.5, 2)])
    direct = pe.assign_population(clipped, path)
    # exactextract stores each pixel's covered share with about seven
    # significant digits, and the cut pieces share pixels.
    assert result["population"].sum() == pytest.approx(
        direct["population"].iloc[0], rel=1e-6
    )


def test_small_footprints_in_a_big_pixel_stay_in_their_cells(tmp_path: Path) -> None:
    # One one-degree pixel holds 10,000 grid cells. Each footprint sits inside
    # one cell, so it gets one row, and the work does not grow with the
    # number of cells in the pixel.
    path = write_raster(
        tmp_path / "one.tif", np.full((1, 1), 100.0), west=0, north=1, size=1
    )
    centers = np.arange(0.005, 1, 0.01)
    grid = grid_array(centers, centers[::-1])
    regions = frame([box(c - 0.002, c - 0.002, c + 0.002, c + 0.002) for c in centers])
    result = pe.assign_population_by_cell(regions, path, grid=grid)
    assert len(result) == 100
    np.testing.assert_allclose(result["population"], 100 * 0.004**2, rtol=1e-6)


def test_float32_centers_use_the_stored_origin(tmp_path: Path) -> None:
    # The float32 centers put the west edge at 100.0000031, a little more
    # than the allowance at the edge of a 1/120 degree raster. The stored
    # GeoTransform puts it exactly on 100, as assign_population reads it.
    path = write_raster(
        tmp_path / "fine.tif", np.ones((24, 24)), west=100, north=0.2, size=1 / 120
    )
    grid = grid_array(
        np.array([100.05, 100.15], dtype="float32"),
        np.array([0.15, 0.05], dtype="float32"),
    )
    grid.coords["spatial_ref"].attrs["GeoTransform"] = "100 0.1 0 0.2 0 -0.1"
    regions = frame([box(100, 0, 100.2, 0.2)])
    result = pe.assign_population_by_cell(regions, path, grid=grid)
    assert len(result) == 4
    assert result["population"].sum() == pytest.approx(576.0, rel=1e-6)
