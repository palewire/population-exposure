"""Tests for xarray DataArray raster footprints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st
from rasterio.transform import from_origin

from population_exposure import assign_population, sum_population_to_grid
from population_exposure._data_array import DataArrayFootprint

if TYPE_CHECKING:
    from pathlib import Path

WGS84 = rasterio.CRS.from_epsg(4326)


def spatial_ref(crs: rasterio.CRS = WGS84) -> xr.DataArray:
    """Make a ``spatial_ref`` coordinate holding a coordinate system."""
    return xr.DataArray(0, attrs={"crs_wkt": crs.to_wkt()})


def footprint_array(
    values: np.ndarray,
    *,
    west: float = 10.0,
    north: float = 5.0,
    size: float = 1.0,
    dims: tuple[str, str] = ("latitude", "longitude"),
    crs: rasterio.CRS | None = WGS84,
) -> xr.DataArray:
    """Make a north-up DataArray whose cell centers match ``from_origin``."""
    rows, columns = values.shape
    coords: dict[str, object] = {
        dims[0]: north - (np.arange(rows) + 0.5) * size,
        dims[1]: west + (np.arange(columns) + 0.5) * size,
    }
    if crs is not None:
        coords["spatial_ref"] = spatial_ref(crs)
    return xr.DataArray(values, dims=dims, coords=coords)


def write_tif(
    path: Path,
    values: np.ndarray,
    *,
    west: float = 10.0,
    north: float = 5.0,
    size: float = 1.0,
    nodata: float | None = None,
) -> Path:
    """Write a one-band GeoTIFF in longitude and latitude."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=values.dtype,
        crs=WGS84,
        transform=from_origin(west, north, size, size),
        nodata=nodata,
    ) as dataset:
        dataset.write(values, 1)
    return path


@pytest.fixture
def population(tmp_path: Path) -> Path:
    """A half-degree population raster that covers every footprint below."""
    rng = np.random.default_rng(159)
    counts = rng.uniform(0, 100, size=(20, 20)).astype("float64")
    return write_tif(
        tmp_path / "population.tif",
        counts,
        west=8.0,
        north=7.0,
        size=0.5,
        nodata=-9999.0,
    )


FLOAT_VALUES = np.array(
    [[1.5, np.nan, 3.0, 4.0], [5.0, 6.0, np.nan, 8.0], [9.0, 10.0, 11.0, 12.0]],
    dtype="float32",
)


@pytest.mark.component
def test_matches_the_same_grid_written_to_a_geotiff(
    tmp_path: Path, population: Path
) -> None:
    tif = write_tif(tmp_path / "footprint.tif", FLOAT_VALUES, nodata=np.nan)

    from_tif = assign_population(tif, population)
    from_array = assign_population(footprint_array(FLOAT_VALUES), population)

    xr.testing.assert_identical(from_array, from_tif)
    assert np.isnan(from_array["footprint"].item(1))
    assert from_array["population"].sum().item() == pytest.approx(
        from_tif.attrs["population_assignment"]["covered_total"]
    )


@pytest.mark.component
def test_whole_numbers_match_a_geotiff(tmp_path: Path, population: Path) -> None:
    values = np.arange(12, dtype="int16").reshape(3, 4)
    tif = write_tif(tmp_path / "footprint.tif", values)

    from_tif = assign_population(tif, population)
    from_array = assign_population(footprint_array(values), population)

    xr.testing.assert_identical(from_array, from_tif)


@pytest.mark.component
@pytest.mark.parametrize(
    ("dtype", "fill"), [("int16", -32768), ("float32", -9999.0), ("uint8", 255)]
)
def test_a_fill_value_matches_a_geotiff_nodata(
    tmp_path: Path, population: Path, dtype: str, fill: float
) -> None:
    values = np.arange(12).reshape(3, 4).astype(dtype)
    values[0, 1] = fill
    values[2, 3] = fill
    tif = write_tif(tmp_path / "footprint.tif", values, nodata=fill)
    array = footprint_array(values)
    array.attrs["_FillValue"] = fill

    from_tif = assign_population(tif, population)
    from_array = assign_population(array, population)

    xr.testing.assert_identical(from_array, from_tif)
    assert np.isnan(from_array["footprint"].values[0, 1])
    assert np.isnan(from_array["footprint"].values[2, 3])


@pytest.mark.component
def test_cf_packing_matches_decoded_values_and_hazard_selection(
    tmp_path: Path,
) -> None:
    """Raw values, a decoded DataArray, and GeoTIFF select the same people."""
    values = np.array([[300, -9999], [400, 200]], dtype="int16")
    array = footprint_array(values)
    array.attrs.update(scale_factor=0.1, add_offset=5.0, _FillValue=-9999)
    decoded = xr.decode_cf(array.to_dataset(name="hazard"))["hazard"]
    population = write_tif(
        tmp_path / "population.tif", np.array([[3, 7], [11, 13]], dtype="int16")
    )
    tif = write_tif(tmp_path / "footprint.tif", values, nodata=-9999)
    with rasterio.open(tif, "r+") as dataset:
        dataset.scales = (0.1,)
        dataset.offsets = (5.0,)

    result = assign_population(array, population)

    np.testing.assert_array_equal(result["footprint"], [[35.0, np.nan], [45.0, 25.0]])
    assert result["population"].where(result["footprint"] > 40).sum().item() == 11
    xr.testing.assert_identical(result, assign_population(decoded, population))
    xr.testing.assert_identical(result, assign_population(tif, population))
    np.testing.assert_array_equal(array, [[300, -9999], [400, 200]])


@pytest.mark.component
def test_float32_cf_packing_matches_the_decoded_threshold(tmp_path: Path) -> None:
    """Keep the rounding xarray uses before a strict hazard comparison."""
    array = footprint_array(np.array([[300, -9999], [400, 200]], dtype="int16"))
    array.attrs.update(
        scale_factor=np.float32(0.1), add_offset=np.float32(5), _FillValue=-9999
    )
    decoded = xr.decode_cf(array.to_dataset(name="hazard"))["hazard"]
    population = write_tif(
        tmp_path / "population.tif", np.array([[3, 7], [11, 13]], dtype="int16")
    )

    result = assign_population(array, population)

    assert result["population"].where(result["footprint"] > 35).sum().item() == 11
    assert result["footprint"].dtype == np.dtype("float32")
    xr.testing.assert_identical(result, assign_population(decoded, population))


@pytest.mark.component
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_cf_packing_with_nan_fill_matches_the_decoded_threshold(
    tmp_path: Path, dtype: str
) -> None:
    """A declared NaN fill retains xarray's rounding at the threshold."""
    array = footprint_array(np.array([[14, np.nan], [15, 10]], dtype=dtype))
    array.attrs.update(scale_factor=0.1, add_offset=0.0, _FillValue=np.nan)
    decoded = xr.decode_cf(array.to_dataset(name="hazard"))["hazard"]
    population = write_tif(
        tmp_path / "population.tif", np.array([[3, 7], [11, 13]], dtype="int16")
    )

    result = assign_population(array, population)
    control = assign_population(decoded, population)

    selected = result["population"].where(result["footprint"] > 1.4).sum().item()
    assert (
        selected == control["population"].where(control["footprint"] > 1.4).sum().item()
    )
    if dtype == "float32":
        assert selected == 11
    assert result["footprint"].dtype == np.dtype("float32")
    xr.testing.assert_identical(result, control)


@pytest.mark.component
def test_integer_scale_preserves_promotion_with_nan_fill(population: Path) -> None:
    """Keep xarray's arithmetic when NaN fill already ensures a floating dtype."""
    array = footprint_array(np.array([[1.5, np.nan], [1, 0]], dtype="float32"))
    array.attrs.update(scale_factor=np.int64(2**24 + 1), _FillValue=np.nan)
    decoded = xr.decode_cf(array.to_dataset(name="hazard"))["hazard"]

    xr.testing.assert_identical(
        assign_population(array, population), assign_population(decoded, population)
    )


@pytest.mark.component
@pytest.mark.parametrize(
    ("dtype", "kept", "fill", "packing", "expected", "decoded_dtype"),
    [
        (
            "int64",
            2**53,
            2**53 + 1,
            {"scale_factor": 1.0, "add_offset": 0.0},
            2**53,
            "float64",
        ),
        ("uint64", 2**53, 2**53 + 1, {"add_offset": 0.0}, 2**53, "float64"),
        ("int64", -(2**53), -(2**53 + 1), {"add_offset": 0.0}, -(2**53), "float64"),
        (
            "int32",
            2**24 + 1,
            2**24,
            {"scale_factor": np.float32(0.5)},
            2**23,
            "float32",
        ),
    ],
)
@pytest.mark.parametrize("has_fill", [True, False], ids=["present", "unused"])
def test_packed_fill_is_matched_before_float_conversion(
    tmp_path: Path,
    dtype: str,
    kept: int,
    fill: int,
    packing: dict[str, float],
    expected: int,
    decoded_dtype: str,
    has_fill: bool,
) -> None:
    """Retain a valid cell even if its float equals the converted fill value."""
    array = footprint_array(
        np.array([[kept, fill if has_fill else 0], [0, 0]], dtype=dtype)
    )
    array.attrs.update(packing, _FillValue=fill)
    population = write_tif(
        tmp_path / "population.tif", np.array([[3, 7], [11, 13]], dtype="int16")
    )

    result = assign_population(array, population)

    assert result["footprint"].dtype == np.dtype(decoded_dtype)
    np.testing.assert_array_equal(
        result["footprint"], [[expected, np.nan if has_fill else 0], [0, 0]]
    )
    assert result["population"].where(result["footprint"] == expected).sum().item() == 3


@pytest.mark.component
@pytest.mark.parametrize(
    ("dtype", "unsafe"),
    [("int64", 2**53 + 1), ("int64", -(2**53 + 1)), ("uint64", 2**53 + 1)],
)
@pytest.mark.parametrize("with_fill", [False, True], ids=["no-fill", "unused-fill"])
def test_packed_long_integers_outside_exact_range_are_refused(
    population: Path, dtype: str, unsafe: int, with_fill: bool
) -> None:
    """Check valid stored integers before CF scaling can round them."""
    array = footprint_array(np.array([[unsafe, 0], [0, 0]], dtype=dtype))
    array.attrs.update(scale_factor=1.0, add_offset=0.0)
    if with_fill:
        array.attrs["_FillValue"] = abs(unsafe) - 1

    with pytest.raises(ValueError, match="too large to keep exactly"):
        assign_population(array, population)


@pytest.mark.component
@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("scale_factor", np.float32(0.5), 150.0),
        ("scale_factor", 2, 600.0),
        ("add_offset", 5, 305.0),
    ],
)
def test_cf_packing_accepts_one_coefficient(
    population: Path, name: str, value: float, expected: float
) -> None:
    """Use the default scale or offset when that coefficient is absent."""
    array = footprint_array(np.array([[300, -9999], [300, 300]], dtype="int16"))
    array.attrs[name] = value
    array.attrs["_FillValue"] = -9999

    result = assign_population(array, population)

    np.testing.assert_array_equal(
        result["footprint"], [[expected, np.nan], [expected, expected]]
    )


@pytest.mark.component
@pytest.mark.parametrize(
    ("name", "invalid"),
    [("scale_factor", [1, 2]), ("scale_factor", "0.1"), ("add_offset", np.nan)],
)
def test_unusable_cf_packing_coefficients_are_refused(
    population: Path, name: str, invalid: object
) -> None:
    """Raise instead of using a coefficient that cannot decode the values."""
    array = footprint_array(FLOAT_VALUES)
    array.attrs[name] = invalid

    with pytest.raises(ValueError, match=f"{name} must be one finite real number"):
        assign_population(array, population)


@pytest.mark.component
@pytest.mark.parametrize(
    ("name", "value"), [("missing_value", -9999), ("_Unsigned", "true")]
)
@pytest.mark.parametrize("packed", [True, False], ids=["packed", "raw"])
def test_other_cf_packing_metadata_requires_xarray_decoding(
    population: Path, name: str, value: int | str, packed: bool
) -> None:
    """Direct the caller to xarray for metadata we cannot decode.

    Without scale or offset, a raw missing_value such as 32767 would
    otherwise be read as a real hazard value.
    """
    array = footprint_array(np.full((2, 2), 300, dtype="int16"))
    if packed:
        array.attrs.update(scale_factor=0.1)
    array.attrs[name] = value

    with pytest.raises(ValueError, match=rf"{name}.*xarray\.decode_cf"):
        assign_population(array, population)


@pytest.mark.component
def test_a_fill_value_leaves_the_callers_array_alone(population: Path) -> None:
    values = FLOAT_VALUES.copy()
    values[2, 2] = -9999.0
    array = footprint_array(values)
    array.attrs["_FillValue"] = -9999.0

    result = assign_population(array, population)

    assert np.isnan(result["footprint"].values[2, 2])
    assert array.values[2, 2] == -9999.0


@pytest.mark.unit
def test_an_unused_fill_value_keeps_the_values_uncopied() -> None:
    values = FLOAT_VALUES.copy()
    array = footprint_array(values)
    array.attrs["_FillValue"] = -9999.0

    footprint = DataArrayFootprint.from_data_array(array)

    assert np.shares_memory(footprint.values, values)


@pytest.mark.component
@pytest.mark.component
@pytest.mark.parametrize(
    "geo_transform",
    ["nan 1 0 5 0 -1", "10 inf 0 5 0 -1", "10 1 0 5 0 -inf", "10 1 0 nan 0 -1"],
)
def test_a_stored_grid_that_is_not_finite_is_ignored(
    tmp_path: Path, population: Path, geo_transform: str
) -> None:
    tif = write_tif(tmp_path / "footprint.tif", FLOAT_VALUES, nodata=np.nan)
    array = footprint_array(FLOAT_VALUES)
    array.coords["spatial_ref"].attrs["GeoTransform"] = geo_transform

    result = assign_population(array, population)

    xr.testing.assert_equal(result, assign_population(tif, population))


@pytest.mark.component
@pytest.mark.parametrize("geo_transform", ["10 1 0.05 5 0 -1", "10 1 0 5 -0.05 -1"])
def test_rotated_or_sheared_stored_grid_is_rejected(
    population: Path, geo_transform: str
) -> None:
    """Regular one-dimensional coordinates do not override a tilted grid."""
    array = footprint_array(FLOAT_VALUES)
    array.coords["spatial_ref"].attrs["GeoTransform"] = geo_transform

    with pytest.raises(ValueError, match=r"rotated or sheared.*north-up"):
        assign_population(array, population)


@pytest.mark.component
def test_stored_grid_allows_rounding_noise_on_a_single_cell(population: Path) -> None:
    """A one-cell crop can still get its pixel size from rounded metadata."""
    full = footprint_array(FLOAT_VALUES)
    full.coords["spatial_ref"].attrs["GeoTransform"] = "10 1 1e-15 5 -1e-15 -1"
    crop = full.isel(latitude=slice(1, 2), longitude=slice(2, 3))

    result = assign_population(crop, population)

    np.testing.assert_array_equal(result["x"], crop["longitude"])
    np.testing.assert_array_equal(result["y"], crop["latitude"])
    assert (
        result.coords["spatial_ref"].attrs["GeoTransform"]
        == "12.0 1.0 0.0 4.0 0.0 -1.0"
    )


def test_the_values_are_read_only_once(
    population: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lazy array, such as one backed by Dask, is computed only once."""
    reads = []
    to_numpy = xr.DataArray.to_numpy

    def counting_to_numpy(self: xr.DataArray) -> np.ndarray:
        if self.ndim == 2:
            reads.append(self.name)
        return to_numpy(self)

    monkeypatch.setattr(xr.DataArray, "to_numpy", counting_to_numpy)
    array = footprint_array(FLOAT_VALUES)
    array.attrs["_FillValue"] = -9999.0

    assign_population(array, population)

    assert len(reads) == 1


@pytest.mark.component
def test_a_float16_fill_value_is_rounded_like_its_cells(population: Path) -> None:
    values = np.array(FLOAT_VALUES, dtype="float16")
    values[0, 0] = -9999  # float16 stores this as -10000
    array = footprint_array(values)
    array.attrs["_FillValue"] = -9999.0

    result = assign_population(array, population)

    assert result["footprint"].dtype == np.float32
    assert np.isnan(result["footprint"].values[0, 0])
    assert np.isnan(result["footprint"].values).sum() == (
        np.isnan(FLOAT_VALUES).sum() + 1
    )


@pytest.mark.component
@pytest.mark.parametrize("fill", [9_223_372_036_854_775_807, 9_007_199_254_740_993])
def test_a_large_int64_fill_value_keeps_its_exact_value(
    tmp_path: Path, population: Path, fill: int
) -> None:
    values = np.arange(12, dtype="int64").reshape(3, 4)
    values[0, 1] = fill
    array = footprint_array(values)
    array.attrs["_FillValue"] = fill
    expected = values.astype("float64")
    expected[0, 1] = np.nan
    tif = write_tif(tmp_path / "footprint.tif", expected, nodata=np.nan)

    result = assign_population(array, population)

    xr.testing.assert_identical(result, assign_population(tif, population))


@pytest.mark.component
def test_a_fill_value_next_to_it_is_not_missing(population: Path) -> None:
    values = np.full((3, 4), 7, dtype="int64")
    values[0, 1] = 9_007_199_254_740_993
    array = footprint_array(values)
    array.attrs["_FillValue"] = 9_007_199_254_740_992

    with pytest.raises(ValueError, match="too large to keep exactly"):
        assign_population(array, population)


@pytest.mark.component
@pytest.mark.parametrize(
    ("dtype", "fill", "message"),
    [
        ("int8", -32768, "does not fit its int8 values"),
        ("int16", 1.5, "does not fit its int16 values"),
        ("int16", np.nan, "is NaN, but its values are whole numbers"),
        ("float32", "none", "must be one number"),
    ],
)
def test_an_unusable_fill_value_is_refused(
    population: Path, dtype: str, fill: object, message: str
) -> None:
    array = footprint_array(np.zeros((3, 4), dtype=dtype))
    array.attrs["_FillValue"] = fill

    with pytest.raises(ValueError, match=message):
        assign_population(array, population)


@pytest.mark.component
def test_columns_first_is_turned_around(tmp_path: Path, population: Path) -> None:
    tif = write_tif(tmp_path / "footprint.tif", FLOAT_VALUES, nodata=np.nan)
    columns_first = footprint_array(FLOAT_VALUES, dims=("lat", "lon")).transpose()

    result = assign_population(columns_first, population)

    xr.testing.assert_identical(result, assign_population(tif, population))


@pytest.mark.component
def test_a_result_goes_straight_back_in(population: Path) -> None:
    first = assign_population(footprint_array(FLOAT_VALUES), population)

    again = assign_population(first["footprint"], population)

    xr.testing.assert_identical(again, first)


@pytest.mark.component
def test_a_sliced_result_ignores_the_old_grid(tmp_path: Path, population: Path) -> None:
    first = assign_population(footprint_array(FLOAT_VALUES), population)
    part = first["footprint"].isel(y=slice(1, 3), x=slice(1, 4))
    tif = write_tif(
        tmp_path / "part.tif",
        FLOAT_VALUES[1:3, 1:4],
        west=11.0,
        north=4.0,
        nodata=np.nan,
    )

    result = assign_population(part, population)

    xr.testing.assert_identical(result, assign_population(tif, population))


@pytest.mark.component
def test_one_row_uses_the_stored_grid(tmp_path: Path, population: Path) -> None:
    tif = write_tif(tmp_path / "row.tif", FLOAT_VALUES[:1], nodata=np.nan)
    first = assign_population(tif, population)

    again = assign_population(first["footprint"], population)

    xr.testing.assert_identical(again, first)


@pytest.mark.component
@pytest.mark.parametrize(
    ("rows", "columns", "west", "north"),
    [
        (slice(1, 2), slice(None), 10.0, 4.0),
        (slice(None), slice(2, 3), 12.0, 5.0),
        (slice(2, 3), slice(3, 4), 13.0, 3.0),
    ],
    ids=["one row", "one column", "one cell"],
)
def test_a_sliced_single_row_or_column_keeps_the_stored_cell_size(
    tmp_path: Path,
    population: Path,
    rows: slice,
    columns: slice,
    west: float,
    north: float,
) -> None:
    first = assign_population(footprint_array(FLOAT_VALUES), population)
    part = first["footprint"].isel(y=rows, x=columns)
    tif = write_tif(
        tmp_path / "part.tif",
        FLOAT_VALUES[rows, columns],
        west=west,
        north=north,
        nodata=np.nan,
    )

    result = assign_population(part, population)

    xr.testing.assert_identical(result, assign_population(tif, population))


@pytest.mark.component
def test_a_one_row_result_sliced_across_keeps_both_cell_sizes(
    tmp_path: Path, population: Path
) -> None:
    row = write_tif(tmp_path / "row.tif", FLOAT_VALUES[:1], nodata=np.nan)
    first = assign_population(row, population)
    part = first["footprint"].isel(x=slice(1, 3))
    tif = write_tif(
        tmp_path / "part.tif", FLOAT_VALUES[:1, 1:3], west=11.0, nodata=np.nan
    )

    result = assign_population(part, population)

    xr.testing.assert_identical(result, assign_population(tif, population))


@pytest.mark.unit
def test_float32_centers_far_from_zero_are_accepted() -> None:
    """Accept a fine float32 grid near 150 degrees east, rounded only by float32.

    Thirty 0.01-degree centers at ``150 + (i + 0.5) * 0.01`` stored as float32
    sit up to about 1.1e-5 degrees from an even grid, more than a thousandth of
    a cell, only because float32 cannot hold them exactly near 150.
    """
    centers = 150 + (np.arange(30) + 0.5) * 0.01
    array = footprint_array(np.ones((30, 30)), west=150.0, north=-30.0, size=0.01)
    array = array.assign_coords(
        longitude=centers.astype("float32"),
        latitude=array["latitude"].astype("float32"),
    )

    footprint = DataArrayFootprint.from_data_array(array)

    assert footprint.transform.a == pytest.approx(0.01, rel=1e-4)
    assert footprint.transform.c == pytest.approx(150.0, abs=1e-4)


@pytest.mark.component
def test_float32_coordinates_with_rounding_are_accepted(population: Path) -> None:
    values = np.ones((30, 30), dtype="float32")
    array = footprint_array(values, west=9.0, north=6.0, size=0.1)
    array = array.assign_coords(
        latitude=array["latitude"].astype("float32"),
        longitude=array["longitude"].astype("float32"),
    )

    result = assign_population(array, population)

    assert result.sizes == {"y": 30, "x": 30}
    np.testing.assert_allclose(result["x"].to_numpy()[[0, -1]], [9.05, 11.95])


@pytest.mark.component
def test_true_and_false_become_one_and_zero(population: Path) -> None:
    values = np.array([[True, False], [False, True]])

    result = assign_population(footprint_array(values), population)

    np.testing.assert_array_equal(result["footprint"], [[1, 0], [0, 1]])


@pytest.mark.component
def test_dataset_is_refused(population: Path) -> None:
    dataset = footprint_array(FLOAT_VALUES).to_dataset(name="heat")

    with pytest.raises(TypeError, match=r"Dataset.*footprint\['heat'\]"):
        assign_population(cast("Any", dataset), population)


@pytest.mark.component
def test_dataset_with_a_number_for_a_layer_name_shows_a_working_key(
    population: Path,
) -> None:
    dataset = xr.Dataset({1: footprint_array(FLOAT_VALUES)})

    with pytest.raises(TypeError, match=r"footprint\[1\]\. Its layers are: 1\."):
        assign_population(cast("Any", dataset), population)


@pytest.mark.component
def test_extra_dimension_is_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES).expand_dims(time=2)

    with pytest.raises(ValueError, match=r"It has 3: 'time'.*sel\(time=\.\.\.\)"):
        assign_population(array, population)


@pytest.mark.component
def test_single_band_dimension_is_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES).expand_dims(band=1)

    with pytest.raises(ValueError, match=r"isel\(band=0\)"):
        assign_population(array, population)


@pytest.mark.component
def test_unknown_dimension_names_are_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES, dims=("row", "column"))

    with pytest.raises(ValueError, match="must be named 'y' and 'x'"):
        assign_population(array, population)


@pytest.mark.component
def test_missing_spatial_ref_is_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES, crs=None)

    with pytest.raises(ValueError, match=r"no 'spatial_ref'.*does not guess"):
        assign_population(array, population)


@pytest.mark.component
def test_spatial_ref_without_wkt_is_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES).assign_coords(spatial_ref=0)

    with pytest.raises(ValueError, match="no 'crs_wkt'"):
        assign_population(array, population)


@pytest.mark.component
def test_spatial_ref_with_bad_wkt_is_refused(population: Path) -> None:
    bad = xr.DataArray(0, attrs={"crs_wkt": "not a map system"})
    array = footprint_array(FLOAT_VALUES).assign_coords(spatial_ref=bad)

    with pytest.raises(ValueError, match="Rasterio can read"):
        assign_population(array, population)


@pytest.mark.component
def test_gdal_spatial_ref_attribute_is_read(tmp_path: Path, population: Path) -> None:
    gdal_style = xr.DataArray(0, attrs={"spatial_ref": WGS84.to_wkt()})
    array = footprint_array(FLOAT_VALUES).assign_coords(spatial_ref=gdal_style)
    tif = write_tif(tmp_path / "footprint.tif", FLOAT_VALUES, nodata=np.nan)

    result = assign_population(array, population)

    xr.testing.assert_identical(result, assign_population(tif, population))


@pytest.mark.component
def test_uneven_spacing_is_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES)
    array = array.assign_coords(longitude=[10.5, 11.5, 12.5, 14.5])

    with pytest.raises(ValueError, match="'longitude' values are not evenly spaced"):
        assign_population(array, population)


@pytest.mark.component
def test_repeated_coordinates_are_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES[:, :2])
    array = array.assign_coords(longitude=[10.5, 10.5])

    with pytest.raises(ValueError, match="not evenly spaced"):
        assign_population(array, population)


@pytest.mark.unit
@pytest.mark.parametrize("stored", [False, True], ids=["inferred", "stored"])
@pytest.mark.parametrize(
    "columns",
    [[6000000, 6000001, 6000001, 6000003], [6000000, 6000000.5, 6000001, 6000003]],
    ids=["repeated", "uneven"],
)
def test_misplaced_float32_centers_are_refused_despite_rounding(
    stored: bool, columns: list[float]
) -> None:
    """Rounding room must not let a repeated or unevenly spaced center through.

    Near 6,000,000, float32 numbers are 0.5 apart. Both sets of centers can
    be held exactly, so a center that is a whole unit away from where an
    even grid puts it is misplaced, not rounded.
    """
    columns = np.array(columns, dtype="float32")
    reference = spatial_ref()
    if stored:
        reference.attrs["GeoTransform"] = "5999999.5 1 0 6 0 -1"
    array = xr.DataArray(
        np.ones((2, 4), dtype="float32"),
        dims=("y", "x"),
        coords={"y": [5.5, 4.5], "x": columns, "spatial_ref": reference},
    )

    with pytest.raises(ValueError, match="not evenly spaced"):
        DataArrayFootprint.from_data_array(array)


@pytest.mark.unit
def test_a_stored_grid_off_by_float32_rounding_is_not_reused() -> None:
    """A stored grid that misses the centers by more than rounding is replaced.

    Near 6,000,000, float32 numbers are 0.5 apart and these centers are held
    exactly. The stored GeoTransform's 0.75 rows put the last center a whole
    0.5 away, so the grid must come from the centers instead.
    """
    reference = spatial_ref()
    reference.attrs["GeoTransform"] = "10 1 0 6000001.375 0 -0.75"
    array = xr.DataArray(
        np.ones((3, 2), dtype="float32"),
        dims=("y", "x"),
        coords={
            "y": np.array([6000001, 6000000.5, 6000000], dtype="float32"),
            "x": [10.5, 11.5],
            "spatial_ref": reference,
        },
    )

    transform = DataArrayFootprint.from_data_array(array).transform

    assert (transform.f, transform.e) == (6000001.25, -0.5)


@pytest.mark.component
def test_rows_running_south_to_north_are_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES).sortby("latitude")

    with pytest.raises(ValueError, match=r"sortby\('latitude', ascending=False\)"):
        assign_population(array, population)


@pytest.mark.component
def test_columns_running_east_to_west_are_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES).sortby("longitude", ascending=False)

    with pytest.raises(ValueError, match=r"sortby\('longitude'\)"):
        assign_population(array, population)


@pytest.mark.component
def test_one_cell_without_a_stored_grid_is_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES[:1])

    with pytest.raises(ValueError, match="only one cell along 'latitude'"):
        assign_population(array, population)


@pytest.mark.component
def test_missing_coordinate_values_are_refused(population: Path) -> None:
    array = footprint_array(FLOAT_VALUES).drop_vars("longitude")

    with pytest.raises(ValueError, match="no coordinate values for its 'longitude'"):
        assign_population(array, population)


@pytest.mark.component
def test_coordinates_on_the_wrong_dimension_are_refused(population: Path) -> None:
    array = xr.DataArray(
        np.zeros((2, 3)),
        dims=("y", "x"),
        coords={
            "x": ("y", [10.5, 11.5]),
            "y": ("x", [4.5, 3.5, 2.5]),
            "spatial_ref": spatial_ref(),
        },
    )

    with pytest.raises(ValueError, match="must run along the 'y' dimension"):
        assign_population(array, population)


@pytest.mark.component
@pytest.mark.parametrize("dim", ["latitude", "longitude"])
def test_an_empty_selection_is_refused(population: Path, dim: str) -> None:
    array = footprint_array(FLOAT_VALUES).isel({dim: slice(0, 0)})

    with pytest.raises(ValueError, match=f"no cells along '{dim}'"):
        assign_population(array, population)


@pytest.mark.component
def test_text_values_are_refused(population: Path) -> None:
    array = footprint_array(np.array([["a", "b"], ["c", "d"]]))

    with pytest.raises(TypeError, match="must hold numbers"):
        assign_population(array, population)


@pytest.mark.component
def test_footprint_band_is_refused(population: Path) -> None:
    with pytest.raises(ValueError, match="footprint_band does not apply"):
        assign_population(footprint_array(FLOAT_VALUES), population, footprint_band=1)


@pytest.mark.unit
@given(
    rows=st.integers(min_value=2, max_value=40),
    columns=st.integers(min_value=2, max_value=40),
    size=st.floats(min_value=1e-4, max_value=10),
    west=st.floats(min_value=-180, max_value=170),
    north=st.floats(min_value=-80, max_value=90),
)
def test_cell_centers_give_back_the_grid(
    rows: int, columns: int, size: float, west: float, north: float
) -> None:
    """Any evenly spaced, north-up set of centers gives back its own grid."""
    array = footprint_array(
        np.zeros((rows, columns)), west=west, north=north, size=size
    )

    transform = DataArrayFootprint.from_data_array(array).transform

    expected = from_origin(west, north, size, size)
    np.testing.assert_allclose(transform[:6], expected[:6], rtol=1e-9, atol=1e-9 * size)


# Two layouts of population cells under the footprint grid. "aligned" puts
# whole 0.1 degree population cells inside 1 degree footprint cells. "split"
# shifts the population cells by half a cell under quarter-degree cells like
# ERA5's, so many population cells straddle a footprint edge and must be
# shared between two or four footprint cells.
GRID_LAYOUTS = {
    "aligned": {"population_west": 9.0, "population_north": 6.0, "cell": 1.0},
    "split": {"population_west": 9.05, "population_north": 6.05, "cell": 0.25},
}


@pytest.mark.component
@pytest.mark.parametrize("layout", sorted(GRID_LAYOUTS))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_matches_the_gridded_table_route(
    tmp_path: Path, seed: int, layout: str
) -> None:
    """The xarray, pandas and shape routes agree on a longitude-latitude grid.

    The table route sums the population into whole-globe cells with its own
    windowing code and merges them on exact keys with pandas, as the docs
    show. The DataArray route moves the population onto the footprint grid
    with GDAL. The shape route counts the people in each cell drawn as a
    square. All three should give the same people and the same missing-data
    share in every cell, including where population cells are split.
    """
    grid = GRID_LAYOUTS[layout]
    cell = grid["cell"]
    rng = np.random.default_rng(seed)
    counts = rng.uniform(0, 500, size=(40, 40))
    counts[rng.random(counts.shape) < 0.2] = -9999.0
    population = write_tif(
        tmp_path / "population.tif",
        counts,
        west=grid["population_west"],
        north=grid["population_north"],
        size=0.1,
        nodata=-9999.0,
    )
    values = rng.uniform(20, 45, size=(3, 3)).astype("float32")
    footprint = footprint_array(
        values, west=10.0 - cell / 2, north=5.0 + cell / 2, size=cell
    )

    raster = assign_population(footprint, population)
    people = sum_population_to_grid(population, cell_size=cell)
    table = footprint.drop_vars("spatial_ref").to_dataframe(name="heat").reset_index()
    joined = table.merge(
        people,
        on=["longitude", "latitude"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    assert (joined["_merge"] == "both").all()
    squares = gpd.GeoDataFrame(
        table,
        geometry=shapely.box(
            table.longitude - cell / 2,
            table.latitude - cell / 2,
            table.longitude + cell / 2,
            table.latitude + cell / 2,
        ),
        crs=WGS84,
    )
    shapes = assign_population(squares, population)

    from_table = joined.set_index(["latitude", "longitude"])["population"]
    from_raster = (
        raster["population"]
        .rename(y="latitude", x="longitude")
        .to_series()
        .reindex(from_table.index)
    )
    from_shapes = shapes.set_index(["latitude", "longitude"])["population"]
    np.testing.assert_allclose(from_raster, from_table, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(
        from_shapes.reindex(from_table.index), from_table, rtol=1e-9, atol=1e-6
    )
    np.testing.assert_allclose(
        shapes["population_data_fraction"],
        joined["population_data_fraction"],
        rtol=1e-9,
        atol=1e-9,
    )
    assert raster.attrs["population_assignment"]["population_data_fraction"] == (
        pytest.approx(joined["population_data_fraction"].mean(), rel=1e-9)
    )
