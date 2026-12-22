"""Tests for raster population assignment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import Affine, from_bounds, from_origin
from rasterio.warp import transform_bounds

from population_exposure import (
    MissingPopulationDataError,
    PartialCoverageError,
    PopulationGrid,
    _blocks,
    assign_population,
)
from population_exposure.raster import normalize_raster_source
from tests.raster_arrays import raster_arrays

if TYPE_CHECKING:
    from pathlib import Path


def write_raster(
    path: Path,
    values: np.ndarray,
    *,
    crs: str | None = "EPSG:3857",
    transform=None,
    nodata: float | int | None = -9999,
    tags: dict[str, str] | None = None,
    unit: str | None = None,
) -> Path:
    """Write a tiny one- or multiband GeoTIFF."""
    data = np.asarray(values)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=data.dtype,
        crs=crs,
        transform=transform or from_origin(0, data.shape[1], 1, 1),
        nodata=nodata,
    ) as dataset:
        dataset.write(data)
        if tags:
            dataset.update_tags(1, **tags)
        if unit:
            dataset.set_band_unit(1, unit)
    return path


def base_rasters(tmp_path: Path) -> tuple[Path, Path]:
    """Write matching tiny footprint and population rasters."""
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.array([[10, 20], [30, 40]], dtype=np.int16),
        nodata=-32768,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    return footprint, population


def test_same_grid_returns_a_finished_dataset(tmp_path: Path) -> None:
    footprint, population = base_rasters(tmp_path)

    result = assign_population(footprint, population)

    assert isinstance(result, xr.Dataset)
    assert dict(result.sizes) == {"y": 2, "x": 2}
    assert list(result.data_vars) == ["footprint", "population"]
    np.testing.assert_array_equal(result["x"], [0.5, 1.5])
    np.testing.assert_array_equal(result["y"], [1.5, 0.5])
    assert result["footprint"].dtype == np.float32
    np.testing.assert_array_equal(result["footprint"], [[10, 20], [30, 40]])
    np.testing.assert_array_equal(result["population"], [[1.0, 2.0], [3.0, 4.0]])
    assert result["population"].attrs["grid_mapping"] == "spatial_ref"
    spatial_ref = result["spatial_ref"].attrs
    assert rasterio.CRS.from_wkt(spatial_ref["crs_wkt"]).to_string() == "EPSG:3857"
    assert spatial_ref["GeoTransform"] == "0.0 1.0 0.0 2.0 0.0 -1.0"
    assert result.attrs["population_assignment"] == {
        "method": "raster_sum_resampling",
        "population_crs": "EPSG:3857",
        "population_band": 1,
        "footprint_band": 1,
        "reprojected": False,
        "partial_coverage_allowed": False,
        "missing_population_data_allowed": False,
        "population_coverage_fraction": 1.0,
        "population_data_fraction": 1.0,
        "source_total": 10.0,
        "covered_total": 10.0,
        "aligned_total": 10.0,
        "conservation_tolerance": 1e-6,
        "conservation_relative_difference": 0.0,
    }
    assert result.attrs["population_source"]["source_id"] == "custom"
    assert len(result.attrs["population_source"]["local_sha256"]) == 64


@pytest.mark.parametrize("offset", [0.0, 1.0])
@pytest.mark.parametrize("explicit_mask", [False, True])
def test_packed_footprint_uses_selected_band_in_physical_units(
    tmp_path: Path, offset: float, explicit_mask: bool
) -> None:
    """Decode the selected band and preserve its no-data cells."""
    _, population = base_rasters(tmp_path)
    first = [[1, 2], [3, 4]]
    second = [[600, 700], [-32768, 200]]
    footprint = write_raster(
        tmp_path / "packed.tif",
        np.array([first, second], dtype=np.int16),
        nodata=-32768,
    )
    with rasterio.open(footprint, "r+") as dataset:
        dataset.scales = (2.0, 0.01)
        dataset.offsets = (100.0, offset)
        if explicit_mask:
            dataset.nodata = None
            dataset.write_mask(np.array([[255, 255], [0, 255]], dtype=np.uint8))

    result = assign_population(footprint, population, footprint_band=2)
    with PopulationGrid(population) as grid, rasterio.open(footprint) as reader:
        from_grid = assign_population(reader, grid, footprint_band=2)

    xr.testing.assert_identical(result, from_grid)
    assert result.footprint.dtype == np.float64
    np.testing.assert_array_equal(
        result.footprint, [[6 + offset, 7 + offset], [np.nan, 2 + offset]]
    )
    assert result.population.where(result.footprint > 6 + offset).sum().item() == 2
    assert result.population.sum().item() == 10
    assert result.attrs["population_assignment"]["source_total"] == 10


def test_footprint_no_data_becomes_nan(tmp_path: Path) -> None:
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.array([[-32768, 20], [30, 40]], dtype=np.int16),
        nodata=-32768,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )

    result = assign_population(footprint, population)

    assert np.isnan(result["footprint"].item(0))
    assert result["population"].item(0) == 1.0


def test_large_whole_numbers_keep_their_value(tmp_path: Path) -> None:
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.array([[16_777_217, 2], [3, 4]], dtype=np.int32),
        nodata=None,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )

    result = assign_population(footprint, population)

    assert result["footprint"].dtype == np.float64
    assert result["footprint"].item(0) == 16_777_217


def test_a_64_bit_value_float64_can_hold_is_kept(tmp_path: Path) -> None:
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.array([[2**53, 2], [3, 4]], dtype=np.int64),
        nodata=None,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )

    result = assign_population(footprint, population)

    assert int(result["footprint"].item(0)) == 2**53


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_a_64_bit_value_too_large_to_keep_is_refused(
    tmp_path: Path, dtype: type
) -> None:
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.array([[2**53 + 1, 2], [3, 4]], dtype=dtype),
        nodata=None,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )

    with pytest.raises(ValueError, match="too large to keep exactly"):
        assign_population(footprint, population)


def test_rotated_footprint_is_refused(tmp_path: Path) -> None:
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((2, 2), dtype=np.int16),
        transform=Affine(1, 0.1, 0, 0, -1, 2),
        nodata=-32768,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )

    with pytest.raises(ValueError, match="rotated or sheared"):
        assign_population(footprint, population)


def test_different_crs_and_resolution_preserve_counts(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
    )
    bounds = transform_bounds("EPSG:4326", "EPSG:3857", 0, 0, 2, 2)
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.arange(16, dtype=np.int16).reshape(4, 4),
        transform=from_bounds(*bounds, 4, 4),
        nodata=-32768,
    )

    result = assign_population(footprint, population, allow_reprojection=True)
    footprint_values, aligned = raster_arrays(result)

    assert footprint_values.shape == aligned.shape == (4, 4)
    assert result.attrs["population_assignment"]["reprojected"] is True
    # exactextract stores partial coverage fractions in single precision.
    assert float(aligned.sum()) == pytest.approx(10.0, rel=5e-8)
    assert result.attrs["population_assignment"]["covered_total"] == pytest.approx(10.0)
    assert result.attrs["population_assignment"]["aligned_total"] == pytest.approx(10.0)


def test_raster_record_has_no_complete_flags(tmp_path: Path) -> None:
    """The fractions already say complete (exactly 1.0), so no flag keys exist."""
    footprint, population = base_rasters(tmp_path)

    result = assign_population(footprint, population)

    record = result.attrs["population_assignment"]
    assert not [key for key in record if key.endswith("_complete")]
    assert "population_data_fraction" in record
    assert "population_coverage_fraction" in record


def test_partial_extent_and_nodata_are_accounted_for(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, -9999.0], [3.0, 4.0]]),
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int16),
        transform=from_origin(0, 2, 1, 1),
        nodata=-32768,
    )

    with pytest.raises(PartialCoverageError, match="reaches outside"):
        assign_population(footprint, population)

    result = assign_population(footprint, population, allow_partial_coverage=True)
    _, aligned = raster_arrays(result)

    assert float(aligned.sum()) == 8.0
    assert aligned.mask[:, 2].all()
    assert result.attrs["population_assignment"]["source_total"] == 8.0
    assert result.attrs["population_assignment"]["covered_total"] == 8.0
    assert result.attrs["population_assignment"]["aligned_total"] == 8.0
    # Two of three columns are inside the population raster, and one of those
    # four covered cells is no-data.
    assert result.attrs["population_assignment"][
        "population_coverage_fraction"
    ] == pytest.approx(2 / 3)
    assert result.attrs["population_assignment"]["population_coverage_fraction"] < 1.0
    assert result.attrs["population_assignment"][
        "population_data_fraction"
    ] == pytest.approx(0.5)
    assert result.attrs["population_assignment"]["population_data_fraction"] < 1.0


def test_fully_outside_raster_raises_coverage_error_by_default(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((2, 2), dtype=np.int16),
        transform=from_origin(10, 12, 1, 1),
        nodata=-32768,
    )

    with pytest.raises(PartialCoverageError) as caught:
        assign_population(footprint, population)

    message = str(caught.value)
    assert "entirely outside" in message
    assert "Footprint edges" in message
    assert "Population edges" in message


def test_footprint_over_only_nodata_is_not_reported_as_zero(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[-9999.0, 2.0], [3.0, 4.0]]),
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((1, 1), dtype=np.int16),
        transform=from_origin(0, 2, 1, 1),
        nodata=-32768,
    )

    with pytest.raises(MissingPopulationDataError, match="no values anywhere"):
        assign_population(footprint, population)

    result = assign_population(
        footprint,
        population,
        allow_missing_population_data=True,
    )
    _, aligned = raster_arrays(result)

    assert result.attrs["population_assignment"]["covered_total"] == pytest.approx(0.0)
    assert result.attrs["population_assignment"]["aligned_total"] == pytest.approx(0.0)
    assert result.attrs["population_assignment"]["population_coverage_fraction"] == 1.0
    assert result.attrs["population_assignment"][
        "population_data_fraction"
    ] == pytest.approx(0.0)
    assert result.attrs["population_assignment"]["population_data_fraction"] < 1.0
    assert bool(np.ma.getmaskarray(aligned).item()) is True


def test_footprint_over_true_zero_population_stays_zero(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[0.0, 2.0], [3.0, 4.0]]),
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((1, 1), dtype=np.int16),
        transform=from_origin(0, 2, 1, 1),
        nodata=-32768,
    )

    result = assign_population(footprint, population)
    _, aligned = raster_arrays(result)

    assert result.attrs["population_assignment"]["covered_total"] == pytest.approx(0.0)
    assert result.attrs["population_assignment"]["aligned_total"] == pytest.approx(0.0)
    assert result.attrs["population_assignment"][
        "population_data_fraction"
    ] == pytest.approx(1.0)
    assert result.attrs["population_assignment"]["population_data_fraction"] == 1.0
    assert bool(np.ma.getmaskarray(aligned).item()) is False
    assert aligned.item() == pytest.approx(0.0)


def test_fractional_partial_extent_is_conserved(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((2, 3), dtype=np.uint8),
        transform=from_origin(0, 2, 0.5, 1),
        nodata=255,
    )

    result = assign_population(footprint, population)
    _, aligned = raster_arrays(result)

    assert float(aligned.sum()) == pytest.approx(7.0)
    assert result.attrs["population_assignment"]["covered_total"] == pytest.approx(7.0)


def test_multiband_footprint_requires_explicit_band(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.array(
            [
                [[1, 2], [3, 4]],
                [[10, 20], [30, 40]],
            ],
            dtype=np.int16,
        ),
        nodata=-32768,
    )

    with pytest.raises(ValueError, match="more than one band"):
        assign_population(footprint, population)

    result = assign_population(footprint, population, footprint_band=2)

    assert result.attrs["population_assignment"]["footprint_band"] == 2
    np.testing.assert_array_equal(raster_arrays(result)[0], [[10, 20], [30, 40]])


def test_invalid_footprint_band_fails(tmp_path: Path) -> None:
    footprint, population = base_rasters(tmp_path)

    with pytest.raises(ValueError, match="between 1 and 1"):
        assign_population(footprint, population, footprint_band=2)


def test_missing_crs_and_transform_fail(tmp_path: Path) -> None:
    population = write_raster(
        tmp_path / "population.tif",
        np.ones((2, 2)),
    )
    no_crs = write_raster(
        tmp_path / "no-crs.tif",
        np.ones((2, 2)),
        crs=None,
    )
    with pytest.warns(rasterio.errors.NotGeoreferencedWarning):
        identity = write_raster(
            tmp_path / "identity.tif",
            np.ones((2, 2)),
            transform=rasterio.Affine.identity(),
        )

    with pytest.raises(ValueError, match="must define a CRS"):
        assign_population(no_crs, population)
    with pytest.raises(ValueError, match="georeferencing transform"):
        assign_population(identity, population)


def test_population_missing_crs_and_invalid_nodata_fail(tmp_path: Path) -> None:
    footprint, _ = base_rasters(tmp_path)
    missing_crs = write_raster(
        tmp_path / "missing-crs.tif",
        np.ones((2, 2)),
        crs=None,
    )
    invalid_nodata = write_raster(
        tmp_path / "invalid-nodata.tif",
        np.ones((2, 2)),
        nodata=np.inf,
    )

    with pytest.raises(ValueError, match="population raster must define a CRS"):
        assign_population(footprint, missing_crs)
    with pytest.raises(ValueError, match="no-data value must be a real number or NaN"):
        assign_population(footprint, invalid_nodata)


def test_population_must_have_one_band(tmp_path: Path) -> None:
    footprint, _ = base_rasters(tmp_path)
    population = write_raster(
        tmp_path / "population-multiband.tif",
        np.ones((2, 2, 2)),
    )

    with pytest.raises(ValueError, match="exactly one band of counts"):
        assign_population(footprint, population)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.array([[1.0, np.inf], [3.0, 4.0]]), "must be real numbers"),
        (np.array([[1.0, -0.1], [3.0, 4.0]]), "cannot be negative"),
        (np.full((2, 2), -9999.0), "at least one cell with a valid count"),
    ],
)
def test_invalid_population_cells_fail(
    tmp_path: Path,
    values: np.ndarray,
    message: str,
) -> None:
    footprint, _ = base_rasters(tmp_path)
    population = write_raster(tmp_path / "bad-population.tif", values)

    with pytest.raises(ValueError, match=message):
        assign_population(footprint, population)


def test_density_metadata_is_rejected(tmp_path: Path) -> None:
    footprint, _ = base_rasters(tmp_path)
    population = write_raster(
        tmp_path / "density.tif",
        np.ones((2, 2)),
        tags={"population_semantics": "density"},
    )

    with pytest.raises(ValueError, match="population_semantics=count"):
        assign_population(footprint, population)


def test_density_band_unit_is_rejected(tmp_path: Path) -> None:
    footprint, _ = base_rasters(tmp_path)
    population = write_raster(
        tmp_path / "density-unit.tif",
        np.ones((2, 2)),
        unit="people/km2",
    )

    with pytest.raises(ValueError, match="describes density"):
        assign_population(footprint, population)


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        ({"units": "people per km²"}, "describes density"),
        ({"population_semantics": "density"}, "population_semantics=count"),
    ],
)
def test_density_labels_on_the_whole_file_are_rejected(
    tmp_path: Path, tags: dict[str, str], message: str
) -> None:
    """A label on the file, not the band, is checked too."""
    footprint, _ = base_rasters(tmp_path)
    population = write_raster(tmp_path / "file-label.tif", np.ones((2, 2)))
    with rasterio.open(population, "r+") as dataset:
        dataset.update_tags(**tags)

    with pytest.raises(ValueError, match=message):
        assign_population(footprint, population)


def test_a_footprint_reader_remains_open(tmp_path: Path) -> None:
    footprint_path, population_path = base_rasters(tmp_path)

    with rasterio.open(footprint_path) as footprint:
        result = assign_population(footprint, population_path)
        assert not footprint.closed
        raster_arrays(result)
        assert not footprint.closed


def test_path_inputs_remain_unchanged(tmp_path: Path) -> None:
    footprint, population = base_rasters(tmp_path)
    footprint_before = footprint.read_bytes()
    population_before = population.read_bytes()

    result = assign_population(footprint, population)
    raster_arrays(result)

    assert footprint.read_bytes() == footprint_before
    assert population.read_bytes() == population_before


def test_missing_and_unsupported_paths_fail(tmp_path: Path) -> None:
    _, population = base_rasters(tmp_path)
    unsupported = tmp_path / "footprint.csv"
    unsupported.write_text("not,a,map\n")

    with pytest.raises(ValueError, match="does not exist"):
        assign_population(tmp_path / "missing.tif", population)
    with pytest.raises(
        ValueError, match=r"must be a GeoTIFF ending in \.tif or \.tiff"
    ):
        assign_population(unsupported, population)


def test_population_column_names_the_population_variable(tmp_path: Path) -> None:
    footprint, population = base_rasters(tmp_path)

    result = assign_population(footprint, population, population_column="people")

    assert list(result.data_vars) == ["footprint", "people"]
    np.testing.assert_array_equal(result["people"], [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize("name", ["footprint", "x", "y", "spatial_ref"])
def test_population_column_cannot_take_a_name_the_result_uses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    footprint, population = base_rasters(tmp_path)

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the name should be refused before any warping")

    monkeypatch.setattr(_blocks.AlignedPopulation, "read_grid", fail)

    with pytest.raises(ValueError, match=f"cannot be '{name}'"):
        assign_population(footprint, population, population_column=name)


def test_raster_rejects_tabular_population_and_vector_option(
    tmp_path: Path,
) -> None:
    footprint, population = base_rasters(tmp_path)
    tabular_population = pd.DataFrame({"population": [1]})

    with pytest.raises(TypeError, match="population raster"):
        assign_population(footprint, tabular_population)
    with pytest.raises(ValueError, match="allow_overlaps applies only to vector"):
        assign_population(footprint, population, allow_overlaps=True)

    with rasterio.open(footprint) as footprint_reader:
        with pytest.raises(TypeError, match="population raster"):
            assign_population(
                footprint_reader,
                tabular_population,
            )
        with pytest.raises(ValueError, match="allow_overlaps applies only to vector"):
            assign_population(footprint_reader, population, allow_overlaps=True)


def test_bad_population_sources_fail(tmp_path: Path) -> None:
    footprint, population_path = base_rasters(tmp_path)
    unsupported = tmp_path / "population.csv"
    unsupported.write_text("population\n1\n")
    corrupt = tmp_path / "corrupt.tif"
    corrupt.write_text("not a raster")

    with pytest.raises(ValueError, match="does not exist"):
        assign_population(footprint, tmp_path / "missing.tif")
    with pytest.raises(ValueError, match="must be a GeoTIFF"):
        assign_population(footprint, unsupported)
    with pytest.raises(TypeError, match="catalog choice"):
        assign_population(footprint, object())  # type: ignore[arg-type]
    with (
        rasterio.open(population_path) as reader,
        pytest.raises(TypeError, match=r"reader is not accepted.*pe\.PopulationGrid"),
    ):
        assign_population(footprint, cast("Any", reader))
    with pytest.raises(ValueError, match="could not be opened"):
        assign_population(corrupt, footprint)


def test_low_level_raster_source_validation_is_explicit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        normalize_raster_source(tmp_path / "missing.tif", parameter="population")
    with pytest.raises(TypeError, match="GeoTIFF path or open Rasterio"):
        normalize_raster_source(object(), parameter="population")  # type: ignore[arg-type]


def test_closed_readers_fail_without_being_reopened(tmp_path: Path) -> None:
    footprint_path, population_path = base_rasters(tmp_path)
    footprint = rasterio.open(footprint_path)
    footprint.close()

    with pytest.raises(ValueError, match="footprint raster reader is closed"):
        assign_population(footprint, population_path)

    with rasterio.open(footprint_path) as open_footprint:
        result = assign_population(open_footprint, population_path)
    # The result is finished before the call returns, so it still works after
    # the reader it came from is closed.
    np.testing.assert_array_equal(result["population"], [[1.0, 2.0], [3.0, 4.0]])


def test_conservation_failure_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    footprint, population = base_rasters(tmp_path)
    monkeypatch.setattr(
        _blocks.AlignedPopulation,
        "read_grid",
        lambda _self, grid: np.zeros(grid.shape),
    )

    with pytest.raises(ValueError, match="Population was not conserved"):
        assign_population(footprint, population)


def test_same_grid_keeps_counts_equal_to_nodata_under_explicit_mask(
    tmp_path: Path,
) -> None:
    """A mask marking both cells valid overrides the band's no-data tag."""
    transform = from_origin(-0.5, 0.5, 1, 1)
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((1, 2)),
        crs="EPSG:4326",
        transform=transform,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.array([[100, 1]], dtype="uint16"),
        crs="EPSG:4326",
        transform=transform,
        nodata=100,
    )
    with rasterio.open(population, "r+") as dataset:
        dataset.write_mask(np.full((1, 2), 255, dtype="uint8"))

    result = assign_population(footprint, population)

    np.testing.assert_array_equal(result["population"], [[100, 1]])
    report = result.attrs["population_assignment"]
    assert report["method"] == "raster_source_cell_overlap"
    assert report["reprojected"] is False
    assert report["population_data_fraction"] == 1.0
    assert (
        report["source_total"]
        == report["covered_total"]
        == report["aligned_total"]
        == 101.0
    )


@pytest.mark.parametrize("nodata", [None, 8])
def test_same_crs_resampling_honors_masks_across_batches(
    tmp_path: Path, nodata: int | None
) -> None:
    """Area-weighted sums preserve valid zeros and exclude masked zeros and counts."""
    source = np.tile(np.array([[0, 16, 8, 0]], dtype="uint16"), (1, 24))
    mask = np.tile(np.array([[255, 0, 255, 0]], dtype="uint8"), (1, 24))
    population = write_raster(
        tmp_path / "population.tif",
        source,
        transform=from_origin(0, 1, 1, 1),
        nodata=nodata,
    )
    with rasterio.open(population, "r+") as dataset:
        dataset.write_mask(mask)
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones((1, 128)),
        transform=from_origin(0, 1, 0.75, 1),
    )
    # A target cell is three quarters of a source cell wide. Repeat the
    # 12-source-cell pattern across multiple 32-column extraction batches.
    expected = []
    for column in range(128):
        left, right = column * 0.75, (column + 1) * 0.75
        inputs = [
            value * (min(right, i + 1) - max(left, i))
            for i, value in enumerate(source[0])
            if mask[0, i] and left < i + 1 and i < right
        ]
        expected.append(sum(inputs) if inputs else np.nan)

    result = assign_population(footprint, population)

    np.testing.assert_allclose(result["population"], [expected])
    report = result.attrs["population_assignment"]
    assert report["population_data_fraction"] == 0.5
    assert (
        report["source_total"]
        == report["covered_total"]
        == report["aligned_total"]
        == 192.0
    )
