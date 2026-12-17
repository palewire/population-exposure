"""Tests for raster population assignment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import transform_bounds

from population_exposure import (
    MissingPopulationDataError,
    PartialCoverageError,
    RasterAssignment,
    _blocks,
    assign_population,
)
from population_exposure.raster import normalize_raster_source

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


def test_same_grid_returns_lazy_aligned_result(tmp_path: Path) -> None:
    footprint, population = base_rasters(tmp_path)

    result = assign_population(footprint, population)

    assert isinstance(result, RasterAssignment)
    assert result.shape == (2, 2)
    assert result.crs.to_string() == "EPSG:3857"
    assert result.footprint_band == 1
    footprint_values, population_values = result.read()
    np.testing.assert_array_equal(footprint_values, [[10, 20], [30, 40]])
    np.testing.assert_array_equal(population_values, [[1.0, 2.0], [3.0, 4.0]])
    assert {
        key: value for key, value in result.attrs.items() if key != "population_source"
    } == {
        "population_assignment": "raster_sum_resampling",
        "population_name": "population",
        "population_source_total": 10.0,
        "population_covered_total": 10.0,
        "population_aligned_total": 10.0,
        "population_conservation_tolerance": 1e-6,
        "population_conservation_relative_difference": 0.0,
        "population_coverage_fraction": 1.0,
        "population_coverage_complete": True,
        "population_data_fraction": 1.0,
        "population_data_complete": True,
        "population_reprojected": False,
        "population_partial_coverage_allowed": False,
        "population_missing_data_allowed": False,
    }
    assert result.attrs["population_source"]["source_id"] == "custom"
    assert len(result.attrs["population_source"]["local_sha256"]) == 64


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
    footprint_values, aligned = result.read()

    assert footprint_values.shape == aligned.shape == (4, 4)
    assert result.attrs["population_reprojected"] is True
    assert float(aligned.sum()) == pytest.approx(10.0, rel=1e-12)
    assert result.attrs["population_covered_total"] == pytest.approx(10.0)
    assert result.attrs["population_aligned_total"] == pytest.approx(10.0)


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
    _, aligned = result.read()

    assert float(aligned.sum()) == 8.0
    assert aligned.mask[:, 2].all()
    assert result.attrs["population_source_total"] == 8.0
    assert result.attrs["population_covered_total"] == 8.0
    assert result.attrs["population_aligned_total"] == 8.0
    # Two of three columns are inside the population raster, and one of those
    # four covered cells is no-data.
    assert result.attrs["population_coverage_fraction"] == pytest.approx(2 / 3)
    assert result.attrs["population_coverage_complete"] is False
    assert result.attrs["population_data_fraction"] == pytest.approx(0.5)
    assert result.attrs["population_data_complete"] is False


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
    _, aligned = result.read()

    assert result.attrs["population_covered_total"] == pytest.approx(0.0)
    assert result.attrs["population_aligned_total"] == pytest.approx(0.0)
    assert result.attrs["population_coverage_complete"] is True
    assert result.attrs["population_data_fraction"] == pytest.approx(0.0)
    assert result.attrs["population_data_complete"] is False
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
    _, aligned = result.read()

    assert result.attrs["population_covered_total"] == pytest.approx(0.0)
    assert result.attrs["population_aligned_total"] == pytest.approx(0.0)
    assert result.attrs["population_data_fraction"] == pytest.approx(1.0)
    assert result.attrs["population_data_complete"] is True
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
    _, aligned = result.read()

    assert float(aligned.sum()) == pytest.approx(7.0)
    assert result.attrs["population_covered_total"] == pytest.approx(7.0)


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

    assert result.footprint_band == 2
    np.testing.assert_array_equal(result.read()[0], [[10, 20], [30, 40]])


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


def test_a_footprint_reader_remains_open(tmp_path: Path) -> None:
    footprint_path, population_path = base_rasters(tmp_path)

    with rasterio.open(footprint_path) as footprint:
        result = assign_population(footprint, population_path)
        assert not footprint.closed
        result.read()
        assert not footprint.closed


def test_path_inputs_remain_unchanged(tmp_path: Path) -> None:
    footprint, population = base_rasters(tmp_path)
    footprint_before = footprint.read_bytes()
    population_before = population.read_bytes()

    result = assign_population(footprint, population)
    result.read()

    assert footprint.read_bytes() == footprint_before
    assert population.read_bytes() == population_before


def test_iter_blocks_bounds_memory_without_a_cell_dataframe(tmp_path: Path) -> None:
    shape = (300, 300)
    footprint = write_raster(
        tmp_path / "footprint.tif",
        np.ones(shape, dtype=np.uint8),
        nodata=255,
    )
    population = write_raster(
        tmp_path / "population.tif",
        np.ones(shape, dtype=np.float32),
    )

    result = assign_population(footprint, population)
    blocks = list(result.iter_blocks())

    assert len(blocks) > 1
    assert sum(values.size for _, values, _ in blocks) == 90_000
    assert max(values.size for _, values, _ in blocks) <= 256 * 256
    assert max(values.size for _, _, values in blocks) <= 256 * 256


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


def test_custom_population_name_is_recorded(tmp_path: Path) -> None:
    footprint, population = base_rasters(tmp_path)

    result = assign_population(footprint, population, population_column="people")

    assert result.attrs["population_name"] == "people"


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
        open_footprint.close()
        with pytest.raises(ValueError, match="footprint raster reader is closed"):
            result.read()


def test_conservation_failure_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    footprint, population = base_rasters(tmp_path)
    monkeypatch.setattr(
        _blocks.AlignedPopulation,
        "total",
        lambda *args, **kwargs: 0.0,
    )

    with pytest.raises(ValueError, match="Population was not conserved"):
        assign_population(footprint, population)
