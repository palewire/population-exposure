"""Tests for PopulationGrid, a population raster opened and checked once."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from geopandas.testing import assert_geodataframe_equal
from shapely.geometry import box

from population_exposure import (
    CrsMismatchError,
    PartialCoverageError,
    PopulationGrid,
    assign_population,
)
from population_exposure._raster_checks import RasterChecks
from tests.raster_arrays import raster_arrays
from tests.test_validation_cache import footprint, write_population

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def scans(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count how many times the whole raster is read cell by cell."""
    calls: list[int] = []
    original = RasterChecks.scan_values

    def spy(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(RasterChecks, "scan_values", spy)
    return calls


def test_grid_reads_every_cell_once_for_many_calls(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    with PopulationGrid(path) as grid:
        for _ in range(3):
            result = assign_population(footprint(), grid)
            assert result["population"].iloc[0] == 10.0
    assert len(scans) == 1


def test_open_reader_is_refused_and_the_grid_is_the_way(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif")
    with rasterio.open(path) as reader:
        with pytest.raises(TypeError, match=r"pe\.PopulationGrid"):
            assign_population(footprint(), cast("Any", reader))
        assert not reader.closed


def test_grid_results_match_the_plain_path(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif")
    box_inside = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[box(0, 0, 1.5, 1.5), box(1.6, 0.5, 3, 2)],
        crs="EPSG:4326",
    )
    options = {"allow_partial_coverage": True}
    plain = assign_population(box_inside, path, **options)
    with PopulationGrid(path) as grid:
        first = assign_population(box_inside, grid, **options)
        second = assign_population(box_inside, grid, **options)
    for result in (first, second):
        assert_geodataframe_equal(result, plain)
        assert result.attrs == plain.attrs


def test_input_table_is_not_changed(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif")
    table = footprint()
    with PopulationGrid(path) as grid:
        assign_population(table, grid)
    assert list(table.columns) == ["id", "geometry"]


def test_closing_the_grid_closes_the_file_and_later_calls_fail(
    tmp_path: Path,
) -> None:
    path = write_population(tmp_path / "pop.tif")
    grid = PopulationGrid(path)
    assert not grid.closed
    grid.close()
    grid.close()
    assert grid.closed
    assert "closed" in repr(grid)
    with pytest.raises(ValueError, match="population raster reader is closed"):
        assign_population(footprint(), grid)


def test_with_block_closes_the_grid(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif")
    with PopulationGrid(path) as grid:
        assert not grid.closed
    assert grid.closed


def test_same_errors_as_the_plain_path(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif")
    outside = gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 5, 5)], crs="EPSG:4326")
    wrong_crs = gpd.GeoDataFrame(
        {"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:3857"
    )
    with PopulationGrid(path) as grid:
        for bad in (outside, wrong_crs):
            with pytest.raises(
                (ValueError, CrsMismatchError, PartialCoverageError)
            ) as plain:
                assign_population(bad, path)
            with pytest.raises(type(plain.value)) as through_grid:
                assign_population(bad, grid)
            assert str(through_grid.value) == str(plain.value)


def test_bad_raster_is_refused_when_the_grid_is_made(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif", [[1.0, -2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="cannot be negative"):
        PopulationGrid(path)


def test_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        PopulationGrid(tmp_path / "missing.tif")


def test_open_reader_is_refused(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif")
    with rasterio.open(path) as reader, pytest.raises(TypeError, match="open reader"):
        # The cast only quiets the type checker. This test passes an open
        # reader on purpose, to see the runtime check refuse it.
        PopulationGrid(cast("str", reader))


def test_grid_works_for_raster_footprints(tmp_path: Path) -> None:
    population = write_population(tmp_path / "pop.tif")
    plain = assign_population(population, population)
    with PopulationGrid(population) as grid:
        through_grid = assign_population(population, grid)
        for seen, expected in zip(
            raster_arrays(through_grid), raster_arrays(plain), strict=True
        ):
            assert seen.tolist() == expected.tolist()


def test_a_raster_result_still_works_after_the_grid_closes(tmp_path: Path) -> None:
    population = write_population(tmp_path / "pop.tif")
    plain = assign_population(population, population)
    with PopulationGrid(population) as grid:
        result = assign_population(population, grid)

    assert grid.closed
    np.testing.assert_array_equal(result["population"], plain["population"])


def test_changing_one_result_does_not_change_the_next(tmp_path: Path) -> None:
    path = write_population(tmp_path / "pop.tif")
    shape = gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    with PopulationGrid(path) as grid:
        first = assign_population(shape, grid)
        expected = deepcopy(dict(first.attrs["population_source"]))
        first.attrs["population_source"]["observed"]["units"] = "edited"
        first.attrs["population_source"]["extra"] = True
        second = assign_population(shape, grid)
    assert dict(second.attrs["population_source"]) == expected


def test_unreadable_cells_give_the_same_error_as_the_plain_path(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pop.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=512,
        width=512,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=rasterio.transform.from_origin(0, 512, 1, 1),
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dataset:
        dataset.write(np.ones((1, 512, 512), dtype="float32"))
    path.write_bytes(path.read_bytes()[: 512 * 512 * 2])
    shape = gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")

    with pytest.raises(ValueError, match="population") as plain:
        assign_population(shape, path)
    with pytest.raises(ValueError, match="population") as grid:
        PopulationGrid(path)

    assert type(grid.value) is type(plain.value)


def test_a_stop_request_while_making_the_grid_still_closes_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_population(tmp_path / "pop.tif")
    opened: list[object] = []

    def interrupt(self: object, reader: object, *args: object) -> float:
        opened.append(reader)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "population_exposure._validation_cache.PopulationCheck.total", interrupt
    )
    with pytest.raises(KeyboardInterrupt):
        PopulationGrid(path)
    assert getattr(opened[0], "closed", False) is True
