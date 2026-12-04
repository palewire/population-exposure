"""Tests for the options object and the choice of code per kind of hazard."""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

import population_exposure as pe
from population_exposure._assignment_kinds import (
    _RESTRICTED_OPTIONS,
    AssignmentOptions,
    _RasterKind,
    _TableKind,
    _VectorKind,
    pick_kind,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

TABLE_POPULATION = pd.DataFrame({"cell": ["A"], "population": [1.0]})

# Option name -> a turned-on value for it.
TURNED_ON = {
    "antimeridian": "split",
    "allow_overlaps": True,
    "keep_polygon_parts": True,
    "allow_partial_coverage": True,
    "allow_missing_population_data": True,
    "allow_reprojection": True,
    "hazard_band": 1,
}
VECTOR_ONLY = ("antimeridian", "allow_overlaps", "keep_polygon_parts")
SPATIAL_ONLY = ("allow_partial_coverage", "allow_missing_population_data")
VECTOR_AND_RASTER = (*SPATIAL_ONLY, "allow_reprojection")
# The rejections that have always existed, written out by hand: the kind of
# hazard, the option, and the exact message.
REJECTIONS = (
    [("table", name, f"{name} applies only to vector hazards.") for name in VECTOR_ONLY]
    + [
        ("table", name, f"{name} applies only to vector and raster hazards.")
        for name in VECTOR_AND_RASTER
    ]
    + [("table", "hazard_band", "hazard_band applies only to raster hazards.")]
    + [
        (kind, name, f"{name} applies only to vector hazards.")
        for kind in ("raster path",)
        for name in VECTOR_ONLY
    ]
    + [
        (kind, "hazard_band", "hazard_band applies only to raster hazards.")
        for kind in ("frame", "vector path")
    ]
)


def empty_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"")
    return path


def small_raster(path: Path) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0, 1, 1, 1),
    ) as dataset:
        dataset.write(np.ones((1, 1), dtype="float32"), 1)
    return path


def hazards(tmp_path: Path) -> dict[str, Any]:
    return {
        "table": pd.DataFrame({"cell": ["A"]}),
        "frame": gpd.GeoDataFrame({"a": []}, geometry=[], crs="EPSG:4326"),
        "vector path": empty_file(tmp_path, "shapes.geojson"),
        "raster path": empty_file(tmp_path, "grid.tif"),
    }


@pytest.mark.parametrize(("kind", "option", "message"), REJECTIONS)
def test_an_option_that_does_not_apply_is_rejected_with_its_own_message(
    tmp_path: Path, kind: str, option: str, message: str
) -> None:
    hazard = hazards(tmp_path)[kind]
    population = TABLE_POPULATION if kind == "table" else tmp_path / "population.tif"

    with pytest.raises(ValueError, match=f"^{message}$"):
        pe.assign_population(
            hazard,
            population,
            cell_columns="cell",
            **{option: TURNED_ON[option]},
        )


def test_every_restricted_option_is_a_real_option() -> None:
    names = {field.name for field in dataclasses.fields(AssignmentOptions)}

    assert {name for name, _ in _RESTRICTED_OPTIONS} <= names
    for kind in (_TableKind, _VectorKind, _RasterKind):
        assert kind.applicable <= names


def test_options_given_at_their_default_are_never_rejected() -> None:
    options = AssignmentOptions()

    for kind in (_TableKind, _VectorKind, _RasterKind):
        kind(None).check_options(options)


@pytest.mark.parametrize(
    ("kind", "population", "message"),
    [
        (_VectorKind, pd.DataFrame(), "Vector hazards require a population raster"),
        (_RasterKind, pd.DataFrame(), "Raster hazards require a population raster"),
        (_TableKind, "population.tif", "population must also be a pandas DataFrame"),
    ],
)
def test_population_of_the_wrong_type_is_a_type_error(
    kind: Any, population: Any, message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        kind(None).check_population(population)


def test_the_options_object_cannot_be_changed() -> None:
    options = AssignmentOptions()

    with pytest.raises(dataclasses.FrozenInstanceError):
        options.population_column = "other"


@pytest.mark.parametrize(
    "name",
    [
        "allow_overlaps",
        "keep_polygon_parts",
        "allow_reprojection",
        "allow_partial_coverage",
        "allow_missing_population_data",
    ],
)
@pytest.mark.parametrize("value", [1, 0, "yes", None, np.bool_(True)])
def test_flags_must_be_real_booleans(name: str, value: Any) -> None:
    with pytest.raises(TypeError, match=f"{name} must be a boolean"):
        AssignmentOptions(**{name: value})


@pytest.mark.parametrize("value", ["wrap", "ERROR", None, 1])
def test_antimeridian_must_be_a_known_choice(value: Any) -> None:
    with pytest.raises(ValueError, match="antimeridian must be 'error' or 'split'"):
        AssignmentOptions(antimeridian=value)


@pytest.mark.parametrize("value", ["", None, 3])
def test_population_column_must_be_a_name(value: Any) -> None:
    with pytest.raises(ValueError, match="population_column must be a column name"):
        AssignmentOptions(population_column=value)


@pytest.mark.parametrize("value", [True, 1.5, "1"])
def test_band_must_be_a_whole_number(value: Any) -> None:
    with pytest.raises(TypeError, match="hazard_band must be a whole band number"):
        AssignmentOptions(hazard_band=value)


@pytest.mark.parametrize("value", [-1, -0.1, float("nan"), float("inf"), True, "0.1"])
def test_tolerance_must_be_zero_or_more(value: Any) -> None:
    with pytest.raises(ValueError, match="conservation_tolerance must be a real"):
        AssignmentOptions(conservation_tolerance=value)


def test_good_values_are_kept() -> None:
    options = AssignmentOptions(
        hazard_band=2, conservation_tolerance=0, allow_overlaps=True
    )

    assert options.hazard_band == 2
    assert options.conservation_tolerance == 0
    assert options.turned_on("allow_overlaps")
    assert not options.turned_on("keep_polygon_parts")


def test_each_input_type_gets_its_kind(tmp_path: Path) -> None:
    raster = small_raster(tmp_path / "reader.tif")
    found = hazards(tmp_path)

    assert isinstance(pick_kind(found["table"]), _TableKind)
    assert isinstance(pick_kind(found["frame"]), _VectorKind)
    assert isinstance(pick_kind(found["vector path"]), _VectorKind)
    assert isinstance(pick_kind(str(found["vector path"])), _VectorKind)
    assert isinstance(pick_kind(found["raster path"]), _RasterKind)
    with rasterio.open(raster) as reader:
        assert isinstance(pick_kind(reader), _RasterKind)


def test_a_table_that_is_also_a_file_path_is_read_as_a_path(tmp_path: Path) -> None:
    path = empty_file(tmp_path, "mixed.tif")

    class PathTable(pd.DataFrame):
        def __fspath__(self) -> str:
            return str(path)

    os.PathLike.register(PathTable)

    assert type(pick_kind(PathTable())) is _RasterKind


def test_a_geodataframe_goes_to_the_vector_kind_not_the_table_kind() -> None:
    frame = gpd.GeoDataFrame({"a": []}, geometry=[], crs="EPSG:4326")

    assert isinstance(frame, pd.DataFrame)
    assert type(pick_kind(frame)) is _VectorKind
    assert type(pick_kind(pd.DataFrame(frame))) is _TableKind


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("a.geojson", _VectorKind),
        ("a.gpkg", _VectorKind),
        ("a.json", _VectorKind),
        ("a.shp", _VectorKind),
        ("a.tif", _RasterKind),
        ("a.tiff", _RasterKind),
        ("A.TIF", _RasterKind),
        ("A.GeoJSON", _VectorKind),
    ],
)
def test_paths_are_routed_by_their_ending(tmp_path: Path, name: str, kind: Any) -> None:
    assert type(pick_kind(empty_file(tmp_path, name))) is kind


def test_an_unsupported_ending_is_a_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"must end in one of these.*Got '\.csv'"):
        pick_kind(empty_file(tmp_path, "a.csv"))


def test_a_missing_file_is_a_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hazard path does not exist"):
        pick_kind(tmp_path / "missing.tif")


@pytest.mark.parametrize("value", [42, None, 1.5, ["a.tif"]])
def test_unsupported_types_are_a_type_error(value: Any) -> None:
    with pytest.raises(TypeError, match="hazard must be a pandas DataFrame"):
        pick_kind(value)
