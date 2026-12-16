"""Tests for the options object and the choice of code per kind of footprint."""

from __future__ import annotations

import dataclasses
import os
import re
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

import population_exposure as pe
from population_exposure._assignment_kinds import (
    AssignmentOptions,
    Scope,
    _pick_kind,
    _RasterKind,
    _TableKind,
    _VectorKind,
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
    "footprint_band": 1,
    "cell_columns": "cell",
    "conservation_tolerance": 0.0,
}
VECTOR_ONLY = ("antimeridian", "allow_overlaps", "keep_polygon_parts")
SPATIAL_ONLY = ("allow_partial_coverage", "allow_missing_population_data")
VECTOR_AND_RASTER = (*SPATIAL_ONLY, "allow_reprojection")
# The rejections that have always existed, written out by hand: the kind of
# footprint, the option, and the exact message.
REJECTIONS = (
    [
        ("table", name, f"{name} applies only to vector footprints.")
        for name in VECTOR_ONLY
    ]
    + [
        ("table", name, f"{name} applies only to vector and raster footprints.")
        for name in VECTOR_AND_RASTER
    ]
    + [("table", "footprint_band", "footprint_band applies only to raster footprints.")]
    + [
        (kind, name, f"{name} applies only to vector footprints.")
        for kind in ("raster path",)
        for name in VECTOR_ONLY
    ]
    + [
        (kind, "footprint_band", "footprint_band applies only to raster footprints.")
        for kind in ("frame", "vector path")
    ]
    + [
        (kind, "cell_columns", "cell_columns applies only to table footprints.")
        for kind in ("frame", "vector path", "raster path")
    ]
    + [
        (
            kind,
            "conservation_tolerance",
            "conservation_tolerance applies only to raster footprints.",
        )
        for kind in ("table", "frame", "vector path")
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


def footprints(tmp_path: Path) -> dict[str, Any]:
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
    footprint = footprints(tmp_path)[kind]
    population = TABLE_POPULATION if kind == "table" else tmp_path / "population.tif"

    # A table needs its key column named; the other kinds must not be given one.
    keys = {"cell_columns": "cell"} if kind == "table" else {}

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        pe.assign_population(
            footprint,
            population,
            **{**keys, option: TURNED_ON[option]},
        )


# For every option: the kinds that accept it turned on. Any other kind must
# reject it.
ACCEPTED_BY = {
    "cell_columns": {"table"},
    "population_column": {"table", "vector", "raster"},
    "antimeridian": {"vector"},
    "allow_overlaps": {"vector"},
    "keep_polygon_parts": {"vector"},
    "allow_partial_coverage": {"vector", "raster"},
    "allow_missing_population_data": {"vector", "raster"},
    "allow_reprojection": {"vector", "raster"},
    "footprint_band": {"raster"},
    "conservation_tolerance": {"raster"},
}
TURNED_ON_ANY = {
    **TURNED_ON,
    "cell_columns": "other",
    "population_column": "other",
    "conservation_tolerance": 0.5,
}
KINDS = {"table": _TableKind, "vector": _VectorKind, "raster": _RasterKind}


def test_every_option_has_a_scope_and_an_expected_row() -> None:
    names = [field.name for field in dataclasses.fields(AssignmentOptions)]

    assert set(names) == set(ACCEPTED_BY) == set(TURNED_ON_ANY)
    for field in dataclasses.fields(AssignmentOptions):
        assert isinstance(field.metadata["scope"], Scope)
        assert field.metadata["scope"] != Scope(0)


@pytest.mark.parametrize("kind_name", list(KINDS))
@pytest.mark.parametrize("option", list(ACCEPTED_BY))
def test_every_option_is_enforced_for_every_kind(kind_name: str, option: str) -> None:
    options = AssignmentOptions(**{option: TURNED_ON_ANY[option]})
    kind = KINDS[kind_name](None)

    if kind_name in ACCEPTED_BY[option]:
        kind.check_options(options)
    else:
        with pytest.raises(
            ValueError, match=f"^{option} applies only to .* footprints.$"
        ):
            kind.check_options(options)


@pytest.mark.parametrize("kind_name", ["vector", "raster"])
def test_an_array_of_column_names_is_rejected_by_the_kinds_that_do_not_use_it(
    kind_name: str,
) -> None:
    options = AssignmentOptions(cell_columns=np.array(["x", "y"]))

    with pytest.raises(
        ValueError, match=r"^cell_columns applies only to table footprints\.$"
    ):
        KINDS[kind_name](None).check_options(options)


def test_a_scope_is_described_in_plain_words() -> None:
    assert Scope.VECTOR.describe() == "vector footprints"
    assert (Scope.VECTOR | Scope.RASTER).describe() == "vector and raster footprints"
    assert Scope.RASTER.describe() == "raster footprints"


def test_each_file_kind_owns_its_own_endings() -> None:
    assert _VectorKind.suffixes.isdisjoint(_RasterKind.suffixes)
    assert ".tif" in _RasterKind.suffixes
    assert ".gpkg" in _VectorKind.suffixes


def test_options_given_at_their_default_are_never_rejected() -> None:
    options = AssignmentOptions()

    for kind in (_TableKind, _VectorKind, _RasterKind):
        kind(None).check_options(options)


@pytest.mark.parametrize(
    ("kind", "population", "message"),
    [
        (_VectorKind, pd.DataFrame(), "Vector footprints require a population raster"),
        (_RasterKind, pd.DataFrame(), "Raster footprints require a population raster"),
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
    with pytest.raises(TypeError, match="footprint_band must be a whole band number"):
        AssignmentOptions(footprint_band=value)


@pytest.mark.parametrize("value", [-1, -0.1, float("nan"), float("inf"), True, "0.1"])
def test_tolerance_must_be_zero_or_more(value: Any) -> None:
    with pytest.raises(ValueError, match="conservation_tolerance must be a real"):
        AssignmentOptions(conservation_tolerance=value)


def test_good_values_are_kept() -> None:
    options = AssignmentOptions(
        footprint_band=2, conservation_tolerance=0, allow_overlaps=True
    )

    assert options.footprint_band == 2
    assert options.conservation_tolerance == 0
    assert options.turned_on("allow_overlaps")
    assert not options.turned_on("keep_polygon_parts")


def test_each_input_type_gets_its_kind(tmp_path: Path) -> None:
    raster = small_raster(tmp_path / "reader.tif")
    found = footprints(tmp_path)

    assert isinstance(_pick_kind(found["table"]), _TableKind)
    assert isinstance(_pick_kind(found["frame"]), _VectorKind)
    assert isinstance(_pick_kind(found["vector path"]), _VectorKind)
    assert isinstance(_pick_kind(str(found["vector path"])), _VectorKind)
    assert isinstance(_pick_kind(found["raster path"]), _RasterKind)
    with rasterio.open(raster) as reader:
        assert isinstance(_pick_kind(reader), _RasterKind)


def test_a_table_that_is_also_a_file_path_is_read_as_a_path(tmp_path: Path) -> None:
    path = empty_file(tmp_path, "mixed.tif")

    class PathTable(pd.DataFrame, os.PathLike):
        def __fspath__(self) -> str:
            return str(path)

    assert type(_pick_kind(PathTable())) is _RasterKind


def test_a_geodataframe_that_is_also_a_path_stays_a_vector_frame(
    tmp_path: Path,
) -> None:
    path = empty_file(tmp_path, "mixed.tif")

    class PathFrame(os.PathLike, gpd.GeoDataFrame):
        def __fspath__(self) -> str:
            return str(path)

    assert type(_pick_kind(PathFrame(geometry=[], crs="EPSG:4326"))) is _VectorKind


def test_a_path_wrapper_that_reports_another_class_is_still_a_path(
    tmp_path: Path,
) -> None:
    path = empty_file(tmp_path, "wrapped.tif")

    class Wrapper:
        @property
        def __class__(self) -> type:
            return bytes

        def __fspath__(self) -> str:
            return str(path)

    assert type(_pick_kind(Wrapper())) is _RasterKind


def test_an_option_that_equals_none_still_counts_as_set() -> None:
    class EqualsEverything(int):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

        __hash__ = int.__hash__

    options = AssignmentOptions.__new__(AssignmentOptions)
    object.__setattr__(options, "footprint_band", EqualsEverything(2))

    assert options.turned_on("footprint_band")


def test_a_geodataframe_goes_to_the_vector_kind_not_the_table_kind() -> None:
    frame = gpd.GeoDataFrame({"a": []}, geometry=[], crs="EPSG:4326")

    assert isinstance(frame, pd.DataFrame)
    assert type(_pick_kind(frame)) is _VectorKind
    assert type(_pick_kind(pd.DataFrame(frame))) is _TableKind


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
    assert type(_pick_kind(empty_file(tmp_path, name))) is kind


def test_an_unsupported_ending_is_a_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"must end in one of these.*Got '\.csv'"):
        _pick_kind(empty_file(tmp_path, "a.csv"))


def test_a_missing_file_is_a_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="footprint path does not exist"):
        _pick_kind(tmp_path / "missing.tif")


@pytest.mark.parametrize("value", [42, None, 1.5, ["a.tif"]])
def test_unsupported_types_are_a_type_error(value: Any) -> None:
    with pytest.raises(TypeError, match="footprint must be a pandas DataFrame"):
        _pick_kind(value)


def test_a_table_reports_the_first_option_that_does_not_apply_in_the_old_order() -> (
    None
):
    options = AssignmentOptions(allow_reprojection=True, allow_partial_coverage=True)

    with pytest.raises(ValueError, match=r"^allow_partial_coverage applies only"):
        _TableKind(pd.DataFrame()).check_options(options)


def test_two_bad_flags_report_reprojection_before_the_coverage_flags() -> None:
    with pytest.raises(TypeError, match=r"^allow_reprojection must be a boolean"):
        AssignmentOptions(allow_reprojection=1, allow_partial_coverage=1)

    with pytest.raises(TypeError, match=r"^allow_reprojection must be a boolean"):
        pe.assign_population(
            pd.DataFrame({"cell": ["A"]}),
            TABLE_POPULATION,
            cell_columns="cell",
            allow_reprojection=1,
            allow_partial_coverage=1,
        )
