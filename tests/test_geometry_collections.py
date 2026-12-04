"""Tests for keeping only the polygon parts of GeometryCollections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from geopandas.testing import assert_geodataframe_equal
from rasterio.transform import from_bounds, from_origin
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from population_exposure import assign_population

if TYPE_CHECKING:
    from pathlib import Path


def write_grid(path: Path, values, *, crs="EPSG:3857", transform=None) -> Path:
    """Write a tiny population raster."""
    data = np.asarray(values, dtype=float)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float64",
        crs=crs,
        transform=transform or from_origin(0, 2, 1, 1),
        nodata=-9999,
    ) as dataset:
        dataset.write(data, 1)
    return path


@pytest.fixture
def population(tmp_path: Path) -> Path:
    """Return a two by two population raster that holds 10 people."""
    return write_grid(tmp_path / "population.tif", [[1, 2], [3, 4]])


def frame(geometry) -> gpd.GeoDataFrame:
    """Return a one-row frame holding the given shape."""
    return gpd.GeoDataFrame({"name": ["a"]}, geometry=[geometry], crs="EPSG:3857")


LINE = LineString([(0, 0), (2, 2)])


def test_polygon_and_line_keep_the_polygon_total(population: Path) -> None:
    footprint = frame(GeometryCollection([box(0, 0, 2, 2), LINE, Point(1, 1)]))
    plain = assign_population(frame(box(0, 0, 2, 2)), population)

    result = assign_population(footprint, population, keep_polygon_parts=True)

    assert result["population"].item() == plain["population"].item() == 10.0
    assert result.attrs["population_assignment"]["rows_with_dropped_parts"] == [0]


def test_returned_geometry_is_unchanged(population: Path) -> None:
    collection = GeometryCollection([box(0, 0, 2, 2), LINE])
    footprint = frame(collection)
    original = footprint.copy(deep=True)

    result = assign_population(footprint, population, keep_polygon_parts=True)

    assert result.geometry.iloc[0].geom_type == "GeometryCollection"
    assert_geodataframe_equal(footprint, original)
    assert_geodataframe_equal(
        result[["name", "geometry"]], original[["name", "geometry"]]
    )


def test_several_polygons_become_one_multipolygon_total(population: Path) -> None:
    pieces = [box(0, 0, 0.5, 2), box(1.5, 0, 2, 2)]
    plain = assign_population(frame(MultiPolygon(pieces)), population)

    result = assign_population(
        frame(GeometryCollection(pieces)), population, keep_polygon_parts=True
    )

    assert result["population"].item() == plain["population"].item()
    assert result.attrs["population_assignment"]["rows_with_dropped_parts"] == []


def test_nested_collections_are_flattened(population: Path) -> None:
    inner = GeometryCollection([box(0, 0, 0.5, 2), LINE])
    outer = GeometryCollection([inner, MultiPolygon([box(1.5, 0, 2, 2)]), Point(0, 0)])
    plain = assign_population(
        frame(MultiPolygon([box(0, 0, 0.5, 2), box(1.5, 0, 2, 2)])), population
    )

    result = assign_population(frame(outer), population, keep_polygon_parts=True)

    assert result["population"].item() == plain["population"].item()
    assert result.attrs["population_assignment"]["rows_with_dropped_parts"] == [0]


def test_collection_without_polygons_raises(population: Path) -> None:
    footprint = frame(GeometryCollection([LINE, Point(1, 1)]))

    with pytest.raises(ValueError, match="no polygon parts"):
        assign_population(footprint, population, keep_polygon_parts=True)


def test_empty_collection_raises(population: Path) -> None:
    with pytest.raises(ValueError, match="no polygon parts"):
        assign_population(
            frame(GeometryCollection()), population, keep_polygon_parts=True
        )


def test_default_rejects_collections_and_names_the_option(population: Path) -> None:
    footprint = frame(GeometryCollection([box(0, 0, 2, 2), LINE]))

    with pytest.raises(ValueError, match="keep_polygon_parts=True"):
        assign_population(footprint, population)


def test_other_shape_errors_do_not_mention_the_option(population: Path) -> None:
    with pytest.raises(
        ValueError, match=r"^(?!.*keep_polygon_parts).*Found LineString"
    ):
        assign_population(frame(LINE), population, keep_polygon_parts=True)


def test_only_vector_footprints_accept_the_option(population: Path) -> None:
    import pandas as pd

    with pytest.raises(ValueError, match="applies only to vector"):
        assign_population(
            pd.DataFrame({"cell": ["A"]}),
            pd.DataFrame({"cell": ["A"], "population": [1.0]}),
            cell_columns="cell",
            keep_polygon_parts=True,
        )
    with pytest.raises(TypeError, match="keep_polygon_parts must be a boolean"):
        assign_population(frame(box(0, 0, 2, 2)), population, keep_polygon_parts=1)


def test_option_works_with_overlaps_and_reprojection(tmp_path: Path) -> None:
    population = write_grid(tmp_path / "population.tif", [[1, 2], [3, 4]])
    footprint = gpd.GeoDataFrame(
        geometry=[
            GeometryCollection([box(0, 0, 2, 2), LINE]),
            box(1, 0, 2, 2),
        ],
        crs="EPSG:3857",
    )

    with pytest.raises(ValueError, match="overlapping"):
        assign_population(footprint, population, keep_polygon_parts=True)
    result = assign_population(
        footprint, population, keep_polygon_parts=True, allow_overlaps=True
    )
    assert result["population"].tolist() == [10.0, 6.0]

    projected = gpd.GeoDataFrame(
        geometry=[GeometryCollection([box(0, 0, 2, 2), LINE])], crs="EPSG:3857"
    ).to_crs("EPSG:4326")
    converted = assign_population(
        projected, population, keep_polygon_parts=True, allow_reprojection=True
    )
    assert converted["population"].item() == pytest.approx(10.0)


def test_option_works_with_antimeridian_split(tmp_path: Path) -> None:
    population = write_grid(
        tmp_path / "population.tif",
        np.arange(1, 9).reshape(2, 4),
        crs="EPSG:4326",
        transform=from_bounds(-180, -10, 180, 10, 4, 2),
    )
    wrapped = Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)])
    plain = gpd.GeoDataFrame(geometry=[wrapped], crs="EPSG:4326")
    collection = gpd.GeoDataFrame(
        geometry=[GeometryCollection([wrapped, LineString([(0, 0), (1, 1)])])],
        crs="EPSG:4326",
    )
    expected = assign_population(plain, population, antimeridian="split")

    result = assign_population(
        collection, population, antimeridian="split", keep_polygon_parts=True
    )

    assert result["population"].item() == pytest.approx(expected["population"].item())
    assert result.geometry.iloc[0].geom_type == "GeometryCollection"


def test_polygons_that_share_an_edge_are_counted_once(population: Path) -> None:
    pieces = [box(0, 0, 1, 2), box(1, 0, 2, 2)]
    footprint = frame(GeometryCollection([*pieces, LINE]))

    result = assign_population(footprint, population, keep_polygon_parts=True)

    assert result["population"].item() == 10.0


def test_overlapping_polygons_in_one_collection_are_not_double_counted(
    population: Path,
) -> None:
    pieces = [box(0, 0, 1.5, 2), box(0.5, 0, 2, 2)]
    footprint = frame(GeometryCollection(pieces))

    result = assign_population(footprint, population, keep_polygon_parts=True)

    assert result["population"].item() == 10.0


def test_an_invalid_polygon_part_is_still_refused(population: Path) -> None:
    bowtie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
    footprint = frame(GeometryCollection([bowtie, box(5, 5, 6, 6)]))

    with pytest.raises(ValueError, match="invalid"):
        assign_population(footprint, population, keep_polygon_parts=True)


def _world_grid(tmp_path: Path) -> Path:
    return write_grid(
        tmp_path / "population.tif",
        np.arange(1, 9).reshape(2, 4),
        crs="EPSG:4326",
        transform=from_bounds(-180, -10, 180, 10, 4, 2),
    )


def test_split_keeps_a_polygon_beside_a_wrapped_one(tmp_path: Path) -> None:
    population = _world_grid(tmp_path)
    wrapped = Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)])
    middle = box(-1, -1, 1, 1)
    separate = gpd.GeoDataFrame(geometry=[wrapped, middle], crs="EPSG:4326")
    expected = assign_population(separate, population, antimeridian="split")
    collection = gpd.GeoDataFrame(
        geometry=[GeometryCollection([wrapped, middle])], crs="EPSG:4326"
    )

    result = assign_population(
        collection, population, antimeridian="split", keep_polygon_parts=True
    )

    assert result["population"].item() == pytest.approx(expected["population"].sum())


def test_split_merges_overlapping_wrapped_parts(tmp_path: Path) -> None:
    population = _world_grid(tmp_path)
    first = Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)])
    second = Polygon([(175, -10), (-175, -10), (-175, 10), (175, 10), (175, -10)])
    plain = gpd.GeoDataFrame(geometry=[first], crs="EPSG:4326")
    expected = assign_population(plain, population, antimeridian="split")
    collection = gpd.GeoDataFrame(
        geometry=[GeometryCollection([first, second])], crs="EPSG:4326"
    )

    result = assign_population(
        collection, population, antimeridian="split", keep_polygon_parts=True
    )

    assert result["population"].item() == pytest.approx(expected["population"].item())
