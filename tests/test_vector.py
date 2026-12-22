"""Tests for vector population assignment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from exactextract import exact_extract
from geopandas.testing import assert_geodataframe_equal
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import transform_bounds
from shapely.affinity import translate
from shapely.geometry import (
    GeometryCollection,
    LinearRing,
    LineString,
    MultiPolygon,
    Polygon,
    box,
)

import population_exposure as pe
import population_exposure.vector as vector
from population_exposure import assign_population
from population_exposure._geodesic import GeodesicMeasurer
from population_exposure._measurement import FineGrid
from population_exposure._vector_checks import FeatureAudit

if TYPE_CHECKING:
    from pathlib import Path


def write_population(
    path: Path,
    *,
    values: np.ndarray | None = None,
    crs: str | None = "EPSG:3857",
    transform=None,
    nodata: float | None = -9999,
    tags: dict[str, str] | None = None,
) -> Path:
    """Write a tiny population raster."""
    data = (
        np.array([[1.0, 2.0], [3.0, 4.0]])
        if values is None
        else np.asarray(values, dtype=float)
    )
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
        nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)
        if tags:
            dataset.update_tags(1, **tags)
    return path


def polygon_frame() -> gpd.GeoDataFrame:
    """Return two non-overlapping polygons with a custom index."""
    return gpd.GeoDataFrame(
        {
            "risk": ["high", "low"],
            "notes": [pd.NA, "edge"],
        },
        geometry=[box(0, 0, 1.5, 2), box(1.5, 0, 2, 2)],
        crs="EPSG:3857",
        index=pd.Index([8, 3], name="feature"),
    )


def test_vector_assignment_has_no_complete_flag_columns(tmp_path: Path) -> None:
    """The fractions already say complete (exactly 1.0), so no flag columns exist."""
    population = write_population(tmp_path / "population.tif")

    result = assign_population(polygon_frame(), population)

    assert "population_data_complete" not in result.columns
    assert "population_coverage_complete" not in result.columns


def test_vector_assignment_preserves_features_and_fractional_coverage(
    tmp_path: Path,
) -> None:
    population = write_population(tmp_path / "population.tif")
    footprint = polygon_frame()
    original = footprint.copy(deep=True)

    result = assign_population(footprint, population)

    assert isinstance(result, gpd.GeoDataFrame)
    assert result.index.equals(footprint.index)
    assert result.columns.tolist() == [
        "risk",
        "notes",
        "geometry",
        "population",
        "population_data_fraction",
    ]
    assert result["population"].tolist() == [7.0, 3.0]
    assert result["population_data_fraction"].tolist() == [1.0, 1.0]
    assert result.crs == footprint.crs
    assert_geodataframe_equal(
        result.drop(
            columns=[
                "population",
                "population_data_fraction",
            ]
        ),
        original,
    )
    assert_geodataframe_equal(footprint, original)
    assert result.attrs["population_assignment"] == {
        "method": "exactextract_sum",
        "population_crs": "EPSG:3857",
        "population_band": 1,
        "overlaps_allowed": False,
        "reprojected": False,
        "partial_coverage_allowed": False,
        "missing_population_data_allowed": False,
    }


def test_exactextract_fractional_coverage_golden(tmp_path: Path) -> None:
    """Check public-wrapper conformance with ExactExtract's published example.

    This synthetic case verifies how this package passes data to ExactExtract.
    It does not independently validate ExactExtract's algorithm or a real-world
    population result.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.
    """
    # Oracle: https://github.com/isciences/exactextractr/blob/4a3d69a1e2e7936e5bd806fe22c29bf13ee042a3/tests/testthat/test_coverage_fraction.R#L20-L37
    # and https://github.com/isciences/exactextract/blob/3b4926bd0237a6ab20b7f69d1dfc960625c3b3af/test/test_operation.cpp#L97-L117
    # This is a wrapper conformance golden; ExactExtract's upstream tests
    # validate its algorithm.
    values = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]
    )
    transform = from_origin(0, 3, 1, 1)
    population = write_population(
        tmp_path / "population.tif",
        values=values,
        transform=transform,
    )
    footprint = gpd.GeoDataFrame(
        geometry=[box(0.5, 0.5, 2.5, 2.5)],
        crs="EPSG:3857",
    )

    corner_total = 0.25 * (1 + 3 + 7 + 9)
    edge_total = 0.5 * (2 + 4 + 6 + 8)
    center_total = 5.0
    assert corner_total + edge_total + center_total == 20.0

    result = pe.assign_population(footprint, population)

    # This is far below one person and only accommodates floating-point addition.
    assert result["population"].item() == pytest.approx(20.0, rel=0, abs=1e-9)
    assert result.attrs["population_assignment"]["method"] == "exactextract_sum"


def test_same_crs_unsplit_antimeridian_polygon_is_rejected(tmp_path: Path) -> None:
    """Reproduce the old total before checking the safe public behavior.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k same_crs_unsplit``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((2, 4)),
        crs="EPSG:4326",
        transform=from_bounds(-180, -10, 180, 10, 4, 2),
    )
    footprint = gpd.GeoDataFrame(
        geometry=[
            Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)])
        ],
        crs="EPSG:4326",
    )

    unsafe_total = exact_extract(population, footprint, "sum")[0]["properties"]["sum"]
    assert unsafe_total == pytest.approx(8 * (340 / 360))

    with pytest.raises(ValueError, match="antimeridian") as caught:
        assign_population(footprint, population)

    assert not isinstance(caught.value, pe.CrsMismatchError)
    message = str(caught.value)
    assert "antimeridian" in message
    assert (
        "Split the geometry at the antimeridian before assigning population" in message
    )


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        (
            (-180, -10, 180, 10),
            MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)]),
        ),
        ((0, -10, 360, 10), box(170, -10, 190, 10)),
    ],
    ids=["minus-180-to-180", "zero-to-360"],
)
def test_antimeridian_split_matches_explicit_geometry(
    tmp_path: Path,
    bounds: tuple[int, int, int, int],
    expected: Polygon | MultiPolygon,
) -> None:
    """Assign a wrapped polygon as the equivalent explicit short-route pieces.

    Args:
        tmp_path: Temporary directory supplied by pytest.
        bounds: Population raster bounds.
        expected: Explicit seam-safe geometry.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k split_matches``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.arange(1, 9).reshape(2, 4),
        crs="EPSG:4326",
        transform=from_bounds(*bounds, 4, 2),
    )
    wrapped = Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)])
    footprint = gpd.GeoDataFrame(
        {"name": ["wrapped"]},
        geometry=[wrapped],
        crs="EPSG:4326",
        index=[7],
    )
    original = footprint.copy(deep=True)

    automatic = assign_population(footprint, population, antimeridian="split")
    explicit = assign_population(
        gpd.GeoDataFrame(geometry=[expected], crs=footprint.crs),
        population,
    )

    assert automatic["population"].item() == pytest.approx(
        explicit["population"].item()
    )
    assert automatic.index.tolist() == [7]
    assert automatic["name"].tolist() == ["wrapped"]
    assert_geodataframe_equal(
        automatic.drop(
            columns=[
                "population",
                "population_data_fraction",
            ]
        ),
        original,
    )
    assert_geodataframe_equal(footprint, original)


def test_antimeridian_split_preserves_holes_and_multipart_features(
    tmp_path: Path,
) -> None:
    """Normalize a wrapped polygon hole while retaining another polygon part.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k split_preserves_holes``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((4, 8)),
        crs="EPSG:4326",
        transform=from_bounds(-180, -20, 180, 20, 8, 4),
    )
    wrapped_with_hole = Polygon(
        [(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)],
        [[(175, -5), (-175, -5), (-175, 5), (175, 5), (175, -5)]],
    )
    footprint = gpd.GeoDataFrame(
        geometry=[MultiPolygon([wrapped_with_hole, box(0, -2, 2, 2)])],
        crs="EPSG:4326",
    )
    explicit = gpd.GeoDataFrame(
        geometry=[
            shapely.union_all(
                [
                    shapely.difference(
                        MultiPolygon(
                            [box(170, -10, 180, 10), box(-180, -10, -170, 10)]
                        ),
                        MultiPolygon([box(175, -5, 180, 5), box(-180, -5, -175, 5)]),
                    ),
                    box(0, -2, 2, 2),
                ]
            )
        ],
        crs=footprint.crs,
    )

    automatic = assign_population(footprint, population, antimeridian="split")
    expected = assign_population(explicit, population)

    assert automatic["population"].item() == pytest.approx(
        expected["population"].item()
    )


def test_antimeridian_split_uses_grad_half_turn(tmp_path: Path) -> None:
    """Derive the split seam from a CRS measured in grads.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k split_uses_grad``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((2, 4)),
        crs="EPSG:4807",
        transform=from_bounds(-200, -10, 200, 10, 4, 2),
    )
    footprint = gpd.GeoDataFrame(
        geometry=[
            Polygon([(190, -10), (-190, -10), (-190, 10), (190, 10), (190, -10)])
        ],
        crs="EPSG:4807",
    )

    result = assign_population(footprint, population, antimeridian="split")

    assert result["population"].item() == pytest.approx(8 * (20 / 400))


def test_antimeridian_split_rejects_unknown_or_non_vector_use(tmp_path: Path) -> None:
    """Reject unsupported modes and vector-only use on other footprint types.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k split_rejects``.
    """
    population = write_population(tmp_path / "population.tif")
    projected = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs="EPSG:3857")

    with pytest.raises(ValueError, match="must be 'error' or 'split'"):
        assign_population(projected, population, antimeridian="wrap")
    with pytest.raises(
        ValueError, match="requires vector footprints in a geographic CRS"
    ):
        assign_population(projected, population, antimeridian="split")
    with pytest.raises(ValueError, match="applies only to vector footprints"):
        assign_population(population, population, antimeridian="split")


def test_antimeridian_split_rejects_empty_multipolygon_parts(tmp_path: Path) -> None:
    """Reject an empty part with the same clear geometry error as empty input.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k empty_multipolygon_parts``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((2, 4)),
        crs="EPSG:4326",
        transform=from_bounds(-180, -10, 180, 10, 4, 2),
    )
    geometry = shapely.from_wkt(
        "MULTIPOLYGON (EMPTY, ((170 -10, -170 -10, -170 10, 170 10, 170 -10)))"
    )
    footprint = gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:4326")

    with pytest.raises(ValueError, match="empty polygon parts"):
        assign_population(footprint, population, antimeridian="split")


def test_antimeridian_overlap_check_uses_normalized_geometry(tmp_path: Path) -> None:
    """Avoid a false overlap from the wrapped polygon's planar interpretation.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k overlap_check_uses_normalized``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((2, 4)),
        crs="EPSG:4326",
        transform=from_bounds(-180, -10, 180, 10, 4, 2),
    )
    footprint = gpd.GeoDataFrame(
        geometry=[
            Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)]),
            box(-5, -5, 5, 5),
        ],
        crs="EPSG:4326",
    )

    result = assign_population(footprint, population, antimeridian="split")

    assert len(result) == 2
    assert result["population"].gt(0).all()


@pytest.mark.parametrize(
    ("bounds", "geometry"),
    [
        (
            (-180, -10, 180, 10),
            MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)]),
        ),
        ((0, -10, 360, 10), box(170, -10, 190, 10)),
    ],
    ids=["split-antimeridian", "unwrapped-domain"],
)
def test_valid_antimeridian_representations_are_preserved(
    tmp_path: Path,
    bounds: tuple[int, int, int, int],
    geometry: Polygon | MultiPolygon,
) -> None:
    """Keep the intended short span for valid longitude representations.

    Args:
        tmp_path: Temporary directory supplied by pytest.
        bounds: Bounds of the supported longitude domain.
        geometry: A split or unwrapped-domain polygon.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k valid_antimeridian``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((2, 4)),
        crs="EPSG:4326",
        transform=from_bounds(*bounds, 4, 2),
    )
    footprint = gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:4326")

    result = assign_population(footprint, population)
    opted_in = assign_population(footprint, population, antimeridian="split")

    assert result["population"].item() == pytest.approx(8 * (20 / 360))
    assert opted_in["population"].item() == pytest.approx(result["population"].item())


def test_wrapped_geographic_source_is_rejected_before_reprojection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a wrapped source ring before transforming it.

    Args:
        tmp_path: Temporary directory supplied by pytest.
        monkeypatch: Pytest helper for replacing the transform function.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k before_reprojection``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((2, 4)),
        crs="EPSG:3857",
        transform=from_bounds(-20_000_000, -1_000_000, 20_000_000, 1_000_000, 4, 2),
    )
    footprint = gpd.GeoDataFrame(
        geometry=[Polygon([(170, -5), (-170, -5), (-170, 5), (170, 5), (170, -5)])],
        crs="EPSG:4326",
    )

    transform = Mock(
        side_effect=AssertionError("wrapped source geometry reached reprojection")
    )
    monkeypatch.setattr(vector, "transform_geometries", transform)

    with pytest.raises(ValueError, match="antimeridian") as caught:
        assign_population(footprint, population, allow_reprojection=True)

    assert not isinstance(caught.value, pe.CrsMismatchError)
    transform.assert_not_called()


def test_antimeridian_split_happens_before_reprojection(tmp_path: Path) -> None:
    """Match explicit seam-safe geometry when reprojection is also requested.

    Args:
        tmp_path: Temporary directory supplied by pytest.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k split_happens_before``.
    """
    bounds = transform_bounds("EPSG:4326", "EPSG:3857", -180, -10, 180, 10)
    population = write_population(
        tmp_path / "population.tif",
        values=np.arange(1, 9).reshape(2, 4),
        crs="EPSG:3857",
        transform=from_bounds(*bounds, 4, 2),
    )
    wrapped = gpd.GeoDataFrame(
        geometry=[
            Polygon([(170, -10), (-170, -10), (-170, 10), (170, 10), (170, -10)])
        ],
        crs="EPSG:4326",
    )
    explicit = gpd.GeoDataFrame(
        geometry=[MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)])],
        crs=wrapped.crs,
    )

    automatic = assign_population(
        wrapped,
        population,
        antimeridian="split",
        allow_reprojection=True,
    )
    expected = assign_population(explicit, population, allow_reprojection=True)

    assert automatic["population"].item() == pytest.approx(
        expected["population"].item()
    )


@pytest.mark.parametrize("right", [190, 200], ids=["under-half-turn", "half-turn"])
def test_geographic_wrap_limit_uses_crs_angular_units(
    tmp_path: Path,
    right: int,
) -> None:
    """Accept valid grad edges up to exactly half a turn.

    Args:
        tmp_path: Temporary directory supplied by pytest.
        right: Polygon's eastern edge in grads.

    Returns:
        None.

    Examples:
        Run with ``pytest tests/test_vector.py -k angular_units``.
    """
    population = write_population(
        tmp_path / "population.tif",
        values=np.ones((2, 4)),
        crs="EPSG:4807",
        transform=from_bounds(0, 0, 200, 10, 4, 2),
    )
    footprint = gpd.GeoDataFrame(geometry=[box(0, 0, right, 10)], crs="EPSG:4807")

    result = assign_population(footprint, population)

    assert result["population"].item() == pytest.approx(8 * right / 200)


def test_opted_in_reprojection_does_not_mutate_the_input(tmp_path: Path) -> None:
    bounds = transform_bounds("EPSG:4326", "EPSG:3857", 0, 0, 2, 2)
    population = write_population(
        tmp_path / "population.tif",
        transform=from_bounds(*bounds, 2, 2),
    )
    footprint = gpd.GeoDataFrame(
        {"risk": ["west", "east"]},
        geometry=[box(0, 0, 1, 2), box(1, 0, 2, 2)],
        crs="EPSG:4326",
    )
    original = footprint.copy(deep=True)

    result = assign_population(footprint, population, allow_reprojection=True)

    assert result["population"].tolist() == pytest.approx([4.0, 6.0])
    assert result.crs == footprint.crs
    assert result.attrs["population_assignment"]["reprojected"] is True
    assert_geodataframe_equal(footprint, original)


@pytest.mark.parametrize(
    ("suffix", "driver"),
    [
        (".geojson", "GeoJSON"),
        (".gpkg", "GPKG"),
        (".shp", "ESRI Shapefile"),
    ],
)
def test_a_shape_file_path_is_refused_and_loading_it_first_works(
    tmp_path: Path,
    suffix: str,
    driver: str,
) -> None:
    vector_path = tmp_path / f"footprint{suffix}"
    polygon_frame().reset_index(drop=True).to_file(vector_path, driver=driver)
    population = write_population(tmp_path / "population.tif")

    with pytest.raises(ValueError, match=r"geopandas\.read_file"):
        assign_population(vector_path, population)

    result = assign_population(gpd.read_file(vector_path), population)

    assert isinstance(result, gpd.GeoDataFrame)
    assert result["population"].tolist() == [7.0, 3.0]


def test_population_nodata_is_excluded(tmp_path: Path) -> None:
    population = write_population(
        tmp_path / "population.tif",
        values=np.array([[1.0, -9999.0], [3.0, 4.0]]),
    )
    footprint = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs="EPSG:3857")

    result = assign_population(footprint, population)

    assert result["population"].item() == 8.0


def test_overlapping_polygons_fail_by_default_and_can_be_allowed(
    tmp_path: Path,
) -> None:
    population = write_population(tmp_path / "population.tif")
    footprint = gpd.GeoDataFrame(
        {"name": ["all", "right"]},
        geometry=[box(0, 0, 2, 2), box(1, 0, 2, 2)],
        crs="EPSG:3857",
    )

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(footprint, population)

    result = assign_population(footprint, population, allow_overlaps=True)

    assert result["population"].tolist() == [10.0, 6.0]
    assert result.attrs["population_assignment"]["overlaps_allowed"] is True


@pytest.mark.parametrize(
    ("geometry", "message"),
    [
        (None, "no geometry"),
        (Polygon(), "empty geometry"),
        (Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)]), "invalid geometry"),
        (LineString([(0, 0), (1, 1)]), "only Polygon or MultiPolygon"),
    ],
)
def test_bad_vector_geometry_fails(
    tmp_path: Path,
    geometry,
    message: str,
) -> None:
    population = write_population(tmp_path / "population.tif")
    footprint = gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:3857")

    with pytest.raises(ValueError, match=message):
        assign_population(footprint, population)


def test_empty_vector_and_missing_crs_fail(tmp_path: Path) -> None:
    population = write_population(tmp_path / "population.tif")
    empty = gpd.GeoDataFrame(geometry=[], crs="EPSG:3857")
    missing_crs = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)])

    with pytest.raises(ValueError, match="at least one polygon"):
        assign_population(empty, population)
    with pytest.raises(ValueError, match="must define a CRS"):
        assign_population(missing_crs, population)


def test_polygon_outside_population_coverage_fails(tmp_path: Path) -> None:
    population = write_population(tmp_path / "population.tif")
    footprint = gpd.GeoDataFrame(geometry=[box(10, 10, 11, 11)], crs="EPSG:3857")

    with pytest.raises(
        pe.PartialCoverageError, match="entirely outside the population raster"
    ):
        assign_population(footprint, population)


def test_existing_population_column_fails(tmp_path: Path) -> None:
    population = write_population(tmp_path / "population.tif")
    footprint = polygon_frame()
    footprint["people"] = 0

    with pytest.raises(ValueError, match="already has a column"):
        assign_population(footprint, population, population_column="people")


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.array([[1.0, np.inf], [3.0, 4.0]]), "must be real numbers"),
        (np.array([[1.0, -0.1], [3.0, 4.0]]), "cannot be negative"),
    ],
)
def test_invalid_population_values_fail(
    tmp_path: Path,
    values: np.ndarray,
    message: str,
) -> None:
    population = write_population(tmp_path / "population.tif", values=values)

    with pytest.raises(ValueError, match=message):
        assign_population(polygon_frame(), population)


def test_density_metadata_fails(tmp_path: Path) -> None:
    population = write_population(
        tmp_path / "population.tif",
        tags={"units": "people per square kilometer"},
    )

    with pytest.raises(ValueError, match="describes density"):
        assign_population(polygon_frame(), population)


def test_a_population_reader_is_refused(tmp_path: Path) -> None:
    population_path = write_population(tmp_path / "population.tif")

    with rasterio.open(population_path) as population:
        with pytest.raises(TypeError, match=r"pe\.PopulationGrid"):
            assign_population(polygon_frame(), cast("Any", population))
        assert not population.closed


def test_vector_rejects_tabular_population_and_raster_band(tmp_path: Path) -> None:
    population = write_population(tmp_path / "population.tif")
    tabular_population = pd.DataFrame({"population": [1]})

    with pytest.raises(TypeError, match="require a population raster"):
        assign_population(polygon_frame(), tabular_population)
    with pytest.raises(ValueError, match="footprint_band applies only to raster"):
        assign_population(polygon_frame(), population, footprint_band=1)


def test_vector_footprint_rejects_tabular_population_and_raster_band(
    tmp_path: Path,
) -> None:
    footprint = polygon_frame()
    population = write_population(tmp_path / "population.tif")
    tabular_population = pd.DataFrame({"population": [1]})

    with pytest.raises(TypeError, match="require a population raster"):
        assign_population(footprint, tabular_population)
    with pytest.raises(ValueError, match="footprint_band applies only to raster"):
        assign_population(footprint, population, footprint_band=1)


@pytest.mark.parametrize(
    ("summary", "message"),
    [
        (pd.DataFrame({"sum": [1.0]}), "result that does not look right"),
        (
            pd.DataFrame(
                {
                    "__population_exposure_row__": [0, 1],
                    "sum": [1.0, 1.0],
                    "count": [1.0, 1.0],
                }
            ),
            "result that does not look right",
        ),
        (
            pd.DataFrame(
                {
                    "__population_exposure_row__": [1],
                    "sum": [1.0],
                    "count": [1.0],
                }
            ),
            "did not return every",
        ),
        (
            pd.DataFrame(
                {
                    "__population_exposure_row__": [0],
                    "sum": [1.0],
                    "count": [np.inf],
                }
            ),
            "count of cells with values that is not valid",
        ),
        (
            pd.DataFrame(
                {
                    "__population_exposure_row__": [0],
                    "sum": [np.inf],
                    "count": [1.0],
                }
            ),
            "population total that is not a real number",
        ),
        (
            pd.DataFrame(
                {
                    "__population_exposure_row__": [0],
                    "sum": [-1.0],
                    "count": [1.0],
                }
            ),
            "negative population",
        ),
    ],
)
def test_unexpected_exactextract_results_fail(
    summary: pd.DataFrame,
    message: str,
) -> None:
    with pytest.raises((RuntimeError, ValueError), match=message):
        FeatureAudit.ordered_totals(
            summary,
            expected_rows=1,
            spatial_coverage=np.array([1.0]),
        )


def test_no_valid_cells_return_missing_after_spatial_coverage_check() -> None:
    summary = pd.DataFrame(
        {
            "__population_exposure_row__": [0],
            "sum": [np.nan],
            "count": [0.0],
        }
    )

    totals, valid_cells = FeatureAudit.ordered_totals(
        summary,
        expected_rows=1,
        spatial_coverage=np.array([0.5]),
    )

    assert np.isnan(totals).all()
    np.testing.assert_array_equal(valid_cells, [0.0])


def test_geodesic_area_rejects_a_half_earth_polygon() -> None:
    with pytest.raises(ValueError, match="half or more"):
        GeodesicMeasurer().area(box(-180, 0, 180, 90))


def test_geodesic_area_rejects_nonpositive_area() -> None:
    geometry = Polygon([(0, 0), (1, 0), (2, 0), (0, 0)])

    with pytest.raises(ValueError, match="area of zero or less"):
        GeodesicMeasurer().area(geometry)


@pytest.mark.parametrize(
    ("geometry", "message"),
    [
        (GeometryCollection(), "no area"),
        (GeometryCollection([LineString([(0, 0), (1, 1)])]), "no polygon area"),
    ],
)
def test_geodesic_area_rejects_no_polygonal_area(geometry, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        GeodesicMeasurer().area(geometry)


@pytest.mark.parametrize("geometry", [Polygon(), MultiPolygon()])
def test_geodesic_area_rejects_empty_polygonal_geometry(geometry) -> None:
    with pytest.raises(ValueError, match="empty WGS84 polygon"):
        GeodesicMeasurer().area(geometry)


def test_geodesic_area_is_independent_of_ring_orientation() -> None:
    counterclockwise = box(0, 0, 20, 10)
    clockwise = Polygon(tuple(reversed(counterclockwise.exterior.coords)))

    assert GeodesicMeasurer().area(clockwise) == pytest.approx(
        GeodesicMeasurer().area(counterclockwise),
        abs=1e-6,
    )


def test_geodesic_area_densification_bounds_a_world_spanning_ring() -> None:
    densified = GeodesicMeasurer().densify(box(-180, -90, 180, 90))

    assert len(densified.exterior.coords) == 10_801


def test_geodesic_area_densification_precheck_counts_duplicate_vertices() -> None:
    geometry = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (0, 0)])

    densified = GeodesicMeasurer().densify(geometry)

    assert GeodesicMeasurer().ring_point_count(geometry.exterior) == len(
        densified.exterior.coords
    )
    assert GeodesicMeasurer().added_ring_points(geometry.exterior) == 36


def test_geodesic_area_densification_counts_added_vertices_with_duplicate_edges(
    monkeypatch,
) -> None:
    geometry = Polygon([(0, 0), (0, 0), (1, 0), (1, 1), (0, 0)])
    measurer = GeodesicMeasurer(max_added_points=31)
    monkeypatch.setattr(
        vector.shapely,
        "segmentize",
        lambda *_args, **_kwargs: pytest.fail("segmentize must not run"),
    )

    with pytest.raises(ValueError, match=r"would add 32 points"):
        measurer.densify(geometry)


def test_geodesic_area_densification_accepts_detailed_ring_with_no_added_vertices(
    monkeypatch,
) -> None:
    geometry = Polygon([(0, 0), (0.05, 0), (0.05, 0.05), (0, 0.05)])
    measurer = GeodesicMeasurer(max_added_points=2)

    densified = measurer.densify(geometry)

    assert len(geometry.exterior.coords) > 2
    assert measurer.added_ring_points(geometry.exterior) == 0
    assert len(densified.exterior.coords) == len(geometry.exterior.coords)


def test_geodesic_area_densification_allows_exact_added_vertex_budget(
    monkeypatch,
) -> None:
    geometry = box(0, 0, 0.2, 0.1)
    measurer = GeodesicMeasurer(max_added_points=2)

    densified = measurer.densify(geometry)

    assert measurer.added_ring_points(geometry.exterior) == 2
    assert len(densified.exterior.coords) == 7


def test_geodesic_area_densification_rejects_excess_added_vertices_before_segmentize(
    monkeypatch,
) -> None:
    geometry = box(0, 0, 0.2, 0.1)
    measurer = GeodesicMeasurer(max_added_points=1)

    def fail_segmentize(*_args, **_kwargs):
        pytest.fail("segmentize must not run when the added-vertex budget is exceeded")

    monkeypatch.setattr(vector.shapely, "segmentize", fail_segmentize)

    with pytest.raises(
        ValueError,
        match=r"would add 2 points. The most allowed is 1",
    ):
        measurer.densify(geometry)


def test_geodesic_area_densification_shares_budget_across_multipolygon(
    monkeypatch,
) -> None:
    part = box(0, 0, 0.2, 0.1)
    geometry = MultiPolygon([part, translate(part, xoff=1)])
    measurer = GeodesicMeasurer(max_added_points=3)
    monkeypatch.setattr(
        vector.shapely,
        "segmentize",
        lambda *_args, **_kwargs: pytest.fail("segmentize must not run"),
    )

    with pytest.raises(ValueError, match=r"would add 4 points"):
        measurer.densify(geometry)


def test_geodesic_area_densification_counts_holes_in_shared_budget(monkeypatch) -> None:
    geometry = Polygon(
        box(0, 0, 0.4, 0.3).exterior.coords,
        holes=[box(0.1, 0.1, 0.3, 0.2).exterior.coords],
    )
    measurer = GeodesicMeasurer(max_added_points=11)
    monkeypatch.setattr(
        vector.shapely,
        "segmentize",
        lambda *_args, **_kwargs: pytest.fail("segmentize must not run"),
    )

    with pytest.raises(ValueError, match=r"would add 12 points"):
        measurer.densify(geometry)


@pytest.mark.parametrize(
    "ring",
    [
        LinearRing(),
        LinearRing([(0, 0), (np.nan, 0), (0, 0)]),
    ],
)
def test_geodesic_area_densification_rejects_invalid_ring(ring) -> None:
    with pytest.raises(ValueError, match=r"empty|not real numbers"):
        GeodesicMeasurer().ring_point_count(ring)


def test_geodesic_area_densification_rejects_nonpolygonal_segmentize_output(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        vector.shapely,
        "segmentize",
        lambda *_args, **_kwargs: LineString([(0, 0), (0.1, 0.1)]),
    )

    with pytest.raises(RuntimeError, match="did not produce a polygon shape"):
        GeodesicMeasurer().densify(box(0, 0, 0.1, 0.1))


# A shape from merged weather-alert zones. Its second corner sits on the side
# from (-81.94, 27.26) to (-81.98, 27.08), off by about 2e-15 degrees.
NEAR_TOUCHING_OUTLINE = shapely.from_wkt(
    "POLYGON ((-81.98 27.08, -81.96536585365854 27.14585365853657, -81.86 27.35, "
    "-81.79 27.35, -81.89 27.14, -81.97 27.04, -82.02 27.04, -81.99935483870968 27.08, "
    "-82.02 27.08, -82.01 27.26, -81.94 27.26, -81.98 27.08))"
)


def test_an_outline_that_nearly_touches_itself_keeps_every_inside_cell(
    tmp_path: Path,
) -> None:
    """Count the cells exactextract alone marks as outside, issue #185.

    On a raster of ones, the right total is the shape's area in cells. Without
    rounding, exactextract 0.3.0 leaves out 5 or 6 whole cells inside the
    shape, depending on the machine.
    """
    cell = 1 / 120
    path = write_population(
        tmp_path / "ones.tif",
        values=np.ones((48, 48)),
        crs="EPSG:4326",
        transform=from_origin(-82.1, 27.4, cell, cell),
    )
    footprint = gpd.GeoDataFrame(geometry=[NEAR_TOUCHING_OUTLINE], crs="EPSG:4326")

    result = assign_population(footprint, path)

    expected = NEAR_TOUCHING_OUTLINE.area / cell**2
    assert result["population"].iloc[0] == pytest.approx(expected, abs=1e-6)


def test_the_near_touching_outline_still_fools_exactextract_alone(
    tmp_path: Path,
) -> None:
    """Show the upstream bug is still there, so the rounding is still needed.

    When this fails, a new exactextract has fixed
    https://github.com/isciences/exactextract/issues/200, and the rounding in
    ``FineGrid.repair`` in ``_measurement.py`` may no longer be needed.
    """
    cell = 1 / 120
    path = write_population(
        tmp_path / "ones.tif",
        values=np.ones((48, 48)),
        crs="EPSG:4326",
        transform=from_origin(-82.1, 27.4, cell, cell),
    )
    frame = gpd.GeoDataFrame(geometry=[NEAR_TOUCHING_OUTLINE], crs="EPSG:4326")
    with rasterio.open(path) as raster:
        found = exact_extract(raster, frame, "sum", output="pandas")

    # How many cells it drops depends on floating-point details: 5 on macOS
    # arm64 and 6 on Linux x86-64. So check only that it drops at least one.
    expected = NEAR_TOUCHING_OUTLINE.area / cell**2
    assert float(found["sum"].iloc[0]) < expected - 0.5


def test_only_outlines_that_rounding_repairs_are_rounded() -> None:
    """Round the near-touching shape, and leave an ordinary box as drawn.

    In the shape from issue #185, the outline runs out to (-81.98, 27.08) and
    back along the same line. Rounding drops that spike, which covers no area.
    The box keeps its points when rounded, so it is measured as drawn.
    """
    plain = box(10.123456789123, 0, 11, 1)

    repaired = FineGrid.for_cell(1 / 120).repair([NEAR_TOUCHING_OUTLINE, plain])

    assert len(repaired[0].exterior.coords) < len(NEAR_TOUCHING_OUTLINE.exterior.coords)
    changed = shapely.symmetric_difference(NEAR_TOUCHING_OUTLINE, repaired[0]).area
    assert changed <= NEAR_TOUCHING_OUTLINE.length * 1e-9
    assert repaired[1] is plain


def test_a_shape_that_only_just_reaches_data_is_not_cut_off_by_rounding(
    tmp_path: Path,
) -> None:
    """Measure again, as drawn, a shape rounding would leave with no data.

    The left cell has no data and the right cell has 5 people. The shape
    reaches 1e-7 of a cell into the right one, which rounding to the 1e-6 grid
    for unit cells would remove.
    """
    path = write_population(
        tmp_path / "edge.tif",
        values=np.array([[-9999.0, 5.0]]),
        crs="EPSG:3857",
        transform=from_origin(0, 1, 1, 1),
    )
    footprint = gpd.GeoDataFrame(geometry=[box(0.1, 0, 1.0000001, 1)], crs="EPSG:3857")

    result = assign_population(footprint, path, allow_missing_population_data=True)

    assert result["population"].iloc[0] == pytest.approx(5e-7, rel=1e-3)
    assert result["population_data_fraction"].iloc[0] > 0


def test_rounding_a_long_thin_shape_keeps_its_data_complete(tmp_path: Path) -> None:
    """The share with data compares counts and area of the same, rounded, shapes.

    Rounding the top edge from 1.0000004 to 1 takes 0.004 cells off a shape
    10,000 cells long, more than the 0.001-cell allowance, so comparing the
    rounded count with the original area would call the data incomplete.
    """
    path = write_population(
        tmp_path / "strip.tif",
        values=np.ones((2, 10_000)),
        crs="EPSG:3857",
        transform=from_origin(0, 2, 1, 1),
    )
    footprint = gpd.GeoDataFrame(
        geometry=[box(0, 0, 10_000, 1.0000004)], crs="EPSG:3857"
    )

    result = assign_population(footprint, path)

    assert result["population_data_fraction"].iloc[0] == 1.0
    assert result["population_data_fraction"].iloc[0] == 1.0


def test_a_no_data_shape_does_not_gain_a_rounding_sliver_of_data(
    tmp_path: Path,
) -> None:
    """A shape on a cell edge that is off the grid stays without data.

    The cells start at x = 0.3333336667, which is not on the 1e-6 grid. The
    shape covers exactly the no-data cell, and rounding its right edge up to
    1.333334 would reach 3.3e-7 of a cell into the 5-person cell.
    """
    x0 = 0.3333336667
    path = write_population(
        tmp_path / "offset.tif",
        values=np.array([[-9999.0, 5.0]]),
        crs="EPSG:3857",
        transform=from_origin(x0, 1, 1, 1),
    )
    footprint = gpd.GeoDataFrame(geometry=[box(x0, 0, x0 + 1, 1)], crs="EPSG:3857")

    result = assign_population(footprint, path, allow_missing_population_data=True)
    with rasterio.open(path) as raster:
        as_drawn = exact_extract(raster, footprint, "sum", output="pandas")

    # Floating-point noise in x0 + 1 leaves a speck of about 1e-15 people even
    # for the shape as drawn. Rounding would have added about 1.7e-6.
    assert result["population"].iloc[0] == pytest.approx(
        float(as_drawn["sum"].iloc[0]), abs=1e-12
    )
    assert result["population_data_fraction"].iloc[0] < 1e-12


def test_a_tiny_shape_on_a_data_edge_gains_no_data_from_rounding(
    tmp_path: Path,
) -> None:
    """A tiny box next to a cell with data stays over no-data only.

    The cell edge sits at 2**-21 + 2**-25, off the 1e-6 grid for unit cells.
    """
    edge = 2**-21 + 2**-25
    path = write_population(
        tmp_path / "edge.tif",
        values=np.array([[-9999.0, 5.0]]),
        crs="EPSG:3857",
        transform=from_origin(edge - 1, 1, 1, 1),
    )
    footprint = gpd.GeoDataFrame(
        geometry=[box(edge - 1e-8, 0.49e-6, edge, 0.51e-6)], crs="EPSG:3857"
    )

    result = assign_population(footprint, path, allow_missing_population_data=True)

    assert np.isnan(result["population"].iloc[0])


def test_a_complete_shape_on_an_offset_grid_stays_complete(tmp_path: Path) -> None:
    """A shape that exactly covers a row of full cells is complete.

    The rows start at y = 0.3333336667, off the 1e-6 grid, so rounding would
    move the shape 0.003 cells into the no-data row above it.
    """
    y0 = 0.3333336667
    path = write_population(
        tmp_path / "rows.tif",
        values=np.vstack([np.full(10_000, -9999.0), np.ones(10_000)]),
        crs="EPSG:3857",
        transform=from_origin(0, y0 + 2, 1, 1),
    )
    footprint = gpd.GeoDataFrame(geometry=[box(0, y0, 10_000, y0 + 1)], crs="EPSG:3857")

    result = assign_population(footprint, path)

    assert result["population_data_fraction"].iloc[0] == 1.0
    assert result["population"].iloc[0] == pytest.approx(10_000)


def test_a_shape_geos_cannot_round_is_measured_as_drawn() -> None:
    """One outline GEOS refuses to round must not stop the others."""
    folded = Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 3), (1, 1), (0, 1)])
    plain = box(0, 0, 1, 1)

    repaired = FineGrid(1e-9).repair([folded, NEAR_TOUCHING_OUTLINE, plain])

    assert repaired[0] is folded
    assert len(repaired[1].exterior.coords) < len(NEAR_TOUCHING_OUTLINE.exterior.coords)
    assert repaired[2] is plain


def test_vector_assignment_honors_an_external_population_mask(tmp_path: Path) -> None:
    """The mask can keep the no-data tag and exclude a positive count."""
    population = write_population(
        tmp_path / "population.tif",
        values=np.array([[10, 20, 30, 0]]),
        transform=from_origin(0, 1, 1, 1),
        nodata=20,
    )
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=False),
        rasterio.open(population, "r+") as dataset,
    ):
        dataset.write_mask(np.array([[255, 255, 0, 255]], dtype="uint8"))
    footprint = gpd.GeoDataFrame(
        geometry=[box(0, 0, 2, 1), box(2, 0, 3, 1), box(3, 0, 4, 1)],
        crs="EPSG:3857",
    )

    result = assign_population(
        footprint, population, allow_missing_population_data=True
    )

    np.testing.assert_array_equal(result["population"], [30, np.nan, 0])
    np.testing.assert_array_equal(result["population_data_fraction"], [1, 0, 1])


def _write_four_by_four(path: Path) -> Path:
    """Write a 4 by 4 raster of one-degree cells with 10 people in each."""
    return write_population(
        path,
        values=np.full((4, 4), 10.0),
        crs="EPSG:4326",
        transform=from_origin(0, 4, 1, 1),
        nodata=-1,
    )


def test_non_polygon_message_advice_gives_an_accepted_footprint(
    tmp_path: Path,
) -> None:
    mixed = GeometryCollection(
        [box(0.5, 0.5, 1.5, 1.5), LineString([(1.5, 1.5), (3, 3)])]
    )
    footprint = gpd.GeoDataFrame({"id": ["a"]}, geometry=[mixed], crs="EPSG:4326")
    population = _write_four_by_four(tmp_path / "pop.tif")

    with pytest.raises(ValueError, match="no area") as error:
        assign_population(footprint, population)
    assert "keep_geom_type" not in str(error.value)

    # Run the advice from the message.
    parts = footprint.explode(index_parts=False)
    parts = parts[parts.geom_type.isin(["Polygon", "MultiPolygon"])]
    fixed = parts.dissolve(by="id").reset_index()

    assert assign_population(fixed, population)["population"].tolist() == [10.0]


@pytest.mark.parametrize(
    ("geometry", "found"),
    [
        (LineString([(0.5, 0.5), (1.5, 1.5)]), "LineString"),
        (shapely.Point(1, 1), "Point"),
    ],
)
def test_bare_line_or_point_footprint_gets_the_same_hint(
    tmp_path: Path, geometry, found: str
) -> None:
    footprint = gpd.GeoDataFrame({"id": ["a"]}, geometry=[geometry], crs="EPSG:4326")
    population = _write_four_by_four(tmp_path / "pop.tif")

    with pytest.raises(
        ValueError, match=rf"Found {found}\..*no area.*explode.*dissolve"
    ):
        assign_population(footprint, population)
