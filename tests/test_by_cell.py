"""Tests for breaking each footprint's population down by grid cell."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
import xarray as xr
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

import population_exposure as pe
from population_exposure import by_cell
from population_exposure.by_cell import _Edges, _Pieces

NODATA = -1.0
# The function without its type hints, to check what happens with wrong types.
assign_anything = cast("Any", pe.assign_population_by_cell)
# One thirtieth of a degree, so 0.25 degree cells hold 7.5 pixels and every
# quarter-degree edge cuts through a pixel unless the raster is lined up.
PIXEL = 1 / 120
WORLDPOP_SHIFT = 0.00125


def write_raster(
    path: Path,
    values: np.ndarray,
    *,
    west: float,
    north: float,
    size: float,
    crs: str = "EPSG:4326",
    mask: np.ndarray | None = None,
) -> Path:
    """Write a one-band population GeoTIFF.

    Args:
        path: Where to write it.
        values: The pixel values, row by row from the north.
        west: The west edge.
        north: The north edge.
        size: The width and height of one pixel.
        crs: The coordinate system.
        mask: True where a pixel should be masked out by an explicit mask.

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
        crs=crs,
        transform=from_origin(west, north, size, size),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("float64"), 1)
        if mask is not None:
            dataset.write_mask(np.where(mask, 0, 255).astype("uint8"))
    return path


def frame(shapes: list, crs: str = "EPSG:4326", **columns: list) -> gpd.GeoDataFrame:
    """Build a footprint table.

    Args:
        shapes: The polygons.
        crs: Their coordinate system.
        **columns: Any other columns.

    Returns:
        The table.
    """
    return gpd.GeoDataFrame(columns, geometry=shapes, crs=crs)


def row_sums(result: pd.DataFrame, column: str = "population") -> pd.Series:
    """Add up each footprint's rows, keeping NaN when every row is NaN.

    Args:
        result: The output of ``assign_population_by_cell``.
        column: The population column.

    Returns:
        One total per footprint label.
    """
    return result.groupby(level=0, sort=False)[column].sum(min_count=1)


def assert_conserved(by_cell_result: pd.DataFrame, direct: gpd.GeoDataFrame) -> None:
    """Check each footprint's rows add up to its direct total within 1e-6.

    Args:
        by_cell_result: The output of ``assign_population_by_cell``.
        direct: The output of ``assign_population`` for the same footprints.
    """
    sums = row_sums(by_cell_result).reindex(direct.index)
    expected = direct["population"]
    both_missing = sums.isna() & expected.isna()
    gap = (sums - expected).abs()
    allowed = 1e-6 * np.maximum(expected.abs(), 1.0)
    assert (both_missing | (gap <= allowed)).all(), pd.DataFrame(
        {"rows": sums, "direct": expected}
    )


@pytest.fixture
def issue_raster(tmp_path: Path) -> Path:
    """The 4 by 4 raster from issue 258."""
    values = np.arange(1, 17, dtype="float64").reshape(4, 4) * 10
    return write_raster(tmp_path / "pop.tif", values, west=0, north=4, size=1)


@pytest.fixture
def coarse_world_raster(tmp_path: Path) -> Path:
    """A whole-world raster of five-degree pixels, quick to grid."""
    rng = np.random.default_rng(258)
    values = rng.integers(0, 1000, size=(36, 72)).astype("float64")
    return write_raster(tmp_path / "coarse.tif", values, west=-180, north=90, size=5)


@pytest.fixture
def world_raster(tmp_path: Path) -> Path:
    """A whole-world raster of one-degree pixels with varied values."""
    rng = np.random.default_rng(258)
    values = rng.integers(0, 1000, size=(180, 360)).astype("float64")
    return write_raster(tmp_path / "world.tif", values, west=-180, north=90, size=1)


def test_issue_example_needs_no_cleaning(issue_raster: Path) -> None:
    regions = frame(
        [
            box(1, 1, 3, 3),
            box(0.5, 0.5, 2.5, 3.5).difference(box(1.2, 1.2, 1.8, 1.8)),
        ],
        name=["a", "b"],
    )
    result = pe.assign_population_by_cell(
        regions, issue_raster, grid=1.0, allow_overlaps=True
    )
    totals = row_sums(result)
    assert totals.loc[0] == pytest.approx(340.0)
    assert totals.loc[1] == pytest.approx(444.0)
    # Region a spans cells centered on 1, 2 and 3 in each direction. A cell it
    # only touches along an edge or at a corner gets no row.
    assert len(result.loc[[0]]) == 9
    assert sorted(set(result.loc[[0], "longitude"])) == [1.0, 2.0, 3.0]
    assert (result["population"] > 0).all()
    joined = result.join(regions.drop(columns="geometry"))
    assert joined.groupby("name")["population"].sum().to_dict() == pytest.approx(
        {"a": 340.0, "b": 444.0}
    )


def test_result_shape_and_attributes(issue_raster: Path) -> None:
    regions = frame([box(0.5, 0.5, 2.5, 3.5)], name=["b"])
    regions.index = pd.Index(["first"], name="region")
    result = pe.assign_population_by_cell(regions, issue_raster, grid=1.0)
    assert result.columns.tolist() == [
        "longitude",
        "latitude",
        "population",
        "population_data_fraction",
        "population_data_complete",
    ]
    assert result.index.name == "region"
    assert set(result.index) == {"first"}
    # Rows run from north to south, then from west to east.
    order = result[["latitude", "longitude"]].to_numpy()
    expected = sorted(order.tolist(), key=lambda pair: (-pair[0], pair[1]))
    assert order.tolist() == expected
    assert set(result.attrs) == {
        "population_assignment",
        "population_source",
        "population_grid",
    }
    assert result.attrs["population_grid"] == {
        "cell_size": 1.0,
        "longitude_range": "starts_at_minus_180",
    }
    assert result.attrs["population_assignment"]["method"] == (
        "exactextract_coverage_by_cell"
    )
    assert result["population_data_complete"].all()


def test_population_column_is_renamed(issue_raster: Path) -> None:
    regions = frame([box(1, 1, 3, 3)])
    result = pe.assign_population_by_cell(
        regions, issue_raster, grid=1.0, population_column="people"
    )
    assert "people" in result.columns
    assert result["people"].sum() == pytest.approx(340.0)


@pytest.mark.parametrize("name", ["longitude", "latitude"])
def test_population_column_cannot_be_a_label(issue_raster: Path, name: str) -> None:
    with pytest.raises(ValueError, match="holds the grid cell labels"):
        pe.assign_population_by_cell(
            frame([box(1, 1, 3, 3)]), issue_raster, population_column=name, grid=0.25
        )


@pytest.mark.parametrize(
    "longitude_range",
    list(pe.LongitudeRange),
)
# Cells smaller than the five-degree pixels, as big, bigger, and not lined up
# with them. The raster is coarse because sum_population_to_grid takes about
# as long as there are cells in the whole world.
@pytest.mark.parametrize("cell_size", [2.5, 5.0, 10.0, 7.0])
def test_labels_and_cells_match_the_grid(
    coarse_world_raster: Path, longitude_range: pe.LongitudeRange, cell_size: float
) -> None:
    # Three boxes cover the whole world, so every cell of the grid is covered,
    # including the date-line column and the clipped polar rows.
    world = frame([box(west, -90, west + 120, 90) for west in (-180, -60, 60)])
    result = pe.assign_population_by_cell(
        world,
        coarse_world_raster,
        grid=cell_size,
        longitude_range=longitude_range,
    )
    grid = pe.sum_population_to_grid(
        coarse_world_raster, cell_size=cell_size, longitude_range=longitude_range
    )
    added = (
        result.groupby(["latitude", "longitude"], sort=False)["population"]
        .sum()
        .reset_index()
        .sort_values(["latitude", "longitude"], ascending=[False, True])
    )
    assert len(added) == len(grid)
    assert added["longitude"].tolist() == grid["longitude"].tolist()
    assert added["latitude"].tolist() == grid["latitude"].tolist()
    # Seven-degree cells cut through five-degree pixels, and the grid table
    # stores each cell's share of a pixel with about seven significant digits.
    np.testing.assert_allclose(
        added["population"].to_numpy(), grid["population"].to_numpy(), rtol=1e-6
    )
    # Each box's own rows run north to south, then west to east.
    for _, rows in result.groupby(level=0):
        order = rows[["latitude", "longitude"]].to_numpy().tolist()
        assert order == sorted(order, key=lambda pair: (-pair[0], pair[1]))


@pytest.mark.parametrize("longitude_range", list(pe.LongitudeRange))
def test_merges_exactly_with_the_grid(
    tmp_path: Path, longitude_range: pe.LongitudeRange
) -> None:
    cell_size = 0.25
    # A band all the way around the globe, so the date line is included, but
    # only two degrees tall, so the grid table is quick to build.
    rng = np.random.default_rng(3)
    values = rng.integers(0, 1000, size=(2, 360)).astype("float64")
    band = write_raster(tmp_path / "band.tif", values, west=-180, north=-10, size=1)
    regions = frame(
        [
            box(-10.3, -11.9, 3.7, -10.1),
            box(100.05, -11.4, 140.3, -10.2),
            box(177.3, -11.2, 180.0, -10.1),
            box(-180.0, -11.2, -178.6, -10.1),
        ],
        allow=[1, 2, 3, 4],
    )
    result = pe.assign_population_by_cell(
        regions, band, grid=cell_size, longitude_range=longitude_range
    )
    grid = pe.sum_population_to_grid(
        band, cell_size=cell_size, longitude_range=longitude_range
    )
    merged = result.merge(
        grid, on=["longitude", "latitude"], how="left", validate="many_to_one"
    )
    assert merged["population_y"].notna().all()


def test_cells_smaller_than_pixels_are_shared_by_area(issue_raster: Path) -> None:
    # Cells of 0.25 degrees inside a 1 degree pixel each get a sixteenth.
    result = pe.assign_population_by_cell(
        frame([box(0, 3, 1, 4)]), issue_raster, grid=0.25
    )
    assert len(result) == 25
    inside = result[
        result["longitude"].between(0.25, 0.75) & result["latitude"].between(3.25, 3.75)
    ]
    assert inside["population"].tolist() == pytest.approx([10 / 16] * 9)
    assert result["population"].sum() == pytest.approx(10.0)


def test_border_pixel_is_shared_by_true_area(tmp_path: Path) -> None:
    # One pixel from 0 to 1 is cut by the cell edge at 0.5. A triangle covers
    # a quarter of the pixel, all of it east of the edge, so the western cell
    # gets nothing, though the pixel is split half and half by width.
    path = write_raster(
        tmp_path / "one.tif", np.array([[100.0]]), west=0, north=1, size=1
    )
    triangle = Polygon([(0.5, 0.0), (1.0, 0.0), (1.0, 1.0)])
    result = pe.assign_population_by_cell(frame([triangle]), path, grid=1.0)
    assert result["longitude"].tolist() == [1.0, 1.0]
    assert result["population"].sum() == pytest.approx(25.0)


def test_date_line_column_is_one_column(world_raster: Path) -> None:
    crossing = Polygon([(179.6, -10), (-179.6, -10), (-179.6, 10), (179.6, 10)])
    regions = frame([crossing])
    result = pe.assign_population_by_cell(
        regions, world_raster, grid=0.25, antimeridian="split"
    )
    direct = pe.assign_population(regions, world_raster, antimeridian="split")
    assert_conserved(result, direct)
    assert not result.duplicated(["longitude", "latitude"]).any()
    assert -180.0 in set(result["longitude"])
    assert 180.0 not in set(result["longitude"])
    ends = pe.assign_population_by_cell(
        regions,
        world_raster,
        grid=0.25,
        antimeridian="split",
        longitude_range="ends_at_180",
    )
    assert 180.0 in set(ends["longitude"])
    assert -180.0 not in set(ends["longitude"])


def test_full_turn_raster_offset_from_the_date_line(tmp_path: Path) -> None:
    # The raster runs a whole turn from just east of -179.5, so its last
    # sliver of pixels, east of 180.5, belongs to the column that wraps
    # around to the west edge. It must keep its people.
    values = np.ones((4, 360))
    path = write_raster(tmp_path / "turn.tif", values, west=-179.499, north=2, size=1)
    sliver = frame([box(180.5, 0, 180.501, 1)])
    result = pe.assign_population_by_cell(sliver, path, grid=1.0)
    direct = pe.assign_population(sliver, path)
    assert direct["population"].iloc[0] > 0
    assert_conserved(result, direct)


def test_parts_sharing_a_pixel_match_assign_population(tmp_path: Path) -> None:
    # Two parts cover 0.1 and 0.2 of one 100-person pixel. Measured whole,
    # as assign_population measures it, the totals agree.
    path = write_raster(
        tmp_path / "one.tif", np.full((4, 4), 100.0), west=0, north=4, size=1
    )
    two_parts = shapely.MultiPolygon([box(1, 1, 1.1, 2), box(1.5, 1, 1.7, 2)])
    regions = frame([two_parts])
    result = pe.assign_population_by_cell(regions, path, grid=1.0)
    direct = pe.assign_population(regions, path)
    assert_conserved(result, direct)


def test_parts_far_apart_match_assign_population(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    values = rng.random((60, 120)) * 100
    path = write_raster(tmp_path / "wide.tif", values, west=0, north=6, size=0.1)
    # Two parts that share pixels, and a third far to the east.
    islands = shapely.MultiPolygon(
        [
            shapely.Point(1.0, 3.0).buffer(0.83),
            shapely.Point(2.04, 3.0).buffer(0.2),
            shapely.Point(10.5, 2.0).buffer(0.97),
        ]
    )
    regions = frame([islands])
    result = pe.assign_population_by_cell(regions, path, grid=0.25)
    direct = pe.assign_population(regions, path)
    assert_conserved(result, direct)


def test_raster_stopping_short_of_the_pole(tmp_path: Path) -> None:
    # Like LandScan 2000, the raster stops at 86 degrees north.
    values = np.ones((176, 360))
    path = write_raster(tmp_path / "short.tif", values, west=-180, north=86, size=1)
    arctic = frame([box(10, 80, 20, 90)])
    with pytest.raises(pe.PartialCoverageError):
        pe.assign_population_by_cell(arctic, path, grid=7.0)
    result = pe.assign_population_by_cell(
        arctic, path, grid=7.0, allow_partial_coverage=True
    )
    assert result["latitude"].max() <= 84.0 + 1e-9
    assert result["population_coverage_fraction"].iloc[0] < 1.0
    assert not result["population_coverage_complete"].any()
    assert result["population"].sum() == pytest.approx(60.0)


def test_missing_is_not_zero(tmp_path: Path) -> None:
    values = np.array([[5.0, NODATA], [0.0, 7.0]])
    # The no-data pixel is masked too, because an explicit mask replaces the
    # no-data tag.
    mask = np.array([[False, True], [False, True]])
    path = write_raster(
        tmp_path / "mixed.tif", values, west=0, north=2, size=1, mask=mask
    )
    regions = frame([box(0, 0, 2, 2)])
    result = pe.assign_population_by_cell(regions, path, grid=1.0)
    by_place = result.set_index(["longitude", "latitude"])
    # The cell labeled (1, 1) holds a quarter of each pixel.
    middle = by_place.loc[(1.0, 1.0)]
    assert middle["population"] == pytest.approx(5 / 4)
    assert middle["population_data_fraction"] == pytest.approx(0.5)
    assert not middle["population_data_complete"]
    # The corner cell over the no-data pixel has no data at all.
    assert np.isnan(by_place.loc[(2.0, 2.0), "population"])
    assert by_place.loc[(2.0, 2.0), "population_data_fraction"] == 0.0
    # The corner cell over the masked pixel is missing too, not zero.
    assert np.isnan(by_place.loc[(2.0, 0.0), "population"])
    # The corner cell over the real zero stays 0.
    assert by_place.loc[(0.0, 0.0), "population"] == 0.0
    assert by_place.loc[(0.0, 0.0), "population_data_complete"]


def test_no_data_anywhere_is_refused_by_default(tmp_path: Path) -> None:
    values = np.array([[NODATA, NODATA, 3.0], [NODATA, NODATA, 3.0]])
    path = write_raster(tmp_path / "empty.tif", values, west=0, north=2, size=1)
    regions = frame([box(0, 0, 2, 2)])
    with pytest.raises(pe.MissingPopulationDataError):
        pe.assign_population_by_cell(regions, path, grid=1.0)
    result = pe.assign_population_by_cell(
        regions, path, grid=1.0, allow_missing_population_data=True
    )
    assert result["population"].isna().all()


def test_reprojected_footprint(issue_raster: Path) -> None:
    regions = frame([box(0.5, 0.5, 2.5, 3.5)]).to_crs("EPSG:3857")
    with pytest.raises(pe.CrsMismatchError):
        pe.assign_population_by_cell(regions, issue_raster, grid=1.0)
    result = pe.assign_population_by_cell(
        regions, issue_raster, grid=1.0, allow_reprojection=True
    )
    direct = pe.assign_population(regions, issue_raster, allow_reprojection=True)
    assert_conserved(result, direct)
    assert result.attrs["population_assignment"]["reprojected"] is True


def test_overlaps_follow_assign_population(issue_raster: Path) -> None:
    regions = frame([box(0, 0, 2, 2), box(1, 1, 3, 3)])
    with pytest.raises(ValueError, match="overlapping"):
        pe.assign_population_by_cell(regions, issue_raster, grid=1.0)
    result = pe.assign_population_by_cell(
        regions, issue_raster, grid=1.0, allow_overlaps=True
    )
    direct = pe.assign_population(regions, issue_raster, allow_overlaps=True)
    assert_conserved(result, direct)


def test_mollweide_population_is_refused(tmp_path: Path) -> None:
    path = write_raster(
        tmp_path / "moll.tif",
        np.ones((4, 4)),
        west=0,
        north=4000,
        size=1000,
        crs="ESRI:54009",
    )
    with pytest.raises(ValueError, match="must use longitude and latitude"):
        pe.assign_population_by_cell(frame([box(0, 0, 1, 1)]), path, grid=0.25)


@pytest.mark.parametrize(
    "footprint",
    [
        xr.DataArray([[1.0]], dims=("y", "x")),
        xr.Dataset({"depth": (("y", "x"), [[1.0]])}),
        "flood.tif",
        Path("flood.tif"),
    ],
)
def test_grid_footprints_are_refused(footprint: object, issue_raster: Path) -> None:
    with pytest.raises(TypeError, match="already a grid"):
        assign_anything(footprint, issue_raster, grid=0.25)


def test_open_reader_footprint_is_refused(issue_raster: Path) -> None:
    with (
        rasterio.open(issue_raster) as reader,
        pytest.raises(TypeError, match="already a grid"),
    ):
        assign_anything(reader, issue_raster, grid=0.25)


def test_tables_are_refused(issue_raster: Path) -> None:
    with pytest.raises(TypeError, match="does not accept a plain table"):
        assign_anything(pd.DataFrame({"a": [1]}), issue_raster, grid=0.25)
    with pytest.raises(TypeError, match="not a table"):
        assign_anything(frame([box(1, 1, 2, 2)]), pd.DataFrame(), grid=0.25)
    with pytest.raises(TypeError, match="GeoDataFrame of polygons"):
        assign_anything(42, issue_raster, grid=0.25)


def test_bad_options_are_refused(issue_raster: Path) -> None:
    regions = frame([box(1, 1, 2, 2)])
    for size in (0, -0.25, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="grid must be a positive cell size"):
            pe.assign_population_by_cell(regions, issue_raster, grid=size)
    with pytest.raises(TypeError, match="allow_overlaps must be a boolean"):
        assign_anything(regions, issue_raster, allow_overlaps=1, grid=0.25)
    with pytest.raises(ValueError, match="antimeridian"):
        assign_anything(regions, issue_raster, antimeridian="wrap", grid=0.25)


def test_grid_is_required(issue_raster: Path) -> None:
    with pytest.raises(TypeError, match="grid"):
        assign_anything(frame([box(1, 1, 2, 2)]), issue_raster)


@pytest.mark.parametrize("grid", ["0.25", True, None, [0.25]])
def test_grid_must_be_a_number_or_data_array(issue_raster: Path, grid: object) -> None:
    with pytest.raises(TypeError, match=r"cell size in degrees.*DataArray"):
        assign_anything(frame([box(1, 1, 2, 2)]), issue_raster, grid=grid)


def test_whole_numbers_and_numpy_numbers_are_cell_sizes(issue_raster: Path) -> None:
    regions = frame([box(1, 1, 3, 3)])
    expected = pe.assign_population_by_cell(regions, issue_raster, grid=1.0)
    for size in (1, np.float32(1.0), np.int64(1)):
        result = assign_anything(regions, issue_raster, grid=size)
        pd.testing.assert_frame_equal(result, expected)


def test_cell_size_is_not_an_option(issue_raster: Path) -> None:
    with pytest.raises(TypeError, match="cell_size"):
        assign_anything(frame([box(1, 1, 2, 2)]), issue_raster, cell_size=0.25)


def test_lines_and_points_are_still_refused(issue_raster: Path) -> None:
    regions = frame([shapely.LineString([(0, 0), (1, 1)])])
    with pytest.raises(ValueError, match="only Polygon or MultiPolygon"):
        pe.assign_population_by_cell(regions, issue_raster, grid=0.25)


@st.composite
def footprint_on_raster(draw: st.DrawFn) -> tuple[float, float, list[Polygon]]:
    """Draw a raster origin, a cell size and a few polygons inside the raster."""
    shift = draw(st.sampled_from([0.0, WORLDPOP_SHIFT, PIXEL / 2]))
    cell_size = draw(st.sampled_from([0.25, 0.1, 1 / 30, 0.005]))
    shapes = []
    for _ in range(draw(st.integers(1, 3))):
        points = draw(
            st.lists(
                st.tuples(
                    st.floats(10.02, 10.38, allow_nan=False),
                    st.floats(10.02, 10.38, allow_nan=False),
                ),
                min_size=3,
                max_size=7,
            )
        )
        hull = shapely.MultiPoint(points).convex_hull
        if hull.area < 1e-6:
            hull = box(10.1, 10.1, 10.2, 10.2)
        if draw(st.booleans()):
            hole = shapely.Point(hull.centroid).buffer(0.01)
            if hull.contains(hole):
                hull = hull.difference(hole)
        shapes.append(hull)
    return shift, cell_size, shapes


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(footprint_on_raster())
def test_rows_add_up_to_assign_population(
    case: tuple[float, float, list[Polygon]],
) -> None:
    shift, cell_size, shapes = case
    rng = np.random.default_rng(len(shapes))
    values = rng.integers(0, 100, size=(48, 48)).astype("float64")
    values[rng.random((48, 48)) < 0.05] = NODATA
    with tempfile.TemporaryDirectory() as folder:
        path = write_raster(
            Path(folder) / "pop.tif",
            values,
            west=10 + shift,
            north=10.4 + shift,
            size=PIXEL,
        )
        regions = frame(shapes)
        options = {"allow_overlaps": True, "allow_missing_population_data": True}
        result = pe.assign_population_by_cell(regions, path, grid=cell_size, **options)
        direct = pe.assign_population(regions, path, **options)
    assert_conserved(result, direct)
    assert (result["population_data_fraction"].between(0.0, 1.0)).all()


@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    shift=st.sampled_from([0.0, WORLDPOP_SHIFT, PIXEL / 2]),
    cell_size=st.sampled_from([0.25, 0.1]),
    seeds=st.lists(
        st.tuples(st.floats(10.0, 10.4), st.floats(10.0, 10.4)),
        min_size=2,
        max_size=8,
        unique=True,
    ),
)
def test_tiles_add_up_to_the_grid(
    shift: float, cell_size: float, seeds: list[tuple[float, float]]
) -> None:
    rng = np.random.default_rng(len(seeds))
    values = rng.integers(0, 100, size=(48, 48)).astype("float64")
    west, north = 10 + shift, 10.4 + shift
    outline = box(west, north - 48 * PIXEL, west + 48 * PIXEL, north)
    cells = shapely.voronoi_polygons(shapely.MultiPoint(seeds), extend_to=outline)
    tiles = [
        tile
        for tile in (
            shapely.intersection(part, outline) for part in shapely.get_parts(cells)
        )
        if tile.area > 0 and tile.geom_type in {"Polygon", "MultiPolygon"}
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = write_raster(
            Path(folder) / "pop.tif", values, west=west, north=north, size=PIXEL
        )
        result = pe.assign_population_by_cell(
            frame(tiles), path, grid=cell_size, allow_overlaps=True
        )
        grid = pe.sum_population_to_grid(path, cell_size=cell_size)
    added = result.groupby(["longitude", "latitude"])["population"].sum()
    expected = grid.set_index(["longitude", "latitude"])["population"].dropna()
    assert set(added.index) == set(expected.index)
    # exactextract stores each pixel's covered share with about seven
    # significant digits, so a pixel shared by several tiles can add up to
    # its whole value give or take about one ten-millionth.
    np.testing.assert_allclose(
        added.reindex(expected.index).to_numpy(),
        expected.to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_module_reexports_the_function() -> None:
    assert pe.assign_population_by_cell is by_cell.assign_population_by_cell


def test_a_footprint_in_a_pixel_sliver_keeps_that_cell(tmp_path: Path) -> None:
    # The pixel reaches 9e-6 of its width past the cell edge at 1.5. This
    # footprint lies wholly in that sliver, so its people belong to the cell
    # east of the edge, labeled 2, not to the cell it does not touch.
    path = write_raster(
        tmp_path / "one.tif", np.array([[100.0]]), west=0.500009, north=0.5, size=1
    )
    sliver = frame([box(1.5, -0.5, 1.500009, 0.5)])
    result = pe.assign_population_by_cell(sliver, path, grid=1.0)
    assert result["longitude"].tolist() == [2.0]
    assert_conserved(result, pe.assign_population(sliver, path))


def test_pieces_that_do_not_add_up_raise() -> None:
    pieces = _Pieces._tidy(
        np.array([0]), np.array([0]), np.array([0]), np.array([box(0, 0, 1, 1)])
    )
    with pytest.raises(RuntimeError, match="do not add up"):
        pieces.check_area(np.array([2.0]), 1.0)


def test_edges_mark_gaps_and_join_near_edges() -> None:
    # Two stretches meet give or take rounding, and a third leaves a gap.
    edges = _Edges.build(
        np.array([0.0, 1.0 + 1e-12, 3.0]),
        np.array([1.0, 2.0, 4.0]),
        np.array([0, 1, 2]),
        start=-1.0,
        stop=3.5,
    )
    assert edges.edges.tolist() == [0.0, 1.0 + 1e-12, 2.0, 3.0, 3.5]
    assert edges.cell.tolist() == [0, 1, -1, 2]


def test_grid_outline_joins_touching_columns_and_keeps_gaps() -> None:
    # A whole world of 15-arcsecond columns is one rectangle, not 86,400.
    edges = np.arange(86401) / 240 - 180.0
    rows = np.array([10.0, 0.0])
    grid = by_cell.CellGrid(
        x_name="longitude",
        y_name="latitude",
        x_labels=edges[:-1] + 1 / 480,
        y_labels=np.array([5.0]),
        x_low=edges[:-1],
        x_high=edges[1:],
        x_cell=np.arange(86400),
        y_low=rows[1:],
        y_high=rows[:-1],
        details={},
    )
    outline = grid.outline()
    assert outline.geom_type == "Polygon"
    assert outline.bounds == pytest.approx((-180.0, 0.0, 180.0, 10.0))
    # Two stretches with a real gap between them stay apart.
    apart = by_cell.CellGrid(
        x_name="longitude",
        y_name="latitude",
        x_labels=np.array([0.5, 1.5, 5.5]),
        y_labels=np.array([5.0]),
        x_low=np.array([0.0, 1.0, 5.0]),
        x_high=np.array([1.0, 2.0, 6.0]),
        x_cell=np.arange(3),
        y_low=rows[1:],
        y_high=rows[:-1],
        details={},
    )
    assert apart.outline().area == pytest.approx(30.0)
    assert apart.outline().geom_type == "MultiPolygon"


def test_repeated_footprint_labels_are_refused(issue_raster: Path) -> None:
    # Two regions labeled 0 could not be told apart in the result, and joining
    # their details back would count each row twice.
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)], index=[0, 0], crs="EPSG:4326"
    )
    with pytest.raises(ValueError, match="reset_index"):
        pe.assign_population_by_cell(regions, issue_raster, grid=1.0)
