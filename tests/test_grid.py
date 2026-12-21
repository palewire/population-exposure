"""Tests for adding up a population raster onto a regular grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import from_origin

import population_exposure
from population_exposure import grid_sum, sum_population_to_grid
from population_exposure.grid_sum import GridOptions, LongitudeRange

if TYPE_CHECKING:
    from pathlib import Path

NODATA = -1


def join_people(squares: pd.DataFrame, people: pd.DataFrame) -> pd.DataFrame:
    """Add the grid's people to a table of squares, the way the docs show.

    Args:
        squares: Table with ``longitude`` and ``latitude`` columns.
        people: Output of ``sum_population_to_grid``.

    Returns:
        The squares in their original order with the grid's columns added and a
        ``_merge`` column that says which rows found a match.
    """
    return squares.merge(
        people,
        on=["longitude", "latitude"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )


def write_world(path: Path, values: np.ndarray) -> Path:
    """Write a whole-world GeoTIFF whose cells are all the same size."""
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-180, 90, 360 / width, 180 / height),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("int32"), 1)
    return path


@pytest.fixture
def one_degree(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """A world raster of one-degree cells with known whole-number values."""
    values = np.random.default_rng(74).integers(0, 100, size=(180, 360))
    return write_world(tmp_path / "world.tif", values), values


def cell(frame, lon: float, lat: float):
    """Pick the one row of the grid centered on a place."""
    rows = frame[(frame.longitude == lon) & (frame.latitude == lat)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_is_public() -> None:
    """The function and its label choices are exported from the package."""
    assert "sum_population_to_grid" in population_exposure.__all__
    assert "LongitudeRange" in population_exposure.__all__


def test_seam_cell_gets_both_ends(one_degree) -> None:
    """The cell centered on -180 holds the west edge and the east edge."""
    path, values = one_degree
    frame = sum_population_to_grid(path, cell_size=2.0)
    expected = values[89:91, 0].sum() + values[89:91, 359].sum()
    assert cell(frame, -180.0, 0.0).population == expected
    assert frame.longitude.min() == -180.0
    assert frame.longitude.max() == 178.0
    assert len(frame) == 180 * 91
    assert frame.population.sum() == values.sum()


def test_polar_cells_are_cut_off_at_the_pole(one_degree) -> None:
    """Cells centered on the poles hold only the half cell inside the raster."""
    path, values = one_degree
    frame = sum_population_to_grid(path, cell_size=2.0)
    assert cell(frame, 0.0, 90.0).population == values[0, 179:181].sum()
    assert frame.latitude.iloc[0] == 90.0
    assert frame.latitude.iloc[-1] == -90.0


def test_no_data_cells_are_nan_and_real_zeros_stay_zero(tmp_path: Path) -> None:
    """A cell with no data at all is NaN, a partial cell keeps its sum, zero is zero."""
    values = np.full((12, 24), 10)
    values[3:5, 9:11] = NODATA  # all of the 30 degree cell centered on -30, 30
    values[7, 13] = NODATA  # one of four raster cells in the cell on 30, -30
    values[1:3, 1:3] = 0  # real zeros: all of the cell centered on -150, 60
    path = write_world(tmp_path / "gappy.tif", values)
    frame = sum_population_to_grid(path, cell_size=30.0)
    empty = cell(frame, -30.0, 30.0)
    assert np.isnan(empty.population)
    assert empty.population_data_fraction == 0.0
    assert not empty.population_data_complete
    partial = cell(frame, 30.0, -30.0)
    assert partial.population == 10 * 3
    assert partial.population_data_fraction == pytest.approx(3 / 4)
    assert not partial.population_data_complete
    zero = cell(frame, -150.0, 60.0)
    assert zero.population == 0.0
    assert zero.population_data_fraction == 1.0
    assert zero.population_data_complete


def test_fill_value_is_gone(one_degree) -> None:
    """Filling zeros merged "nobody lives here" with "we don't know"."""
    path, _ = one_degree
    with pytest.raises(TypeError, match="fill_value"):
        sum_population_to_grid(path, fill_value=0.0)
    assert not hasattr(GridOptions(cell_size=1.0), "fill_value")


def write_patch(
    path: Path,
    values: np.ndarray,
    *,
    west: float,
    north: float,
    pixel: float,
) -> Path:
    """Write a GeoTIFF that covers only part of the globe."""
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(west, north, pixel, pixel),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("int32"), 1)
    return path


def test_a_partial_raster_still_gives_the_whole_globe(tmp_path: Path) -> None:
    """Rows and columns the raster does not reach are NaN with a fraction of 0."""
    values = np.random.default_rng(1).integers(1, 100, size=(20, 20))
    path = write_patch(tmp_path / "patch.tif", values, west=10.0, north=50.0, pixel=1.0)
    frame = sum_population_to_grid(path, cell_size=2.0)

    assert len(frame) == 180 * 91
    assert frame.latitude.max() == 90.0
    assert frame.latitude.min() == -90.0
    assert frame.longitude.min() == -180.0
    assert frame.longitude.max() == 178.0
    assert frame.population.sum() == values.sum()
    outside = frame[
        (frame.longitude < 8)
        | (frame.longitude > 32)
        | (frame.latitude < 28)
        | (frame.latitude > 52)
    ]
    assert outside.population.isna().all()
    assert (outside.population_data_fraction == 0.0).all()
    assert not outside.population_data_complete.any()
    inside = cell(frame, 16.0, 44.0)  # covers 15 to 17 east, 43 to 45 north
    assert inside.population == values[5:7, 5:7].sum()
    assert inside.population_data_complete


def test_a_cell_at_the_edge_of_the_raster_is_not_complete(tmp_path: Path) -> None:
    """Area the raster does not reach counts as missing for a cell on its edge."""
    values = np.full((10, 10), 7)
    path = write_patch(tmp_path / "patch.tif", values, west=0.0, north=10.0, pixel=1.0)
    frame = sum_population_to_grid(path, cell_size=4.0)
    edge = cell(frame, 8.0, 8.0)  # covers 6 to 10 by 6 to 10, all on the raster
    assert edge.population_data_complete
    sticking_out = cell(frame, 12.0, 8.0)  # covers 10 to 14: not reached at all
    assert np.isnan(sticking_out.population)
    half = cell(frame, 0.0, 8.0)  # covers -2 to 2: half on the raster
    assert half.population == 7 * 2 * 4
    assert half.population_data_fraction == pytest.approx(0.5)
    assert not half.population_data_complete


def test_cells_off_by_a_hair_from_the_pixels_are_still_complete(tmp_path: Path) -> None:
    """A raster nudged by a tiny share of a pixel, as WorldPop is, reports whole cells complete."""
    values = np.full((40, 40), 3)
    nudge = 2e-4  # about two ten-thousandths of a one-degree pixel
    path = write_patch(
        tmp_path / "nudged.tif",
        values,
        west=-20.0 + nudge,
        north=20.0 + nudge,
        pixel=1.0,
    )
    frame = sum_population_to_grid(path, cell_size=4.0)
    middle = frame[frame.longitude.between(-12, 12) & frame.latitude.between(-12, 12)]
    assert len(middle) == 7 * 7
    assert middle.population_data_complete.all()
    assert (middle.population_data_fraction == 1.0).all()


def test_the_grid_records_its_source_and_its_layout(one_degree) -> None:
    """The attrs say where the people came from and how the grid was built."""
    path, _ = one_degree
    frame = sum_population_to_grid(
        path, cell_size=5.0, longitude_range="starts_at_zero"
    )
    assert frame.attrs["population_grid"] == {
        "cell_size": 5.0,
        "longitude_range": "starts_at_zero",
    }
    assert "population_source" in frame.attrs
    assert frame.attrs["population_source"]["source_id"] == "custom"
    assert list(frame.columns) == [
        "longitude",
        "latitude",
        "population",
        "population_data_fraction",
        "population_data_complete",
    ]


def test_chunk_size_does_not_change_the_answer(one_degree) -> None:
    """Handling more or fewer rows at a time gives the same grid."""
    path, _ = one_degree
    one = sum_population_to_grid(path, cell_size=5.0, rows_per_chunk=1)
    many = sum_population_to_grid(path, cell_size=5.0, rows_per_chunk=1000)
    assert one.equals(many)


def test_bad_choices_are_refused(one_degree) -> None:
    """Choices that make no sense raise a plain error."""
    path, _ = one_degree
    with pytest.raises(ValueError, match="cell_size"):
        sum_population_to_grid(path, cell_size=0)
    with pytest.raises(ValueError, match="rows_per_chunk"):
        sum_population_to_grid(path, rows_per_chunk=0)


def test_projected_raster_is_refused(tmp_path: Path) -> None:
    """A raster measured in meters cannot be added up onto degree cells."""
    path = tmp_path / "meters.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="int32",
        crs="EPSG:3857",
        transform=from_origin(0, 2000, 1000, 1000),
    ) as dataset:
        dataset.write(np.ones((2, 2), dtype="int32"), 1)
    with pytest.raises(ValueError, match="longitude and latitude"):
        sum_population_to_grid(path)


def test_raster_with_a_non_greenwich_prime_meridian_is_refused(tmp_path: Path) -> None:
    """A degree-based raster with a Paris meridian cannot use Greenwich labels."""
    path = tmp_path / "paris.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=1,
        dtype="int32",
        crs="+proj=longlat +ellps=WGS84 +pm=paris",
        transform=from_origin(0, 1, 1, 1),
    ) as dataset:
        dataset.write(np.ones((1, 1), dtype="int32"), 1)
    with pytest.raises(ValueError, match="Greenwich as its prime meridian"):
        sum_population_to_grid(path)


@pytest.mark.parametrize("cell_size", [0.01, 1e-6, 5e-324])
def test_oversized_grids_are_refused_before_opening_the_raster(
    tmp_path: Path, cell_size: float
) -> None:
    """Even the smallest positive float gives a clear memory error."""
    with pytest.raises(ValueError, match=r"1 GiB memory budget.*Increase cell_size"):
        sum_population_to_grid(tmp_path / "missing.tif", cell_size=cell_size)


def test_oversized_chunks_are_refused_before_opening_the_raster(tmp_path: Path) -> None:
    """Keeping all quarter-degree coverage geometries at once is too large."""
    with pytest.raises(ValueError, match=r"1 GiB memory budget.*reduce rows_per_chunk"):
        sum_population_to_grid(tmp_path / "missing.tif", rows_per_chunk=10_000)


def test_options_have_defaults() -> None:
    """The options model fills in the defaults."""
    options = GridOptions(cell_size=0.25)
    assert options.longitude_range is LongitudeRange.STARTS_AT_MINUS_180


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 1000),
    resolution=st.sampled_from([10.0, 15.0, 30.0]),
    cell_size=st.sampled_from([5.0, 7.5, 12.0, 20.0, 45.0]),
    longitude_range=st.sampled_from(list(LongitudeRange)),
    gaps=st.booleans(),
    rows=st.integers(1, 5),
)
def test_grid_keeps_every_person(
    tmp_path_factory, seed, resolution, cell_size, longitude_range, gaps, rows
) -> None:
    """Totals match, nothing is negative, and the cell count is right."""
    rng = np.random.default_rng(seed)
    shape = (round(180 / resolution), round(360 / resolution))
    values = rng.integers(0, 1000, size=shape)
    if gaps:
        values[rng.random(shape) < 0.3] = NODATA
        values[0, 0] = 5
    path = write_world(tmp_path_factory.mktemp("world") / "world.tif", values)
    frame = sum_population_to_grid(
        path,
        cell_size=cell_size,
        longitude_range=longitude_range,
        rows_per_chunk=rows,
    )
    assert frame.population.sum() == pytest.approx(values[values != NODATA].sum())
    assert (frame.population.dropna() >= 0).all()
    assert frame.population_data_fraction.between(0, 1).all()

    steps = np.arange(-1000, 1000)
    centers = steps * cell_size
    for low, high, found in (
        (-180, 180, frame.longitude.nunique()),
        (-90, 90, frame.latitude.nunique()),
    ):
        inside = (centers + cell_size / 2 > low + 1e-9) & (
            centers - cell_size / 2 < high - 1e-9
        )
        expected = inside.sum()
        if low == -180:
            expected -= 1  # the date line is one column, not two
        assert found == expected
    assert len(frame) == frame.longitude.nunique() * frame.latitude.nunique()


def test_raster_in_grads_is_refused(tmp_path: Path) -> None:
    """A geographic raster that is not in degrees would give wrong cell sizes."""
    path = tmp_path / "grads.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="int32",
        crs="EPSG:4807",
        transform=from_origin(-200, 100, 200, 100),
    ) as dataset:
        dataset.write(np.ones((2, 2), dtype="int32"), 1)
    with pytest.raises(ValueError, match="in degrees"):
        sum_population_to_grid(path)


def test_seam_wraps_even_when_cell_edges_are_off_by_rounding(one_degree) -> None:
    """Centers at plus and minus 180 that differ by rounding noise still combine."""
    path, values = one_degree
    frame = sum_population_to_grid(path, cell_size=180 / 39)
    assert frame.longitude.max() < 179.0
    assert frame.population.sum() == pytest.approx(values.sum(), rel=1e-6)


def test_a_tilted_raster_is_refused(tmp_path: Path) -> None:
    """A rotated raster cannot be laid out on a north-up grid."""
    path = tmp_path / "tilted.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=6,
        width=6,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=Affine.rotation(30) * Affine.scale(1, -1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(np.ones((6, 6), dtype="int32"), 1)
    with pytest.raises(ValueError, match="tilted"):
        sum_population_to_grid(path, cell_size=4.0)


def test_a_raster_with_a_scale_is_refused(tmp_path: Path) -> None:
    """Stored values with a scale would be read differently by the two steps."""
    path = tmp_path / "scaled.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-180, 90, 180, 90),
        nodata=NODATA,
    ) as dataset:
        dataset.write(np.full((2, 2), 10, dtype="int32"), 1)
        dataset.scales = (2.0,)
    with pytest.raises(ValueError, match="scale or offset"):
        sum_population_to_grid(path, cell_size=90.0)


def test_the_seam_cell_is_extracted_as_two_narrow_pieces(
    one_degree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No shape given to the extraction spans the world, so no pixels between
    the two ends of the seam are read."""
    path, _ = one_degree
    seen: list[float] = []
    real = grid_sum.exact_extract

    def spy(raster, targets, *args, **kwargs):
        seen.extend(
            bounds[2] - bounds[0] for bounds in targets.geometry.bounds.to_numpy()
        )
        return real(raster, targets, *args, **kwargs)

    monkeypatch.setattr(grid_sum, "exact_extract", spy)
    frame = sum_population_to_grid(path, cell_size=2.0)

    assert max(seen) <= 2.0
    assert cell(frame, -180.0, 0.0).population > 0


STYLES = {
    LongitudeRange.STARTS_AT_MINUS_180: np.arange(-180.0, 180.0, 2.0),
    LongitudeRange.ENDS_AT_180: np.arange(-178.0, 182.0, 2.0),
    LongitudeRange.STARTS_AT_ZERO: np.arange(0.0, 360.0, 2.0),
}


@pytest.mark.parametrize("longitude_range", list(STYLES))
def test_each_choice_names_the_columns_with_its_own_numbers(
    one_degree, longitude_range: LongitudeRange
) -> None:
    """The same 180 columns get different numbers, and no person moves."""
    path, values = one_degree
    frame = sum_population_to_grid(path, cell_size=2.0, longitude_range=longitude_range)

    assert sorted(frame.longitude.unique()) == STYLES[longitude_range].tolist()
    assert len(frame) == 180 * 91
    assert frame.population.sum() == values.sum()
    # Rows run north to south, and within a row from the smallest longitude.
    assert frame.latitude.is_monotonic_decreasing
    assert (
        frame.groupby("latitude", sort=False)
        .longitude.apply(lambda row: row.is_monotonic_increasing)
        .all()
    )


def test_the_date_line_column_is_named_minus_180_or_180(one_degree) -> None:
    """The date line holds both edges of the raster, whatever it is called."""
    path, values = one_degree
    both_edges = values[89:91, 0].sum() + values[89:91, 359].sum()
    called = {
        LongitudeRange.STARTS_AT_MINUS_180: -180.0,
        LongitudeRange.ENDS_AT_180: 180.0,
        LongitudeRange.STARTS_AT_ZERO: 180.0,
    }
    for longitude_range, name in called.items():
        frame = sum_population_to_grid(
            path, cell_size=2.0, longitude_range=longitude_range
        )
        assert cell(frame, name, 0.0).population == both_edges
        assert (frame.longitude == name).sum() == 91


def test_new_york_is_minus_74_or_286(one_degree) -> None:
    """A place west of Greenwich is negative, or counted round from 0 to 360."""
    path, _ = one_degree
    first = sum_population_to_grid(path, cell_size=2.0)
    ends = sum_population_to_grid(
        path, cell_size=2.0, longitude_range=LongitudeRange.ENDS_AT_180
    )
    zero = sum_population_to_grid(path, cell_size=2.0, longitude_range="starts_at_zero")

    people = cell(first, -74.0, 40.0).population
    assert cell(ends, -74.0, 40.0).population == people
    assert cell(zero, 286.0, 40.0).population == people
    assert cell(first, 0.0, 0.0).population == cell(zero, 0.0, 0.0).population


@pytest.mark.parametrize("longitude_range", list(STYLES))
def test_each_choice_joins_to_a_table_in_the_same_style(
    one_degree, longitude_range: LongitudeRange
) -> None:
    """Every square of a climate-style table finds its people, and none are lost."""
    path, values = one_degree
    people = sum_population_to_grid(
        path, cell_size=2.0, longitude_range=longitude_range
    )
    squares = pd.DataFrame(
        [
            (lat, lon)
            for lat in np.arange(-90.0, 91.0, 2.0)
            for lon in STYLES[longitude_range]
        ],
        columns=["latitude", "longitude"],
    )
    squares["temperature"] = 20.0

    joined = join_people(squares, people)

    assert len(joined) == len(squares)
    assert (joined["_merge"] == "both").all()
    assert joined.population.sum() == values.sum()


def test_a_table_in_another_style_finds_no_matches(one_degree) -> None:
    """Merging 0 to 360 squares with a grid named from -180 leaves rows unmatched."""
    path, _ = one_degree
    people = sum_population_to_grid(path, cell_size=2.0)
    squares = pd.DataFrame(
        [
            (lat, lon)
            for lat in np.arange(-90.0, 91.0, 2.0)
            for lon in STYLES[LongitudeRange.STARTS_AT_ZERO]
        ],
        columns=["latitude", "longitude"],
    )

    joined = join_people(squares, people)

    assert (joined["_merge"] == "left_only").any()


def test_a_region_is_named_the_same_way_as_the_world(tmp_path: Path) -> None:
    """A raster that is only part of the world gets the same renumbering."""
    path = tmp_path / "east_coast.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-80, 40, 1, 1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(np.arange(100, dtype="int32").reshape(10, 10), 1)

    plain = sum_population_to_grid(path, cell_size=2.0)
    zero = sum_population_to_grid(path, cell_size=2.0, longitude_range="starts_at_zero")

    # Both cover the whole globe. Only the numbers on the columns differ.
    assert len(plain) == len(zero) == 180 * 91
    assert plain.longitude.min() == -180.0
    assert zero.longitude.min() == 0.0
    assert zero.longitude.max() == 358.0
    has_people = plain.population.notna()
    named_plain = plain.loc[has_people, "longitude"]
    named_zero = zero.loc[zero.population.notna(), "longitude"]
    assert sorted(named_zero) == sorted(named_plain % 360)
    assert named_plain.min() == -80.0
    assert named_zero.min() == 280.0
    assert zero.population.sum() == plain.population.sum()


def test_numbers_right_next_to_the_ends_are_not_moved_if_they_fit() -> None:
    """A longitude just inside the range is its own name, however close to the end."""
    near_top = np.array([179.9999995])
    near_bottom = np.array([-179.9999995])

    assert LongitudeRange.STARTS_AT_MINUS_180.renumber(near_top).tolist() == [
        179.9999995
    ]
    assert LongitudeRange.ENDS_AT_180.renumber(near_bottom).tolist() == [-179.9999995]
    assert LongitudeRange.STARTS_AT_ZERO.renumber(np.array([359.9999995])).tolist() == [
        359.9999995
    ]


def test_rounding_noise_past_an_end_goes_to_the_end_the_range_includes() -> None:
    """A date line column off by a hair is still named for the date line."""
    noisy = np.array([-180.00000000000003, 180.00000000000003])

    assert LongitudeRange.STARTS_AT_MINUS_180.renumber(noisy).tolist() == [
        -180.0,
        -180.0,
    ]
    assert LongitudeRange.ENDS_AT_180.renumber(noisy).tolist() == [180.0, 180.0]
    assert LongitudeRange.STARTS_AT_ZERO.renumber(
        np.array([-2e-14, 360.0])
    ).tolist() == [
        0.0,
        0.0,
    ]


def test_renumbering_leaves_numbers_already_in_range_exactly_alone() -> None:
    """A longitude that already fits is not nudged by rounding."""
    inside = np.array([-74.1, 0.0, 33.3])

    assert (
        LongitudeRange.STARTS_AT_MINUS_180.renumber(inside).tolist() == inside.tolist()
    )
    assert LongitudeRange.ENDS_AT_180.renumber(inside).tolist() == inside.tolist()
    assert LongitudeRange.STARTS_AT_ZERO.renumber(np.array([0.0, 33.3])).tolist() == [
        0.0,
        33.3,
    ]


def test_bad_range_choices_are_refused(one_degree) -> None:
    """A choice that does not exist stops with a message that lists the real ones."""
    path, _ = one_degree
    with pytest.raises(ValueError, match="starts_at_zero"):
        sum_population_to_grid(path, longitude_range="0 to 360")


@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
@pytest.mark.parametrize("west", [-180.0, -179.5, 0.0, 0.5, 90.25])
def test_a_raster_that_runs_once_round_from_anywhere_has_no_repeated_names(
    tmp_path: Path, longitude_range: LongitudeRange, west: float
) -> None:
    """The first and last columns are one column, so no two cells share a name."""
    values = np.random.default_rng(360).integers(0, 100, size=(180, 360))
    path = tmp_path / "once_round.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=180,
        width=360,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(west, 90, 1, 1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("int32"), 1)

    frame = sum_population_to_grid(path, cell_size=2.0, longitude_range=longitude_range)

    assert not frame.duplicated(["longitude", "latitude"]).any()
    assert frame.longitude.nunique() == 180
    assert len(frame) == 180 * 91
    assert frame.population.sum() == pytest.approx(values.sum())


def test_the_greenwich_column_of_a_0_to_360_raster_holds_both_edges(
    tmp_path: Path,
) -> None:
    """With exact whole cells, the two ends of the raster add up in one column."""
    values = np.random.default_rng(361).integers(0, 100, size=(180, 360))
    path = tmp_path / "zero_to_360.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=180,
        width=360,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(0, 90, 1, 1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("int32"), 1)

    frame = sum_population_to_grid(path, cell_size=2.0)

    greenwich = values[89:91, 0].sum() + values[89:91, 359].sum()
    assert cell(frame, 0.0, 0.0).population == greenwich


@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
def test_a_raster_a_little_short_of_a_full_turn_still_has_no_repeated_names(
    tmp_path: Path, longitude_range: LongitudeRange
) -> None:
    """Half a degree short, the two end columns are still one column of cells."""
    values = np.random.default_rng(362).integers(0, 100, size=(360, 719))
    path = tmp_path / "almost_round.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=360,
        width=719,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-179.5, 90, 0.5, 0.5),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("int32"), 1)

    frame = sum_population_to_grid(path, cell_size=2.0, longitude_range=longitude_range)

    assert not frame.duplicated(["longitude", "latitude"]).any()
    assert len(frame) == 180 * 91
    assert frame.population.sum() == values.sum()
    # The date line column holds the two pieces the raster has of it.
    # West: one 0.5 degree column (-179.5 to -179). East: two (179 to 180).
    pieces = values[178:182, 0:1].sum() + values[178:182, 717:719].sum()
    name = -180.0 if longitude_range is LongitudeRange.STARTS_AT_MINUS_180 else 180.0
    assert cell(frame, name, 0.0).population == pieces


@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
def test_every_renumbered_number_fits_the_range_even_many_turns_away(
    longitude_range: LongitudeRange,
) -> None:
    """However far from the range a longitude starts, it ends up inside it."""
    far = np.array([-7200.1, -540.0, -360.0, 360.0, 540.0, 720.25, 1e6 + 0.3, 3.6e9])

    assert longitude_range.fits(longitude_range.renumber(far)).all()


@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
def test_a_cell_size_that_is_not_exact_still_joins_to_a_table_of_the_same_range(
    tmp_path: Path, longitude_range: LongitudeRange
) -> None:
    """With 0.1 degree cells, every column is a whole number of cells times 0.1."""
    path = tmp_path / "small.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-75, 41, 1, 1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(np.array([[10, 20], [30, 40]], dtype="int32"), 1)

    people = sum_population_to_grid(
        path, cell_size=0.1, longitude_range=longitude_range
    )

    # A table of climate squares, built the usual way: whole cells times 0.1.
    # The raster covers 75 to 73 degrees west and 39 to 41 north.
    first = 2850 if longitude_range is LongitudeRange.STARTS_AT_ZERO else -750
    squares = pd.DataFrame(
        [
            (lat * 0.1, lon * 0.1)
            for lat in range(390, 411)
            for lon in range(first, first + 21)
        ],
        columns=["latitude", "longitude"],
    )

    joined = join_people(squares, people)

    assert len(joined) == len(squares) == 21 * 21
    assert (joined["_merge"] == "both").all()
    assert joined.population.sum() == pytest.approx(10 + 20 + 30 + 40)


def test_every_column_is_a_whole_number_of_cells_times_the_cell_size(
    tmp_path: Path,
) -> None:
    """The exact numbers, not just close ones, so exact joins always match."""
    path = tmp_path / "small.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-75, 41, 1, 1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(np.array([[10, 20], [30, 40]], dtype="int32"), 1)

    frame = sum_population_to_grid(
        path, cell_size=0.1, longitude_range=LongitudeRange.STARTS_AT_ZERO
    )

    cells = np.rint(frame.longitude / 0.1)
    assert (frame.longitude == cells * 0.1).all()
    assert 2859 * 0.1 in frame.longitude.to_numpy()


@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
def test_a_cell_size_that_does_not_divide_a_full_turn_has_no_repeated_names(
    one_degree, longitude_range: LongitudeRange
) -> None:
    """360 is not a whole number of 7 degree cells, so no column is snapped."""
    path, values = one_degree

    frame = sum_population_to_grid(path, cell_size=7.0, longitude_range=longitude_range)

    assert not frame.duplicated(["longitude", "latitude"]).any()
    assert frame.population.sum() == values.sum()
    assert longitude_range.fits(frame.longitude.to_numpy()).all()


@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
@pytest.mark.parametrize(
    ("west", "north", "expected_longitude", "expected_latitude"),
    [
        (-180, 1, -179.25, 0.0),
        (179, 1, 179.25, 0.0),
        (0, 90, 0.0, 88.75),
        (0, -89, 0.0, -88.75),
    ],
    ids=["west-date-line", "east-date-line", "north-pole", "south-pole"],
)
def test_seven_degree_edge_labels_stay_in_the_clipped_cells(
    tmp_path: Path,
    longitude_range: LongitudeRange,
    west: int,
    north: int,
    expected_longitude: float,
    expected_latitude: float,
) -> None:
    """Give the populated clipped cell a valid label in each longitude range."""
    path = tmp_path / "edge.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(west, north, 1, 1),
    ) as dataset:
        dataset.write(np.array([[100]], dtype="int32"), 1)

    frame = sum_population_to_grid(path, cell_size=7.0, longitude_range=longitude_range)
    populated = frame.loc[frame.population.notna()]
    if expected_longitude < 0 and longitude_range is LongitudeRange.STARTS_AT_ZERO:
        expected_longitude += 360
    assert populated.longitude.tolist() == [expected_longitude]
    assert populated.latitude.tolist() == [expected_latitude]
    assert populated.population.tolist() == [100.0]


@pytest.mark.parametrize("cell_size", [0.25, 7.0])
@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
def test_longitude_storage_does_not_move_the_grid(
    tmp_path: Path, cell_size: float, longitude_range: LongitudeRange
) -> None:
    """A shifted raster lands in the same physical cells, including by the seam."""
    reference = None
    for turn in (0, -1, 1):
        path = tmp_path / f"turn_{turn}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=1,
            width=182,
            count=1,
            dtype="int32",
            crs="EPSG:4326",
            transform=from_origin(-1 + 360 * turn, 1, 1, 1),
            nodata=NODATA,
        ) as dataset:
            values = np.full((1, 182), NODATA, dtype="int32")
            values[0, [1, 180, 181]] = [100, 20, 30]
            dataset.write(values, 1)
        frame = sum_population_to_grid(
            path, cell_size=cell_size, longitude_range=longitude_range
        )
        assert frame.population.sum() == 150
        if cell_size == 7.0:
            assert cell(frame, 0.0, 0.0).population == 100
        if reference is None:
            reference = frame
        else:
            pd.testing.assert_frame_equal(frame, reference)


@pytest.mark.parametrize("west", [179.0 - 1e-8, 179.0, 179.0 + 1e-8])
def test_whole_turn_with_rounding_at_a_cell_edge(tmp_path: Path, west: float) -> None:
    """A tiny world-raster overhang is counted once in any longitude encoding."""
    width = 360
    values = np.ones((1, width), dtype="int32")
    values[0, [0, -1]] = [15, 100]
    reference = None
    for turn in (0, -1, 1):
        path = tmp_path / f"world_{turn}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=1,
            width=width,
            count=1,
            dtype="int32",
            crs="EPSG:4326",
            transform=from_origin(west + 360 * turn, 1, 1 + 1e-9, 1),
        ) as dataset:
            dataset.write(values, 1)
        frame = sum_population_to_grid(path, cell_size=2.0)
        assert frame.population.sum() == pytest.approx(values.sum(), abs=1e-5)
        if reference is None:
            reference = frame
        else:
            pd.testing.assert_frame_equal(frame, reference, atol=1e-9, rtol=1e-9)


def test_raster_with_more_than_a_full_turn_is_refused(tmp_path: Path) -> None:
    """A raster with repeated longitude cannot be treated as a single world."""
    path = write_world(tmp_path / "too_wide.tif", np.ones((1, 2), dtype="int32"))
    with rasterio.open(path, "r+") as raster:
        raster.transform = from_origin(-180, 90, 181, 180)
    with pytest.raises(ValueError, match="spans more than 360 degrees"):
        sum_population_to_grid(path, cell_size=7.0)


def test_longitude_options_relabel_the_same_seven_degree_cells(one_degree) -> None:
    """A non-dividing step leaves the physical seam fixed across label choices."""
    path, _ = one_degree
    reference = sum_population_to_grid(path, cell_size=7.0)
    for style in (LongitudeRange.STARTS_AT_ZERO, LongitudeRange.ENDS_AT_180):
        frame = sum_population_to_grid(path, cell_size=7.0, longitude_range=style)
        pd.testing.assert_frame_equal(frame, style.apply(reference, 7.0))


QUARTER_DEGREE_STARTS = {
    LongitudeRange.STARTS_AT_MINUS_180: -180.0,
    LongitudeRange.ENDS_AT_180: -179.75,
    LongitudeRange.STARTS_AT_ZERO: 0.0,
}


@pytest.mark.parametrize("builder", ["arange", "linspace"])
@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
def test_quarter_degree_cells_join_to_a_climate_table_in_each_range(
    tmp_path: Path, longitude_range: LongitudeRange, builder: str
) -> None:
    """Quarter-degree columns across the date line join exactly, however they were built."""
    values = np.random.default_rng(5).integers(0, 50, size=(8, 40))
    path = tmp_path / "strip.tif"
    # A strip 10 degrees wide that runs from 175 east across the date line.
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=8,
        width=40,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(175, 41, 0.25, 0.25),
        nodata=NODATA,
    ) as dataset:
        dataset.write(values.astype("int32"), 1)
    people = sum_population_to_grid(
        path, cell_size=0.25, longitude_range=longitude_range
    )

    # A whole-world axis of 1,440 columns, built the way each tool builds it.
    first = QUARTER_DEGREE_STARTS[longitude_range]
    if builder == "arange":
        axis = np.arange(first, first + 360.0, 0.25)
    else:
        axis = np.linspace(first, first + 359.75, 1440)
    # Keep the columns the strip covers: 175 east through the date line to 175 west.
    # Every range puts the date line at 180 except the one that starts at -180.
    east = np.arange(175.0, 185.25, 0.25)
    wanted = LongitudeRange(longitude_range).renumber(east)
    numbered = axis[np.isin(np.rint(axis * 4), np.rint(wanted * 4))]
    assert len(numbered) == len(east)
    latitudes = np.arange(41.0, 38.75, -0.25)
    squares = pd.DataFrame(
        {
            "latitude": np.repeat(latitudes, len(numbered)),
            "longitude": np.tile(numbered, len(latitudes)),
        }
    )

    joined = join_people(squares, people)

    assert len(joined) == len(squares)
    assert (joined["_merge"] == "both").all()
    assert joined.population.sum() == values.sum()


@pytest.mark.parametrize("longitude_range", list(LongitudeRange))
def test_a_table_saved_as_32_bit_numbers_finds_no_matches_and_the_docs_fix_works(
    tmp_path: Path, longitude_range: LongitudeRange
) -> None:
    """At 0.1 degrees, 32-bit longitudes leave rows unmatched, and the documented rounding fixes it."""
    path = tmp_path / "small.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-75, 41, 1, 1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(np.array([[10, 20], [30, 40]], dtype="int32"), 1)
    people = sum_population_to_grid(
        path, cell_size=0.1, longitude_range=longitude_range
    )
    first = 2850 if longitude_range is LongitudeRange.STARTS_AT_ZERO else -750
    squares = pd.DataFrame(
        [
            (lat * 0.1, lon * 0.1)
            for lat in range(390, 411)
            for lon in range(first, first + 21)
        ],
        columns=["latitude", "longitude"],
    )
    squares["longitude"] = squares.longitude.astype("float32").astype("float64")

    assert (join_people(squares, people)["_merge"] == "left_only").any()

    squares["longitude"] = np.rint(squares.longitude / 0.1) * 0.1
    joined = join_people(squares, people)

    assert (joined["_merge"] == "both").all()
    assert joined.population.sum() == pytest.approx(10 + 20 + 30 + 40)


def test_grid_output_merges_straight_into_a_table_of_climate_cells(
    tmp_path: Path,
) -> None:
    """A table of every cell on the globe finds all its rows, and missing stays missing."""
    values = np.random.default_rng(3).integers(1, 100, size=(20, 20))
    path = write_patch(tmp_path / "patch.tif", values, west=10.0, north=50.0, pixel=1.0)
    people = sum_population_to_grid(path, cell_size=2.0)
    # A footprint of every cell on the globe, like a global climate table.
    climate = people[["longitude", "latitude"]].assign(heat=1.0)

    exposed = join_people(climate, people)

    assert (exposed["_merge"] == "both").all()
    assert exposed.population.sum() == values.sum()
    assert exposed.population.isna().sum() == people.population.isna().sum()
    assert (exposed.population_data_fraction == people.population_data_fraction).all()
    assert (exposed.population_data_complete == people.population_data_complete).all()


def test_a_footprint_on_land_only_has_no_missing_rows(tmp_path: Path) -> None:
    """Rows on land have people, even though the grid has NaN elsewhere."""
    values = np.full((20, 20), 5)
    path = write_patch(tmp_path / "patch.tif", values, west=10.0, north=50.0, pixel=1.0)
    people = sum_population_to_grid(path, cell_size=2.0)
    land = people[people.population.notna()][["longitude", "latitude"]]

    exposed = join_people(land, people)

    assert exposed.population.sum() == values.sum()
    assert exposed.population.notna().all()


def test_a_pixel_hanging_a_hair_past_180_keeps_its_people(tmp_path: Path) -> None:
    """A source that crosses the date line by rounding noise loses no one."""
    path = write_patch(
        tmp_path / "hangs.tif",
        np.array([[1000]]),
        west=179.9999005,
        north=1.0,
        pixel=0.0001,
    )
    frame = sum_population_to_grid(path, cell_size=2.0)
    assert frame.population.sum() == pytest.approx(1000)


@pytest.mark.parametrize("masked_value", [0, 17])
def test_grid_sums_honor_an_explicit_population_mask(
    tmp_path: Path, masked_value: int
) -> None:
    """Exclude masked values and include valid zero and a valid no-data tag."""
    path = tmp_path / "masked.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=4,
        count=1,
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_origin(0, 0.5, 1, 1),
        nodata=1,
    ) as dataset:
        dataset.write(np.array([[masked_value, 1, 0, masked_value]], dtype="uint16"), 1)
        dataset.write_mask(np.array([[0, 255, 255, 0]], dtype="uint8"))

    frame = sum_population_to_grid(path, cell_size=1)

    assert np.isnan(cell(frame, 0, 0).population)
    assert cell(frame, 0, 0).population_data_fraction == 0
    assert cell(frame, 1, 0).population == 0.5
    assert cell(frame, 1, 0).population_data_fraction == 0.5
    assert cell(frame, 3, 0).population == 0
    assert cell(frame, 3, 0).population_data_fraction == 0.5
    assert frame.population.sum() == 1
