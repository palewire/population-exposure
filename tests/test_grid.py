"""Tests for adding up a population raster onto a regular grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import rasterio
from affine import Affine
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import from_origin

import population_exposure
from population_exposure import grid_sum, sum_population_to_grid
from population_exposure.grid_sum import GridOptions

if TYPE_CHECKING:
    from pathlib import Path

NODATA = -1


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
    """The function is exported from the package."""
    assert "sum_population_to_grid" in population_exposure.__all__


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


def test_without_wrapping_the_sliver_has_its_own_column(one_degree) -> None:
    """With the seam left alone, the sliver at 180 is its own column."""
    path, values = one_degree
    frame = sum_population_to_grid(path, cell_size=2.0, wrap_seam=False)
    assert cell(frame, -180.0, 0.0).population == values[89:91, 0].sum()
    assert cell(frame, 180.0, 0.0).population == values[89:91, 359].sum()
    assert len(frame) == 181 * 91
    assert frame.population.sum() == values.sum()


def test_polar_cells_are_cut_off_at_the_pole(one_degree) -> None:
    """Cells centered on the poles hold only the half cell inside the raster."""
    path, values = one_degree
    frame = sum_population_to_grid(path, cell_size=2.0)
    assert cell(frame, 0.0, 90.0).population == values[0, 179:181].sum()
    assert frame.latitude.iloc[0] == 90.0
    assert frame.latitude.iloc[-1] == -90.0


def test_edges_on_multiples(one_degree) -> None:
    """Cells can sit with their edges on multiples, with no seam."""
    path, values = one_degree
    frame = sum_population_to_grid(path, cell_size=6.0, centers_on_multiples=False)
    assert len(frame) == 60 * 30
    assert cell(frame, -177.0, 87.0).population == values[0:6, 0:6].sum()
    assert frame.population.sum() == values.sum()


def test_no_data_is_nan_unless_filled(tmp_path: Path) -> None:
    """Cells with no data are NaN, and a fill value is only used on request."""
    values = np.full((12, 24), 10)
    values[0:2, 0:2] = NODATA
    values[2, 2] = NODATA
    path = write_world(tmp_path / "gappy.tif", values)
    frame = sum_population_to_grid(path, cell_size=30.0, centers_on_multiples=False)
    empty = cell(frame, -165.0, 75.0)
    assert np.isnan(empty.population)
    assert empty.data_fraction == 0.0
    partial = cell(frame, -135.0, 45.0)
    assert partial.population == 10 * 3
    assert partial.data_fraction == pytest.approx(3 / 4)
    filled = sum_population_to_grid(
        path, cell_size=30.0, centers_on_multiples=False, fill_value=0.0
    )
    assert cell(filled, -165.0, 75.0).population == 0.0
    assert not filled.population.isna().any()
    assert filled.population.sum() == frame.population.sum()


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
    with pytest.raises(ValueError, match="fill_value"):
        sum_population_to_grid(path, fill_value=float("nan"))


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


def test_options_have_defaults() -> None:
    """The options model fills in the defaults."""
    options = GridOptions(cell_size=0.25)
    assert options.centers_on_multiples
    assert options.wrap_seam
    assert options.fill_value is None


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 1000),
    resolution=st.sampled_from([10.0, 15.0, 30.0]),
    cell_size=st.sampled_from([5.0, 7.5, 12.0, 20.0, 45.0]),
    centered=st.booleans(),
    wrap=st.booleans(),
    gaps=st.booleans(),
    rows=st.integers(1, 5),
)
def test_grid_keeps_every_person(
    tmp_path_factory, seed, resolution, cell_size, centered, wrap, gaps, rows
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
        centers_on_multiples=centered,
        wrap_seam=wrap,
        rows_per_chunk=rows,
    )
    assert frame.population.sum() == pytest.approx(values[values != NODATA].sum())
    assert (frame.population.dropna() >= 0).all()
    assert frame.data_fraction.between(0, 1).all()

    steps = np.arange(-1000, 1000)
    centers = (steps + (0.0 if centered else 0.5)) * cell_size
    for low, high, found in (
        (-180, 180, frame.longitude.nunique()),
        (-90, 90, frame.latitude.nunique()),
    ):
        inside = (centers + cell_size / 2 > low + 1e-9) & (
            centers - cell_size / 2 < high - 1e-9
        )
        expected = inside.sum()
        if low == -180 and centered and wrap:
            expected -= 1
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
