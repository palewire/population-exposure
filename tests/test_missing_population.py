"""Tests that missing and partial population support is reported honestly.

Five situations must stay apart from one another: a real count of zero, no
population data at all, some population data, a footprint that reaches past the
population raster, and a footprint entirely outside it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

import population_exposure as pe
from population_exposure import _blocks
from tests.raster_arrays import raster_arrays

if TYPE_CHECKING:
    from pathlib import Path

NODATA = -9999.0
DATA_FRACTION = "population_data_fraction"
DATA_COMPLETE = "population_data_complete"
COVERAGE_FRACTION = "population_coverage_fraction"
COVERAGE_COMPLETE = "population_coverage_complete"

MIXED = np.array([[NODATA, 2.0], [3.0, 4.0]])
TOP_ROW_MISSING = np.array([[NODATA, NODATA], [3.0, 4.0]])
TOP_ROW_ZERO = np.array([[0.0, 0.0], [3.0, 4.0]])


def write_population(
    path: Path,
    values: np.ndarray,
    *,
    crs: str = "EPSG:3857",
    transform=None,
) -> Path:
    """Write a tiny population-count raster.

    Args:
        path: Where to write the raster.
        values: The cell values, with no-data written as ``-9999``.
        crs: The coordinate system to record.
        transform: An explicit affine transform, or None for one-unit cells
            anchored at the origin.

    Returns:
        pathlib.Path: The raster path.

    Examples:
        >>> write_population(tmp_path / "population.tif", MIXED)  # doctest: +SKIP
    """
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
        transform=transform or from_origin(0, data.shape[0], 1, 1),
        nodata=NODATA,
    ) as dataset:
        dataset.write(data, 1)
    return path


def write_footprint(
    path: Path,
    shape: tuple[int, int],
    *,
    transform=None,
    crs: str = "EPSG:3857",
) -> Path:
    """Write a tiny one-band footprint raster of ones.

    Args:
        path: Where to write the raster.
        shape: The grid shape, as rows and columns.
        transform: An explicit affine transform, or None for one-unit cells
            whose top edge sits at the row count.
        crs: The coordinate system to record.

    Returns:
        pathlib.Path: The raster path.

    Examples:
        >>> write_footprint(tmp_path / "footprint.tif", (2, 2))  # doctest: +SKIP
    """
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=shape[0],
        width=shape[1],
        count=1,
        dtype="int16",
        crs=crs,
        transform=transform or from_origin(0, shape[0], 1, 1),
        nodata=-32768,
    ) as dataset:
        dataset.write(np.ones(shape, dtype=np.int16), 1)
    return path


def polygons(*geometries, crs: str = "EPSG:3857") -> gpd.GeoDataFrame:
    """Return a labeled footprint frame built from the given boxes.

    Args:
        *geometries: One or more Shapely polygons.
        crs: The coordinate system to record.

    Returns:
        geopandas.GeoDataFrame: A frame indexed by ``zone-0``, ``zone-1``, and
        so on.

    Examples:
        >>> polygons(box(0, 0, 1, 1)).index.tolist()
        ['zone-0']
    """
    labels = [f"zone-{position}" for position in range(len(geometries))]
    return gpd.GeoDataFrame(
        {"label": labels},
        geometry=list(geometries),
        index=pd.Index(labels, name="zone"),
        crs=crs,
    )


class TestVectorSupport:
    """The five situations, for polygon footprints."""

    def test_a_real_zero_count_stays_zero(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_ZERO)

        result = pe.assign_population(polygons(box(0, 1, 2, 2)), population)

        assert result["population"].item() == pytest.approx(0.0)
        assert result[DATA_FRACTION].item() == pytest.approx(1.0)
        assert bool(result[DATA_COMPLETE].item()) is True

    def test_no_population_data_is_refused_by_default(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)

        with pytest.raises(pe.MissingPopulationDataError) as caught:
            pe.assign_population(polygons(box(0, 1, 2, 2)), population)

        message = str(caught.value)
        assert "no population values anywhere the raster covers it" in message
        assert "'zone-0' has population data for 0.0%" in message
        assert "not proof that nobody lives there" in message
        assert "allow_missing_population_data=True" in message

    def test_no_population_data_returns_missing_when_allowed(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)

        result = pe.assign_population(
            polygons(box(0, 1, 2, 2)),
            population,
            allow_missing_population_data=True,
        )

        assert np.isnan(result["population"].item())
        assert result[DATA_FRACTION].item() == pytest.approx(0.0)
        assert bool(result[DATA_COMPLETE].item()) is False

    def test_some_population_data_reports_its_share(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        result = pe.assign_population(polygons(box(0, 0, 2, 2)), population)

        assert result["population"].item() == pytest.approx(9.0)
        assert result[DATA_FRACTION].item() == pytest.approx(0.75)
        assert bool(result[DATA_COMPLETE].item()) is False

    def test_reaching_past_the_raster_is_refused_by_default(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        with pytest.raises(pe.PartialCoverageError, match="reaches outside"):
            pe.assign_population(polygons(box(1, 0, 3, 2)), population)

    def test_reaching_past_the_raster_reports_both_shares_when_allowed(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        result = pe.assign_population(
            polygons(box(1, 0, 3, 2)),
            population,
            allow_partial_coverage=True,
        )

        assert result["population"].item() == pytest.approx(6.0)
        assert result[COVERAGE_FRACTION].item() == pytest.approx(0.5)
        assert bool(result[COVERAGE_COMPLETE].item()) is False
        # Half the feature is off the raster; the covered half has data.
        assert result[DATA_FRACTION].item() == pytest.approx(0.5)
        assert bool(result[DATA_COMPLETE].item()) is False

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"allow_missing_population_data": True},
        ],
        ids=["strict", "missing"],
    )
    def test_a_feature_entirely_outside_is_an_error_without_partial_coverage(
        self,
        tmp_path: Path,
        options: dict[str, bool],
    ) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        with pytest.raises(pe.PartialCoverageError, match="entirely outside"):
            pe.assign_population(polygons(box(9, 9, 10, 10)), population, **options)

    def test_only_the_unsupported_feature_is_named(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        with pytest.raises(pe.MissingPopulationDataError) as caught:
            pe.assign_population(
                polygons(box(0, 1, 1, 2), box(1, 0, 2, 1)),
                population,
            )

        message = str(caught.value)
        assert "1 footprint feature" in message
        assert "'zone-0'" in message
        assert "'zone-1'" not in message

    def test_the_message_stays_accurate_for_a_partly_covered_feature(
        self,
        tmp_path: Path,
    ) -> None:
        """Half the feature is off the raster, so it does not sit only on no-data."""
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)

        with pytest.raises(pe.MissingPopulationDataError) as caught:
            pe.assign_population(
                polygons(box(1, 1, 3, 2)),
                population,
                allow_partial_coverage=True,
            )

        message = str(caught.value)
        assert "no population values anywhere the raster covers it" in message
        assert "Every cell the raster has there is no-data" in message

    def test_a_missing_cell_is_never_rounded_away_on_a_large_feature(
        self,
        tmp_path: Path,
    ) -> None:
        """Completeness is judged against one cell, not against the feature."""
        values = np.ones((64, 64))
        values[0, 0] = NODATA
        population = write_population(tmp_path / "population.tif", values)

        result = pe.assign_population(polygons(box(0, 0, 64, 64)), population)

        assert bool(result[DATA_COMPLETE].item()) is False
        assert result[DATA_FRACTION].item() < 1.0
        assert result[DATA_FRACTION].item() == pytest.approx(1 - 1 / 4096)

    @pytest.mark.parametrize(
        ("left", "value", "fraction"),
        [(0.9999, 10.0, 0.5), (0.999998, 0.0, 0.01)],
        ids=["half-supported", "one-percent-known-zero"],
    )
    def test_small_features_report_partial_support(
        self,
        tmp_path: Path,
        left: float,
        value: float,
        fraction: float,
    ) -> None:
        """Keep missing area visible even on features far smaller than a source cell.

        Args:
            tmp_path: Temporary folder for the population raster.
            left: West edge of the thin footprint, inside the cell with data.
            value: Population in the cell with data.
            fraction: Expected share of the footprint with data.

        Examples:
            >>> TestVectorSupport().test_small_features_report_partial_support(
            ...     tmp_path, 0.9999, 10.0, 0.5
            ... )  # doctest: +SKIP
        """
        population = write_population(
            tmp_path / "population.tif",
            np.array([[value, NODATA]]),
            crs="EPSG:4326",
        )
        footprint = polygons(box(left, 0, left + 0.0002, 1), crs="EPSG:4326")

        result = pe.assign_population(footprint, population)

        assert result["population"].item() == pytest.approx(value * (1 - left))
        assert result[DATA_FRACTION].item() == pytest.approx(fraction)
        assert bool(result[DATA_COMPLETE].item()) is False

    def test_a_sliver_over_no_data_is_never_called_complete(
        self,
        tmp_path: Path,
    ) -> None:
        """A feature smaller than the rounding allowance still has no support."""
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)
        sliver = box(0.5, 1.5, 0.5 + 1e-7, 1.5 + 1e-7)

        with pytest.raises(pe.MissingPopulationDataError):
            pe.assign_population(polygons(sliver), population)

        result = pe.assign_population(
            polygons(sliver),
            population,
            allow_missing_population_data=True,
        )

        assert np.isnan(result["population"].item())
        assert result[DATA_FRACTION].item() == pytest.approx(0.0)
        assert bool(result[DATA_COMPLETE].item()) is False

    def test_data_columns_are_added_without_any_opt_in(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        result = pe.assign_population(polygons(box(0, 0, 1, 1)), population)

        assert result.columns.tolist() == [
            "label",
            "geometry",
            "population",
            DATA_FRACTION,
            DATA_COMPLETE,
        ]

    def test_the_data_support_columns_never_overwrite_footprint_columns(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)
        footprint = polygons(box(0, 0, 1, 1))
        footprint[DATA_FRACTION] = 0.5

        with pytest.raises(ValueError, match=DATA_FRACTION):
            pe.assign_population(footprint, population)

    @pytest.mark.parametrize(
        ("name", "options"),
        [
            (DATA_FRACTION, {}),
            (DATA_COMPLETE, {}),
            (COVERAGE_FRACTION, {"allow_partial_coverage": True}),
            (COVERAGE_COMPLETE, {"allow_partial_coverage": True}),
        ],
    )
    def test_the_population_column_cannot_take_a_reported_name(
        self,
        tmp_path: Path,
        name: str,
        options: dict[str, bool],
    ) -> None:
        """Otherwise the reported share would quietly replace the total."""
        population = write_population(tmp_path / "population.tif", MIXED)

        with pytest.raises(ValueError, match="added automatically"):
            pe.assign_population(
                polygons(box(0, 0, 1, 1)),
                population,
                population_column=name,
                **options,
            )

    def test_an_incomplete_share_never_reads_as_a_full_one(
        self,
        tmp_path: Path,
    ) -> None:
        """Geodesic measurement is approximate, so it must not reach 1.0 alone."""
        import rasterio

        from population_exposure._geodesic import SurfaceCoverage

        population = write_population(tmp_path / "population.tif", np.ones((2, 2)))
        inside = box(0.25, 0.25, 1.75, 1.75)

        with rasterio.open(population) as reader:
            # The feature really is inside, so the geodesic share measures 1.0.
            # The strict rule is what decides, and it says incomplete here.
            shares = SurfaceCoverage.fractions(
                [inside],
                reader,
                reader.crs,
                covered=np.array([False]),
                outside=np.array([False]),
            )

        assert shares[0] < 1.0

    def test_a_complete_feature_reports_a_share_of_exactly_one(
        self,
        tmp_path: Path,
    ) -> None:
        """The reported share and the completeness flag must never disagree."""
        population = write_population(
            tmp_path / "population.tif",
            np.ones((2, 2)),
            crs="EPSG:4326",
            transform=from_origin(0, 40, 1, 20),
        )

        result = pe.assign_population(
            polygons(box(0, 0, 2, 40), crs="EPSG:4326"),
            population,
            allow_partial_coverage=True,
        )

        assert result[COVERAGE_FRACTION].item() == 1.0
        assert bool(result[COVERAGE_COMPLETE].item()) is True

    def test_the_coordinate_system_error_still_comes_first(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)
        footprint = polygons(box(0, 1, 2, 2)).to_crs("EPSG:4326")

        with pytest.raises(pe.CrsMismatchError):
            pe.assign_population(footprint, population)


class TestRasterSupport:
    """The five situations, for raster footprints."""

    def test_a_real_zero_count_stays_zero(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_ZERO)
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 2),
            transform=from_origin(0, 2, 1, 1),
        )

        result = pe.assign_population(footprint, population)
        _, aligned = raster_arrays(result)

        assert result.attrs["population_assignment"][
            "population_data_fraction"
        ] == pytest.approx(1.0)
        assert result.attrs["population_assignment"]["population_data_complete"] is True
        assert not np.ma.getmaskarray(aligned).any()
        assert float(aligned.sum()) == pytest.approx(0.0)

    def test_no_population_data_is_refused_by_default(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 2),
            transform=from_origin(0, 2, 1, 1),
        )

        with pytest.raises(pe.MissingPopulationDataError) as caught:
            pe.assign_population(footprint, population)

        message = str(caught.value)
        assert "no values anywhere it covers the footprint grid" in message
        assert "not proof that nobody lives there" in message
        assert "allow_missing_population_data=True" in message

    def test_no_population_data_is_reported_when_allowed(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 2),
            transform=from_origin(0, 2, 1, 1),
        )

        result = pe.assign_population(
            footprint,
            population,
            allow_missing_population_data=True,
        )
        _, aligned = raster_arrays(result)

        assert result.attrs["population_assignment"][
            "population_data_fraction"
        ] == pytest.approx(0.0)
        assert (
            result.attrs["population_assignment"]["population_data_complete"] is False
        )
        assert (
            result.attrs["population_assignment"]["population_coverage_complete"]
            is True
        )
        assert np.ma.getmaskarray(aligned).all()

    def test_the_message_stays_accurate_for_a_partly_covered_grid(
        self,
        tmp_path: Path,
    ) -> None:
        """Half the grid is off the raster, so not every masked cell is no-data."""
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 4),
            transform=from_origin(0, 2, 1, 1),
        )

        with pytest.raises(pe.MissingPopulationDataError) as caught:
            pe.assign_population(footprint, population, allow_partial_coverage=True)

        message = str(caught.value)
        assert "no values anywhere it covers the footprint grid" in message
        assert "Every cell it has there is no-data" in message

    def test_a_half_missing_cell_is_not_reported_as_complete(
        self,
        tmp_path: Path,
    ) -> None:
        """Sum resampling unmasks a cell that only partly had values."""
        population = write_population(
            tmp_path / "population.tif",
            np.array([[5.0, NODATA]]),
            transform=from_origin(0, 1, 1, 1),
        )
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 1),
            transform=from_origin(0, 1, 2, 1),
        )

        result = pe.assign_population(footprint, population)
        _, aligned = raster_arrays(result)

        # The aligned cell reads as a plain 5.0 with nothing masked, so support
        # has to be measured on the population raster's own cells.
        assert bool(np.ma.getmaskarray(aligned).item()) is False
        assert result.attrs["population_assignment"][
            "population_data_fraction"
        ] == pytest.approx(0.5)
        assert (
            result.attrs["population_assignment"]["population_data_complete"] is False
        )

    def test_a_coarse_footprint_grid_over_only_nodata_is_refused(
        self,
        tmp_path: Path,
    ) -> None:
        """The raster has values, just not under this footprint."""
        population = write_population(
            tmp_path / "population.tif",
            np.array([[NODATA, NODATA, 5.0]]),
            transform=from_origin(0, 1, 1, 1),
        )
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 1),
            transform=from_origin(0, 1, 2, 1),
        )

        with pytest.raises(pe.MissingPopulationDataError, match="no values anywhere"):
            pe.assign_population(footprint, population)

    def test_some_population_data_reports_its_share(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)
        footprint = write_footprint(tmp_path / "footprint.tif", (2, 2))

        result = pe.assign_population(footprint, population)

        assert result.attrs["population_assignment"][
            "population_data_fraction"
        ] == pytest.approx(0.75)
        assert (
            result.attrs["population_assignment"]["population_data_complete"] is False
        )
        assert (
            result.attrs["population_assignment"]["population_coverage_complete"]
            is True
        )

    def test_missing_data_is_refused_before_the_alignment_pass(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An unsupported footprint should not pay for warping before it fails."""

        population = write_population(
            tmp_path / "population.tif",
            np.array([[NODATA, NODATA, 5.0]]),
            transform=from_origin(0, 1, 1, 1),
        )
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 1),
            transform=from_origin(0, 1, 2, 1),
        )

        def fail(*args: object, **kwargs: object) -> float:
            raise AssertionError("population was aligned before the support check")

        monkeypatch.setattr(_blocks.AlignedPopulation, "read_grid", fail)

        with pytest.raises(pe.MissingPopulationDataError):
            pe.assign_population(footprint, population)

    def test_a_missing_cell_is_never_rounded_away_on_a_large_grid(
        self,
        tmp_path: Path,
    ) -> None:
        """Completeness is judged against one cell, not against the grid."""
        values = np.ones((64, 64))
        values[0, 0] = NODATA
        population = write_population(tmp_path / "population.tif", values)
        footprint = write_footprint(tmp_path / "footprint.tif", (64, 64))

        result = pe.assign_population(footprint, population)

        assert (
            result.attrs["population_assignment"]["population_data_complete"] is False
        )
        assert result.attrs["population_assignment"]["population_data_fraction"] < 1.0
        assert result.attrs["population_assignment"][
            "population_data_fraction"
        ] == pytest.approx(1 - 1 / 4096)

    def test_reaching_past_the_raster_is_refused_by_default(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", np.ones((2, 2)))
        footprint = write_footprint(tmp_path / "footprint.tif", (2, 4))

        with pytest.raises(pe.PartialCoverageError) as caught:
            pe.assign_population(footprint, population)

        message = str(caught.value)
        assert "reaches outside the population raster" in message
        assert "50.0% of its grid sits inside" in message
        assert "allow_partial_coverage=True" in message

    def test_a_grid_past_the_date_line_points_to_the_grid_sum(
        self,
        tmp_path: Path,
    ) -> None:
        """A 0-to-360 grid on a whole-globe raster is sent to the grid sum."""
        population = write_population(
            tmp_path / "population.tif",
            np.ones((18, 36)),
            crs="EPSG:4326",
            transform=from_origin(-180, 90, 10, 10),
        )
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (18, 36),
            crs="EPSG:4326",
            transform=from_origin(0, 90, 10, 10),
        )

        with pytest.raises(pe.PartialCoverageError) as caught:
            pe.assign_population(footprint, population)

        message = str(caught.value)
        assert "crosses the date line" in message
        assert "pe.sum_population_to_grid()" in message

    def test_a_grid_entirely_past_the_date_line_points_to_the_grid_sum(
        self,
        tmp_path: Path,
    ) -> None:
        """A slice numbered past 180 degrees gets the same note."""
        population = write_population(
            tmp_path / "population.tif",
            np.ones((18, 36)),
            crs="EPSG:4326",
            transform=from_origin(-180, 90, 10, 10),
        )
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (2, 2),
            crs="EPSG:4326",
            transform=from_origin(200, 20, 10, 10),
        )

        with pytest.raises(pe.PartialCoverageError) as caught:
            pe.assign_population(footprint, population)

        message = str(caught.value)
        assert "entirely outside" in message
        assert "crosses the date line" in message

    def test_a_regional_raster_gets_no_date_line_note(
        self,
        tmp_path: Path,
    ) -> None:
        """Only a population raster that spans -180 to 180 earns the note."""
        population = write_population(
            tmp_path / "population.tif",
            np.ones((2, 2)),
            crs="EPSG:4326",
            transform=from_origin(0, 2, 1, 1),
        )
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (2, 4),
            crs="EPSG:4326",
            transform=from_origin(0, 2, 1, 1),
        )

        with pytest.raises(pe.PartialCoverageError) as caught:
            pe.assign_population(footprint, population)

        assert "date line" not in str(caught.value)

    def test_reaching_past_the_raster_reports_both_shares_when_allowed(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", np.ones((2, 2)))
        footprint = write_footprint(tmp_path / "footprint.tif", (2, 4))

        result = pe.assign_population(
            footprint,
            population,
            allow_partial_coverage=True,
        )

        assert result.attrs["population_assignment"][
            "population_coverage_fraction"
        ] == pytest.approx(0.5)
        assert (
            result.attrs["population_assignment"]["population_coverage_complete"]
            is False
        )
        assert result.attrs["population_assignment"][
            "population_data_fraction"
        ] == pytest.approx(0.5)
        assert (
            result.attrs["population_assignment"]["population_data_complete"] is False
        )
        assert result.attrs["population_assignment"]["partial_coverage_allowed"] is True
        assert (
            result.attrs["population_assignment"]["missing_population_data_allowed"]
            is False
        )

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"allow_missing_population_data": True},
        ],
        ids=["strict", "missing"],
    )
    def test_a_footprint_entirely_outside_is_an_error_without_partial_coverage(
        self,
        tmp_path: Path,
        options: dict[str, bool],
    ) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (2, 2),
            transform=from_origin(20, 22, 1, 1),
        )

        with pytest.raises(pe.PartialCoverageError, match="entirely outside"):
            pe.assign_population(footprint, population, **options)

    def test_partial_coverage_marks_cells_outside_as_nan(
        self,
        tmp_path: Path,
    ) -> None:
        population = write_population(tmp_path / "population.tif", np.ones((2, 2)))
        footprint = write_footprint(tmp_path / "footprint.tif", (2, 4))

        result = pe.assign_population(
            footprint,
            population,
            allow_partial_coverage=True,
        )
        people = result["population"].to_numpy()

        assert np.isnan(people).any()
        assert not np.isnan(people).all()
        assert float(np.nansum(people)) == pytest.approx(
            result.attrs["population_assignment"]["aligned_total"]
        )

    def test_conservation_passing_does_not_mean_complete_support(
        self,
        tmp_path: Path,
    ) -> None:
        """The conservation check is arithmetic; only the shares show coverage."""
        population = write_population(tmp_path / "population.tif", np.ones((2, 2)))
        footprint = write_footprint(tmp_path / "footprint.tif", (2, 4))

        result = pe.assign_population(
            footprint,
            population,
            allow_partial_coverage=True,
        )

        assert result.attrs["population_assignment"][
            "conservation_relative_difference"
        ] == (pytest.approx(0.0))
        assert (
            result.attrs["population_assignment"]["population_coverage_complete"]
            is False
        )
        assert (
            result.attrs["population_assignment"]["population_data_complete"] is False
        )


class TestOptionDispatch:
    """The public entry point routes and rejects the options consistently."""

    def test_the_missing_data_option_must_be_a_boolean(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        with pytest.raises(
            TypeError,
            match="allow_missing_population_data must be a boolean",
        ):
            pe.assign_population(
                polygons(box(0, 0, 1, 1)),
                population,
                allow_missing_population_data=1,
            )

    def test_a_vector_footprint_accepts_both_opt_ins(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)

        result = pe.assign_population(
            polygons(box(1, 1, 3, 2)),
            population,
            allow_partial_coverage=True,
            allow_missing_population_data=True,
        )

        assert np.isnan(result["population"].item())
        assert result[DATA_FRACTION].item() == pytest.approx(0.0)
        assert result[COVERAGE_FRACTION].item() == pytest.approx(0.5)

    def test_an_open_reader_footprint_accepts_both_opt_ins(
        self, tmp_path: Path
    ) -> None:
        population = write_population(tmp_path / "population.tif", TOP_ROW_MISSING)
        footprint = write_footprint(
            tmp_path / "footprint.tif",
            (1, 4),
            transform=from_origin(0, 2, 1, 1),
        )

        with rasterio.open(footprint) as reader:
            result = pe.assign_population(
                reader,
                population,
                allow_partial_coverage=True,
                allow_missing_population_data=True,
            )

        assert result.attrs["population_assignment"][
            "population_coverage_fraction"
        ] == pytest.approx(0.5)
        assert result.attrs["population_assignment"][
            "population_data_fraction"
        ] == pytest.approx(0.0)

    def test_the_assignment_record_names_both_opt_ins(self, tmp_path: Path) -> None:
        population = write_population(tmp_path / "population.tif", MIXED)

        result = pe.assign_population(
            polygons(box(0, 0, 1, 1)),
            population,
            allow_missing_population_data=True,
        )

        assert result.attrs["population_assignment"] == {
            "method": "exactextract_sum",
            "population_crs": "EPSG:3857",
            "population_band": 1,
            "overlaps_allowed": False,
            "reprojected": False,
            "partial_coverage_allowed": False,
            "missing_population_data_allowed": True,
        }
