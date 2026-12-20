"""Tests for the home page globe's column data."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts import docs_globe_columns
from scripts.docs_globe_columns import (
    CATEGORIES,
    COLORS,
    category_shares,
    classify,
    pack,
    round_people,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.unit
def test_category_shares_puts_cutoffs_in_the_hotter_category():
    utci = pd.Series([25.99, 26.0, 31.99, 32.0, 38.0, 45.99, 46.0])
    people = pd.Series([1.0] * 7)
    assert category_shares(utci, people) == [1.0, 2.0, 1.0, 2.0, 1.0]


@pytest.mark.unit
def test_category_shares_skips_missing_values():
    utci = pd.Series([20.0, np.nan, 50.0, 50.0])
    people = pd.Series([5.0, 7.0, np.nan, 2.0])
    assert category_shares(utci, people) == [5.0, 0.0, 0.0, 0.0, 2.0]


@pytest.mark.unit
def test_every_category_has_a_color():
    assert len(COLORS) == len(CATEGORIES)


@pytest.mark.unit
def test_round_people_keeps_three_significant_digits():
    result = round_people(np.array([412.0, 13_849.0, 28_526_556.0]))
    assert result.tolist() == [412.0, 13_800.0, 28_500_000.0]


@pytest.mark.unit
def test_pack_lays_out_positions_people_then_each_day():
    cells = pd.DataFrame(
        {
            "longitude": [190.0, 10.0],
            "latitude": [10.5, -20.25],
            "population": [12_345.0, 500.0],
        }
    )
    days = [np.array([1, 255], dtype=np.uint8), np.array([4, 0], dtype=np.uint8)]
    packed = pack(cells, days).tobytes()
    positions = np.frombuffer(packed, "<i2", 4)
    assert positions.tolist() == [-17000, 1050, 1000, -2025]
    assert np.frombuffer(packed, "<u4", 2, 8).tolist() == [12_300, 500]
    assert list(packed[16:]) == [1, 255, 4, 0]


@pytest.mark.unit
def test_classify_uses_the_exact_cutoffs_in_any_cell_order():
    latitude = np.array([10.0, 0.0])
    longitude = np.array([0.0, 0.5, 1.0])
    utci = np.array([[25.99, 26.0, 31.99], [32.0, 38.0, 46.0]])
    cells = pd.DataFrame(
        {
            "longitude": [1.0, 0.0, 0.5, 0.0, 0.5, 1.0],
            "latitude": [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
        }
    )
    assert classify(utci, latitude, longitude, cells).tolist() == [4, 2, 3, 0, 1, 1]


@pytest.mark.unit
def test_classify_marks_missing_values_as_255():
    latitude = np.array([0.0])
    longitude = np.array([0.0, 0.5])
    utci = np.array([[np.nan, 40.0]])
    cells = pd.DataFrame({"longitude": [0.0, 0.5], "latitude": [0.0, 0.0]})
    assert classify(utci, latitude, longitude, cells).tolist() == [255, 3]


@pytest.mark.unit
@pytest.mark.parametrize("longitude_offset", [0.0, 0.125])
def test_main_writes_globe_and_checks_grid_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, longitude_offset: float
) -> None:
    """Build both globe files from local fixtures and reject an offset grid.

    Args:
        tmp_path: Temporary folder for input, output and cache files.
        monkeypatch: Patches catalog lookup and command-line arguments.
        longitude_offset: Shift the weather grid away from population centers.

    Examples:
        >>> test_main_writes_globe_and_checks_grid_matches(...)  # doctest: +SKIP
    """
    monkeypatch.setenv("POPULATION_EXPOSURE_CACHE_DIR", str(tmp_path / "cache"))
    population = tmp_path / "population.tif"
    with rasterio.open(
        population,
        "w",
        driver="GTiff",
        height=1,
        width=5,
        count=1,
        dtype="int32",
        crs="EPSG:4326",
        transform=from_origin(-0.125, 0.125, 0.25, 0.25),
        nodata=-1,
    ) as raster:
        raster.write(np.array([[12_000, 2_000, 9_000, -1, 15_000]], dtype="int32"), 1)

    def cached_population(selection: str, *, offline: bool) -> Path:
        """Return the local synthetic raster for the globe's offline lookup.

        Args:
            selection: Catalog selection passed by the generator.
            offline: Whether lookup is restricted to local files.

        Returns:
            Path to the synthetic population GeoTIFF.

        Examples:
            >>> cached_population(
            ...     "landscan-global:2024", offline=True
            ... )  # doctest: +SKIP
        """
        assert selection == "landscan-global:2024"
        assert offline
        return population

    monkeypatch.setattr(
        docs_globe_columns.pe.populations, "download", cached_population
    )
    np.savez(
        tmp_path / "utci-2024-07-22.npz",
        longitude=np.arange(5) / 4 + longitude_offset,
        latitude=np.array([0.0]),
        utci=np.array([[20.0, 26.0, 32.0, 46.0, np.nan]]),
    )
    output = tmp_path / "globe" / "heat-columns.json"
    binary = output.with_suffix(".bin")
    monkeypatch.setattr(sys, "argv", ["docs_globe_columns", str(tmp_path), str(output)])

    if longitude_offset:
        with pytest.raises(
            ValueError, match="Some weather cells have no population grid match"
        ):
            docs_globe_columns.main()
        assert not output.exists()
        assert not binary.exists()
        return

    docs_globe_columns.main()

    summary = json.loads(output.read_text())
    assert summary["dates"] == ["2024-07-22"]
    assert summary["cell_count"] == 2
    # Cells below the column cutoff still contribute to the bars. The 46°C
    # cell has no population data and the last cell has no UTCI.
    assert summary["people"] == [[12_000, 2_000, 9_000, 0, 0]]
    assert summary["shares"][0] == pytest.approx([12 / 23, 2 / 23, 9 / 23, 0, 0])
    packed = binary.read_bytes()
    assert np.frombuffer(packed, "<i2", 4).tolist() == [0, 0, 100, 0]
    assert np.frombuffer(packed, "<u4", 2, 8).tolist() == [13_000, 15_000]
    assert list(packed[16:]) == [0, 255]
