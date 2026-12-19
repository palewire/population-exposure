"""Tests for the home page globe's data."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from scripts.docs_globe import CATEGORIES, category_shares, contour_bands

# isobands needs the GDAL Python bindings, which are not in the lock file, so
# only the contour tests are skipped when they are missing.
needs_gdal = pytest.mark.skipif(
    importlib.util.find_spec("osgeo") is None
    or importlib.util.find_spec("isobands") is None,
    reason="isobands needs the GDAL Python bindings",
)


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
@needs_gdal
def test_contour_bands_reach_both_edges_of_the_map():
    from shapely.geometry import shape

    longitude = np.arange(0, 360, 90.0)
    latitude = np.array([90.0, 0.0, -90.0])
    utci = np.full((3, 4), 40.0)
    bands = contour_bands(utci, latitude, longitude)
    assert [f["properties"]["category"] for f in bands["features"]] == [3]
    west, south, east, north = shape(bands["features"][0]["geometry"]).bounds
    assert (west, east) == (-180, 180)
    assert (south, north) == (-90, 90)


@pytest.mark.unit
@needs_gdal
def test_contour_bands_leave_out_missing_cells():
    longitude = np.arange(0, 360, 90.0)
    latitude = np.array([90.0, 0.0, -90.0])
    utci = np.full((3, 4), np.nan)
    assert contour_bands(utci, latitude, longitude)["features"] == []


@pytest.mark.unit
def test_every_category_has_a_color():
    from scripts.docs_globe import COLORS

    assert len(COLORS) == len(CATEGORIES)
