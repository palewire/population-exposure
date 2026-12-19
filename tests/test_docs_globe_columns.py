"""Tests for the home page globe's column data."""

import numpy as np
import pandas as pd
import pytest

from scripts.docs_globe_columns import (
    CATEGORIES,
    COLORS,
    category_shares,
    classify,
    pack,
    round_people,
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
