"""Tests for the homepage chart data."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from scripts.docs_charts import check_counts, globe_cells


@pytest.mark.unit
def test_globe_cells_keeps_heat_threshold_zero_and_missing_distinct():
    data = pd.DataFrame(
        {
            "longitude": [0.0, 0.25, 0.5, 0.75],
            "latitude": [0.0] * 4,
            "population": [100.0, 0.0, 25.0, 5.0],
            "utci_max_c": [45.99, 46.0, np.nan, 50.0],
        }
    )
    cells = globe_cells(data, heat=True)
    assert cells[360, 720] == -1
    assert cells[360, 721] == 0
    assert np.isnan(cells[360, 722])
    assert cells[360, 723] == 5
    assert np.isnan(cells[360, 724])


@pytest.mark.unit
def test_globe_cells_keeps_missing_population_missing_at_any_heat():
    data = pd.DataFrame(
        {
            "longitude": [0.0, 0.25],
            "latitude": [0.0] * 2,
            "population": [np.nan, np.nan],
            "utci_max_c": [45.0, 50.0],
        }
    )
    cells = globe_cells(data, heat=True)
    assert np.isnan(cells[360, 720])
    assert np.isnan(cells[360, 721])


@pytest.mark.unit
@pytest.mark.parametrize("longitude", [0.1, 180.0, np.nan])
def test_globe_cells_rejects_bad_coordinates(longitude):
    data = pd.DataFrame(
        {"longitude": [longitude], "latitude": [0.0], "population": [1.0]}
    )
    with pytest.raises(ValueError, match="quarter-degree"):
        globe_cells(data)


@pytest.mark.unit
def test_globe_cells_rejects_duplicate_coordinates():
    data = pd.DataFrame(
        {"longitude": [0.0, 0.0], "latitude": [0.0, 0.0], "population": [1, 2]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        globe_cells(data)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ([1.0, -1.0], "must not be negative"),
        ([1.0, float("inf")], "must be finite"),
        (["a", 1.0], "must be numbers"),
    ],
)
def test_check_counts_rejects_bad_population_counts(
    counts: list[object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_counts(pd.DataFrame({"population": counts}))


@pytest.mark.unit
def test_check_counts_allows_missing_values() -> None:
    frame = pd.DataFrame({"population": [1.0, None, 0.0]})

    assert check_counts(frame) is frame
