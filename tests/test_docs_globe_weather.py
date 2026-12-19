"""Tests for the home page globe's weather helpers. They never touch ERA5."""

import numpy as np
import pandas as pd
import pytest

from scripts import docs_globe_weather
from scripts.docs_globe_weather import check_against_notebook, supported_wind

LATITUDE = np.array([10.0, 0.0])
LONGITUDE = np.array([0.0, 0.25])


def saved_grid(values: list[float]) -> pd.DataFrame:
    """Build a notebook-style table for the two-by-two test grid."""
    lon, lat = np.meshgrid(LONGITUDE, LATITUDE)
    return pd.DataFrame(
        {
            "longitude": lon.ravel(),
            "latitude": lat.ravel(),
            "utci_max_c": values,
        }
    )


@pytest.fixture
def notebook(monkeypatch, tmp_path):
    """Point the checker at a small saved grid and return a function to set it."""
    path = tmp_path / "grid.csv"
    monkeypatch.setattr(docs_globe_weather, "NOTEBOOK_GRID", path)

    def save(table: pd.DataFrame) -> None:
        table.to_csv(path, index=False)

    save(saved_grid([30.0, 31.0, 32.0, 33.0]))
    return save


@pytest.mark.unit
def test_supported_wind_boundaries():
    speed = np.array([0.0, 0.49, 0.5, 17.0, 17.01])
    result = supported_wind(speed)
    assert result[:4].tolist() == [0.5, 0.5, 0.5, 17.0]
    assert np.isnan(result[4])


@pytest.mark.unit
def test_matching_grids_return_the_largest_difference(notebook):
    peak = np.array([[30.0, 31.0], [32.0, 33.5]])
    assert check_against_notebook(peak, LATITUDE, LONGITUDE) == pytest.approx(0.5)


@pytest.mark.unit
def test_missing_cells_stop_the_check(notebook):
    notebook(saved_grid([30.0, 31.0, 32.0, 33.0]).iloc[:3])
    peak = np.array([[30.0, 31.0], [32.0, 33.0]])
    with pytest.raises(ValueError, match="same cells"):
        check_against_notebook(peak, LATITUDE, LONGITUDE)


@pytest.mark.unit
def test_duplicate_cells_stop_the_check(notebook):
    table = saved_grid([30.0, 31.0, 32.0, 33.0])
    notebook(pd.concat([table, table.iloc[[0]]]))
    peak = np.array([[30.0, 31.0], [32.0, 33.0]])
    with pytest.raises(pd.errors.MergeError):
        check_against_notebook(peak, LATITUDE, LONGITUDE)


@pytest.mark.unit
def test_different_missing_values_stop_the_check(notebook):
    peak = np.array([[30.0, np.nan], [32.0, 33.0]])
    with pytest.raises(ValueError, match="missing values"):
        check_against_notebook(peak, LATITUDE, LONGITUDE)
