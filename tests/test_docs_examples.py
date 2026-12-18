"""Checks for data used in the documentation examples."""

import runpy
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box


@pytest.mark.component
def test_simulated_climate_grid_uses_matching_cell_centers(monkeypatch):
    """The simulated grid can be matched on quarter-degree coordinates."""
    land = gpd.GeoDataFrame(geometry=[box(-1, -1, 1, 1)], crs="EPSG:4326")
    frames = []
    monkeypatch.setattr(gpd, "read_file", lambda *args, **kwargs: land)
    monkeypatch.setattr(
        pd.DataFrame, "to_csv", lambda frame, *args, **kwargs: frames.append(frame)
    )

    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "docs/examples/generate_climate.py")
    )

    frame = frames[0]
    assert not frame.duplicated(["longitude", "latitude"]).any()
    for column in ("longitude", "latitude"):
        np.testing.assert_array_equal(frame[column] * 4, np.rint(frame[column] * 4))
    assert frame["temperature"].nunique() > 1
