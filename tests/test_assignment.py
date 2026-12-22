"""Example-based tests for the public ``assign_population`` function."""

from __future__ import annotations

import inspect
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

import population_exposure
from population_exposure import assign_population

pytestmark = pytest.mark.unit


def footprint_frame() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"a": []}, geometry=[], crs="EPSG:4326")


def table() -> pd.DataFrame:
    return pd.DataFrame({"longitude": [10.0, 11.0], "latitude": [20.0, 20.0]})


def population_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "longitude": [10.0, 11.0],
            "latitude": [20.0, 20.0],
            "population": [100.0, 200.25],
        }
    )


def test_the_old_hazard_keyword_is_rejected() -> None:
    old_call: Any = assign_population

    with pytest.raises(TypeError, match="unexpected keyword argument 'hazard'"):
        old_call(hazard=footprint_frame(), population="population.tif")


def test_public_api_is_limited_to_documented_symbols() -> None:
    assert population_exposure.__all__ == [
        "CrsMismatchError",
        "LongitudeRange",
        "MissingPopulationDataError",
        "PartialCoverageError",
        "PopulationGrid",
        "assign_population",
        "assign_population_by_cell",
        "populations",
        "sum_population_to_grid",
    ]
    assert population_exposure.assign_population is assign_population
    assert population_exposure.populations is not None


def test_the_signature_has_no_table_options() -> None:
    parameters = inspect.signature(assign_population).parameters

    assert list(parameters)[:3] == ["footprint", "population", "population_column"]
    assert "cell_columns" not in parameters
    assert parameters["population_column"].default == "population"
    assert "pd.DataFrame" not in parameters["footprint"].annotation
    assert "pd.DataFrame" not in parameters["population"].annotation


def test_cell_columns_is_no_longer_accepted() -> None:
    old_call: Any = assign_population

    with pytest.raises(TypeError, match="unexpected keyword argument 'cell_columns'"):
        old_call(footprint_frame(), "population.tif", cell_columns="cell")


def test_a_plain_table_is_refused_and_the_message_names_the_fix() -> None:
    call: Any = assign_population

    with pytest.raises(TypeError, match=r"plain table.*sum_population_to_grid"):
        call(table(), population_table())


def test_a_table_is_refused_even_when_it_is_the_population() -> None:
    call: Any = assign_population

    with pytest.raises(TypeError, match="require a population raster, not a table"):
        call(footprint_frame(), population_table())


def test_a_list_is_not_a_footprint() -> None:
    call: Any = assign_population

    with pytest.raises(TypeError, match="footprint must be a GeoDataFrame"):
        call([], "population.tif")


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"population_column": ""},
            ValueError,
            "population_column must be a column name that is not empty",
        ),
        ({"allow_overlaps": 1}, TypeError, "allow_overlaps must be a boolean"),
        (
            {"footprint_band": True},
            TypeError,
            "footprint_band must be a whole band number",
        ),
        (
            {"footprint_band": "1"},
            TypeError,
            "footprint_band must be a whole band number",
        ),
        (
            {"conservation_tolerance": np.inf},
            ValueError,
            "conservation_tolerance must be a real number of zero or more",
        ),
        (
            {"conservation_tolerance": True},
            ValueError,
            "conservation_tolerance must be a real number of zero or more",
        ),
        ({"footprint_band": 1}, ValueError, "footprint_band applies only to raster"),
        (
            {"conservation_tolerance": 1},
            ValueError,
            "conservation_tolerance applies only to raster",
        ),
    ],
)
def test_invalid_options_fail(
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        assign_population(footprint_frame(), "population.tif", **kwargs)
