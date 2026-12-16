"""Example-based tests for population assignment."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
import pytest

import population_exposure
from population_exposure import assign_population


def footprint_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "longitude": [12.0, 10.0, 11.0],
            "latitude": [20.0, 20.0, 20.0],
            "severity": ["warning", np.nan, "watch"],
            "county": ["South", "North", "North"],
        },
        index=pd.Index([7, 3, 5], name="source_row"),
    )


def population_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "longitude": [10.0, 11.0, 12.0, 13.0],
            "latitude": [20.0, 20.0, 20.0, 20.0],
            "population": [100.0, 200.25, 300.5, 999.0],
            "unused": ["a", "b", "c", "d"],
        }
    )


def test_the_old_hazard_keyword_is_rejected() -> None:
    old_call: Any = assign_population

    with pytest.raises(TypeError, match="unexpected keyword argument 'hazard'"):
        old_call(hazard=footprint_frame(), population=population_frame())


def test_public_api_is_limited_to_documented_symbols() -> None:
    assert population_exposure.__all__ == [
        "CrsMismatchError",
        "LongitudeLabels",
        "MissingPopulationDataError",
        "PartialCoverageError",
        "PopulationGrid",
        "RasterAssignment",
        "assign_population",
        "populations",
        "sum_population_to_grid",
    ]
    assert population_exposure.assign_population is assign_population
    assert population_exposure.populations is not None


def test_tabular_parameters_remain_in_the_public_signature() -> None:
    parameters = inspect.signature(assign_population).parameters

    assert list(parameters)[:4] == [
        "footprint",
        "population",
        "cell_columns",
        "population_column",
    ]
    assert parameters["cell_columns"].default == ("longitude", "latitude")
    assert parameters["cell_columns"].annotation == "str | Sequence[str]"
    assert parameters["population_column"].default == "population"
    assert "gpd.GeoDataFrame" in parameters["footprint"].annotation


def test_assigns_population_and_preserves_input_structure() -> None:
    footprint = footprint_frame()

    result = assign_population(footprint, population_frame())

    assert result.columns.tolist() == [
        "longitude",
        "latitude",
        "severity",
        "county",
        "population",
    ]
    assert result.index.equals(footprint.index)
    assert result["population"].tolist() == [300.5, 100.0, 200.25]
    pd.testing.assert_frame_equal(result.drop(columns="population"), footprint)
    assert result["severity"].isna().tolist() == [False, True, False]


def test_custom_keys_and_population_column() -> None:
    footprint = pd.DataFrame(
        {
            "grid_x": [2, 1],
            "grid_y": [4, 3],
            "category": ["high", "low"],
        }
    )
    population = pd.DataFrame(
        {
            "grid_x": [1, 2],
            "grid_y": [3, 4],
            "people": [1.125, 2.75],
        }
    )

    result = assign_population(
        footprint,
        population,
        cell_columns=("grid_x", "grid_y"),
        population_column="people",
    )

    assert result.to_dict("records") == [
        {"grid_x": 2, "grid_y": 4, "category": "high", "people": 2.75},
        {"grid_x": 1, "grid_y": 3, "category": "low", "people": 1.125},
    ]
    assert result["people"].dtype == float


def test_single_string_cell_column_and_sparse_input() -> None:
    footprint = pd.DataFrame({"cell": ["C", "A"], "value": [np.inf, np.nan]})
    population = pd.DataFrame({"cell": ["A", "B", "C"], "population": [10, 20, 30]})

    result = assign_population(footprint, population, cell_columns="cell")

    assert result["cell"].tolist() == ["C", "A"]
    assert result["value"].isna().tolist() == [False, True]
    assert result["population"].tolist() == [30.0, 10.0]


def test_inputs_are_not_mutated() -> None:
    footprint = footprint_frame()
    population = population_frame()
    original_footprint = footprint.copy(deep=True)
    original_population = population.copy(deep=True)

    assign_population(footprint, population)

    pd.testing.assert_frame_equal(footprint, original_footprint)
    pd.testing.assert_frame_equal(population, original_population)


def test_population_order_does_not_change_output() -> None:
    footprint = footprint_frame()
    population = population_frame()

    forward = assign_population(footprint, population)
    reversed_population = assign_population(
        footprint,
        population.iloc[::-1].reset_index(drop=True),
    )

    pd.testing.assert_frame_equal(forward, reversed_population)


def test_empty_footprint_returns_empty_float_population_column() -> None:
    footprint = footprint_frame().iloc[:0]

    result = assign_population(footprint, population_frame())

    assert result.empty
    assert result.columns.tolist() == [*footprint.columns, "population"]
    assert result["population"].dtype == float
    assert result.index.equals(footprint.index)


def test_empty_footprint_and_population_use_an_empty_numeric_array() -> None:
    footprint = footprint_frame().iloc[:0]
    population = population_frame().iloc[:0]

    result = assign_population(footprint, population)

    assert result.empty
    assert result["population"].dtype == float


@pytest.mark.parametrize(
    ("target", "column", "message"),
    [
        (
            "footprint",
            "longitude",
            "footprint is missing required columns: 'longitude'",
        ),
        (
            "population",
            "latitude",
            "population is missing required columns: 'latitude'",
        ),
        (
            "population",
            "population",
            "population is missing required columns: 'population'",
        ),
    ],
)
def test_missing_columns_fail(target: str, column: str, message: str) -> None:
    footprint = footprint_frame()
    population = population_frame()
    selected = footprint if target == "footprint" else population
    selected.drop(columns=column, inplace=True)

    with pytest.raises(ValueError, match=message):
        assign_population(footprint, population)


@pytest.mark.parametrize("target", ["footprint", "population"])
def test_null_keys_fail(target: str) -> None:
    footprint = footprint_frame()
    population = population_frame()
    selected = footprint if target == "footprint" else population
    selected.loc[selected.index[0], "longitude"] = np.nan

    with pytest.raises(
        ValueError, match=rf"{target} has missing values in key columns"
    ):
        assign_population(footprint, population)


@pytest.mark.parametrize("target", ["footprint", "population"])
def test_duplicate_keys_fail(target: str) -> None:
    footprint = footprint_frame()
    population = population_frame()
    selected = footprint if target == "footprint" else population
    duplicate = selected.iloc[[0]].copy()
    selected.loc[selected.index[-1], ["longitude", "latitude"]] = duplicate.loc[
        duplicate.index[0], ["longitude", "latitude"]
    ].to_numpy()

    with pytest.raises(ValueError, match=rf"{target} has repeated rows"):
        assign_population(footprint, population)


def test_unmatched_footprint_cells_fail() -> None:
    footprint = footprint_frame()
    footprint.loc[7, "longitude"] = 99.0
    footprint.loc[5, "longitude"] = 98.0

    with pytest.raises(
        ValueError,
        match="2 footprint rows had no population row with the same key values",
    ):
        assign_population(footprint, population_frame())


def test_single_unmatched_footprint_cell_uses_singular_message() -> None:
    footprint = footprint_frame()
    footprint.loc[7, "longitude"] = 99.0

    with pytest.raises(
        ValueError,
        match="1 footprint row had no population row with the same key values",
    ):
        assign_population(footprint, population_frame())


def test_cell_keys_are_not_rounded() -> None:
    footprint = footprint_frame().iloc[[0]].copy()
    population = population_frame()
    footprint.iloc[0, footprint.columns.get_loc("longitude")] += 1e-12

    with pytest.raises(ValueError, match="had no population row"):
        assign_population(footprint, population)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_population_values_must_be_finite(value: float) -> None:
    population = population_frame()
    population.loc[0, "population"] = value

    with pytest.raises(ValueError, match="Population values must be real numbers"):
        assign_population(footprint_frame(), population)


def test_population_values_must_be_non_negative() -> None:
    population = population_frame()
    population.loc[0, "population"] = -0.01

    with pytest.raises(ValueError, match="Population values cannot be negative"):
        assign_population(footprint_frame(), population)


@pytest.mark.parametrize("value", [["bad"] * 4, [True] * 4])
def test_population_values_must_be_numeric(value: list[object]) -> None:
    population = population_frame()
    population["population"] = value

    with pytest.raises(
        ValueError,
        match="population column 'population' must be numeric",
    ):
        assign_population(footprint_frame(), population)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cell_columns": ()}, "cell_columns must name at least one column"),
        ({"cell_columns": ("",)}, "non-empty column names"),
        ({"cell_columns": ("x", "x")}, "duplicate column names"),
        (
            {"cell_columns": ("population",)},
            "population_column cannot also be one of the cell_columns",
        ),
        (
            {"population_column": ""},
            "population_column must be a column name that is not empty",
        ),
        ({"allow_overlaps": True}, "allow_overlaps applies only to vector"),
        ({"footprint_band": 1}, "footprint_band applies only to raster"),
        (
            {"conservation_tolerance": -1},
            "conservation_tolerance must be a real number of zero or more",
        ),
    ],
)
def test_invalid_column_options_fail(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        assign_population(footprint_frame(), population_frame(), **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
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
    ],
)
def test_invalid_shared_options_fail(
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        assign_population(footprint_frame(), population_frame(), **kwargs)


def test_existing_output_column_fails() -> None:
    footprint = footprint_frame()
    footprint["population"] = 0

    with pytest.raises(ValueError, match="footprint already has a column named"):
        assign_population(footprint, population_frame())


def test_public_parameters_require_data_frames() -> None:
    with pytest.raises(TypeError, match="footprint must be a pandas DataFrame"):
        assign_population([], population_frame())  # type: ignore[arg-type]
    with pytest.raises(
        TypeError,
        match="For a table footprint, population must also be a pandas DataFrame",
    ):
        assign_population(footprint_frame(), [])  # type: ignore[arg-type]
