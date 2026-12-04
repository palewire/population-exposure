"""Checks on the tables and column names that users pass in."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pandas.api.types import is_bool_dtype, is_numeric_dtype

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def normalize_columns(
    value: str | Sequence[str],
    *,
    parameter: str,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    """Check column names and return them as a tuple.

    Args:
        value: One column name or a sequence of column names.
        parameter: Name of the argument being checked, used in error messages.
        allow_empty: Whether an empty list of names is allowed.

    Returns:
        The column names as a tuple.

    Raises:
        ValueError: If no names are given (and that is not allowed), if any
            name is empty or is not text, or if a name appears twice.

    Examples:
        >>> normalize_columns("id", parameter="key")
        ('id',)
        >>> normalize_columns(["a", "b"], parameter="keys")
        ('a', 'b')
    """
    columns = (value,) if isinstance(value, str) else tuple(value)
    if not columns and not allow_empty:
        raise ValueError(f"{parameter} must name at least one column.")
    if any(not isinstance(column, str) or not column for column in columns):
        raise ValueError(f"{parameter} must contain non-empty column names.")
    if len(columns) != len(set(columns)):
        raise ValueError(f"{parameter} cannot contain duplicate column names.")
    return columns


def require_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    frame_name: str,
) -> None:
    """Check that a table has every column in a list.

    Args:
        frame: The table to check.
        columns: Column names that must be present.
        frame_name: Name of the table, used in error messages.

    Raises:
        ValueError: If any named column is missing from the table.

    Examples:
        >>> import pandas as pd
        >>> require_columns(pd.DataFrame({"a": [1]}), ["a"], frame_name="footprints")
    """
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        formatted = ", ".join(repr(column) for column in missing)
        raise ValueError(f"{frame_name} is missing required columns: {formatted}.")


def require_complete_keys(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    frame_name: str,
) -> None:
    """Reject missing values in key columns.

    Key columns are the columns used to match rows between two tables.

    Args:
        frame: The table to check.
        columns: Key columns that must not have missing values.
        frame_name: Name of the table, used in error messages.

    Raises:
        ValueError: If any key column contains a missing value.

    Examples:
        >>> import pandas as pd
        >>> require_complete_keys(pd.DataFrame({"a": [1]}), ["a"], frame_name="x")
    """
    if frame.loc[:, list(columns)].isna().any(axis=None):
        formatted = ", ".join(repr(column) for column in columns)
        raise ValueError(
            f"{frame_name} has missing values in key columns: {formatted}."
        )


def require_unique_keys(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    frame_name: str,
) -> None:
    """Reject rows that repeat the same key values.

    Args:
        frame: The table to check.
        columns: Key columns. Their values taken together must be different in every
            row.
        frame_name: Name of the table, used in error messages.

    Raises:
        ValueError: If two rows have the same key values.

    Examples:
        >>> import pandas as pd
        >>> require_unique_keys(pd.DataFrame({"a": [1, 2]}), ["a"], frame_name="x")
    """
    if frame.duplicated(subset=list(columns), keep=False).any():
        formatted = ", ".join(repr(column) for column in columns)
        raise ValueError(
            f"{frame_name} has repeated rows for key columns: {formatted}."
        )


def numeric_values(
    frame: pd.DataFrame,
    column: str,
    *,
    frame_name: str,
) -> np.ndarray:
    """Return a column of numbers as decimal numbers.

    Args:
        frame: The table holding the column.
        column: Name of the column to read.
        frame_name: Name of the table, used in error messages.

    Returns:
        The column values as an array of decimal numbers. An empty column gives an
        empty array.

    Raises:
        ValueError: If the column does not hold numbers. A True/False column does
            not count as numbers.

    Examples:
        >>> import pandas as pd
        >>> numeric_values(pd.DataFrame({"a": [1, 2]}), "a", frame_name="x")
        array([1., 2.])
    """
    series = frame[column]
    if series.empty:
        return np.array([], dtype=float)
    if is_bool_dtype(series.dtype) or not is_numeric_dtype(series.dtype):
        raise ValueError(f"{frame_name} column {column!r} must be numeric.")
    return series.to_numpy(dtype=float, na_value=np.nan)
