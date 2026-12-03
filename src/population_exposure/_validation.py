"""Input validation helpers."""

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
    """Return a validated tuple of column names.

    Args:
        value: One column name or a sequence of column names.
        parameter: Name of the caller's argument, used in error messages.
        allow_empty: Whether an empty sequence of names is acceptable.

    Returns:
        The column names as a tuple.

    Raises:
        ValueError: If no names are given (and that is not allowed), if any
            name is empty or not text, or if a name appears twice.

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
    """Require a frame to contain every named column.

    Args:
        frame: The table to check.
        columns: Column names that must be present.
        frame_name: Name of the table, used in error messages.

    Raises:
        ValueError: If any named column is missing from the table.

    Examples:
        >>> import pandas as pd
        >>> require_columns(pd.DataFrame({"a": [1]}), ["a"], frame_name="hazards")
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
    """Reject null values in join or grouping keys.

    Args:
        frame: The table to check.
        columns: Key columns that must have no missing values.
        frame_name: Name of the table, used in error messages.

    Raises:
        ValueError: If any key column contains a missing value.

    Examples:
        >>> import pandas as pd
        >>> require_complete_keys(pd.DataFrame({"a": [1]}), ["a"], frame_name="x")
    """
    if frame.loc[:, list(columns)].isna().any(axis=None):
        formatted = ", ".join(repr(column) for column in columns)
        raise ValueError(f"{frame_name} has null values in key columns: {formatted}.")


def require_unique_keys(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    frame_name: str,
) -> None:
    """Reject duplicate key combinations.

    Args:
        frame: The table to check.
        columns: Key columns whose combined values must be unique.
        frame_name: Name of the table, used in error messages.

    Raises:
        ValueError: If two rows share the same key values.

    Examples:
        >>> import pandas as pd
        >>> require_unique_keys(pd.DataFrame({"a": [1, 2]}), ["a"], frame_name="x")
    """
    if frame.duplicated(subset=list(columns), keep=False).any():
        formatted = ", ".join(repr(column) for column in columns)
        raise ValueError(
            f"{frame_name} has duplicate rows for key columns: {formatted}."
        )


def numeric_values(
    frame: pd.DataFrame,
    column: str,
    *,
    frame_name: str,
) -> np.ndarray:
    """Return a numeric column as float values.

    Args:
        frame: The table holding the column.
        column: Name of the column to read.
        frame_name: Name of the table, used in error messages.

    Returns:
        The column values as an array of floats. An empty column gives an
        empty array.

    Raises:
        ValueError: If the column is not numeric (true/false columns do not
            count as numeric).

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
