"""Check options and pick the code for each kind of hazard.

``assign_population`` builds one options object, asks ``pick_kind`` which kind
of hazard it was given, lets that kind check the options, and then lets it do
the work. The three kinds are a table, map shapes (vector) and a raster.

.. rubric:: Adding an option

Add one field to ``AssignmentOptions``. Then add its name to the
``applicable`` set of each kind that uses it. If some kinds reject it, add one
line to ``_RESTRICTED_OPTIONS`` with the wording for the error message. Nothing
else needs to change except the call to the worker function that uses it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from functools import singledispatch
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeVar, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.io import DatasetReader

from population_exposure._validation import (
    normalize_columns,
    numeric_values,
    require_columns,
    require_complete_keys,
    require_unique_keys,
)
from population_exposure.raster import RasterAssignment, assign_raster_population
from population_exposure.vector import assign_vector_population

if TYPE_CHECKING:
    from collections.abc import Sequence

    from population_exposure.grid import PopulationSource

_VECTOR_SUFFIXES = frozenset({".geojson", ".gpkg", ".json", ".shp"})
_RASTER_SUFFIXES = frozenset({".tif", ".tiff"})

_Hazard = TypeVar("_Hazard")

# Options that only some kinds of hazard use, in the order they are checked.
# Each entry holds the option name and who it applies to, as it appears in the
# error message "<name> applies only to <who>."
_RESTRICTED_OPTIONS = (
    ("antimeridian", "vector hazards"),
    ("allow_overlaps", "vector hazards"),
    ("keep_polygon_parts", "vector hazards"),
    ("allow_partial_coverage", "vector and raster hazards"),
    ("allow_missing_population_data", "vector and raster hazards"),
    ("allow_reprojection", "vector and raster hazards"),
    ("hazard_band", "raster hazards"),
)


@dataclass(frozen=True)
class AssignmentOptions:
    """Every keyword option of ``assign_population``, checked on creation.

    The values cannot be changed after the object is made. Creating one with a
    value of the wrong type or an unusable value raises an error right away.

    Attributes:
        cell_columns: One key column, or a sequence of key columns, used only
            for table hazards.
        population_column: Name of the population column to add.
        antimeridian: ``"error"`` or ``"split"``. Vector hazards only.
        allow_overlaps: True to allow overlapping vector polygons.
        keep_polygon_parts: True to keep only the polygon parts of collections.
        allow_reprojection: True to allow converting to a different CRS.
        allow_partial_coverage: True to allow hazards that are only partly
            covered.
        allow_missing_population_data: True to allow hazards the population
            raster has no values for.
        hazard_band: A one-based band number, or None.
        conservation_tolerance: The allowed difference as a share of the
            total, or None to use the default.

    Raises:
        TypeError: If a flag is not True or False, or a band number is not a
            whole number.
        ValueError: If the column name, the antimeridian choice or the
            tolerance cannot be used.

    Examples:
        >>> AssignmentOptions().population_column
        'population'
        >>> AssignmentOptions(allow_overlaps=1)
        Traceback (most recent call last):
        ...
        TypeError: allow_overlaps must be a boolean (True or False).
    """

    cell_columns: str | Sequence[str] = ("longitude", "latitude")
    population_column: str = "population"
    antimeridian: Literal["error", "split"] = "error"
    allow_overlaps: bool = False
    keep_polygon_parts: bool = False
    allow_reprojection: bool = False
    allow_partial_coverage: bool = False
    allow_missing_population_data: bool = False
    hazard_band: int | None = None
    conservation_tolerance: float | None = None

    def __post_init__(self) -> None:
        """Check every value, raising the first problem found.

        Returns:
            None.

        Raises:
            TypeError: If a flag is not True or False, or a band number is not
                a whole number.
            ValueError: If the column name, the antimeridian choice or the
                tolerance cannot be used.

        Examples:
            >>> AssignmentOptions(antimeridian="wrap")
            Traceback (most recent call last):
            ...
            ValueError: antimeridian must be 'error' or 'split'.
        """
        if not isinstance(self.population_column, str) or not self.population_column:
            raise ValueError(
                "population_column must be a column name that is not empty."
            )
        if not isinstance(self.antimeridian, str) or self.antimeridian not in {
            "error",
            "split",
        }:
            raise ValueError("antimeridian must be 'error' or 'split'.")
        for field in fields(self):
            if field.type == "bool" and not isinstance(getattr(self, field.name), bool):
                raise TypeError(f"{field.name} must be a boolean (True or False).")
        band = self.hazard_band
        if band is not None and (isinstance(band, bool) or not isinstance(band, int)):
            raise TypeError("hazard_band must be a whole band number or None.")
        tolerance = self.conservation_tolerance
        if tolerance is not None and (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError(
                "conservation_tolerance must be a real number of zero or more."
            )

    def turned_on(self, name: str) -> bool:
        """Tell whether an option differs from its default.

        Args:
            name: Name of one of the options.

        Returns:
            True if the option has been set to something other than its
            default value.

        Examples:
            >>> AssignmentOptions(allow_overlaps=True).turned_on("allow_overlaps")
            True
            >>> AssignmentOptions().turned_on("allow_overlaps")
            False
        """
        default = next(field.default for field in fields(self) if field.name == name)
        return bool(getattr(self, name) != default)


class _Kind(ABC, Generic[_Hazard]):
    """Shared behavior of the three kinds of hazard.

    A kind knows which population it accepts, which options apply to it, and
    how to run the assignment by calling the worker function for its type.

    Attributes:
        applicable: Names of the options this kind uses.
        population_is_table: True if this kind needs a population table, False
            if it needs a population raster.
        population_message: Error text used when the population is the wrong
            type.
        hazard: The hazard this kind will assign population to.
    """

    applicable: ClassVar[frozenset[str]]
    population_is_table: ClassVar[bool] = False
    population_message: ClassVar[str]

    def __init__(self, hazard: _Hazard) -> None:
        """Hold on to the hazard.

        Args:
            hazard: The hazard to assign population to.

        Examples:
            >>> _TableKind(pd.DataFrame()).hazard.empty
            True
        """
        self.hazard = hazard

    def run(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> pd.DataFrame | gpd.GeoDataFrame | RasterAssignment:
        """Check the population and the options, then add population.

        Args:
            population: The population given to ``assign_population``.
            options: The options given to ``assign_population``.

        Returns:
            The hazard with population added. A ``TypeError`` is raised if the
            population is the wrong type for this kind, and a ``ValueError``
            if an option that this kind does not use is turned on.

        Examples:
            >>> hazard = pd.DataFrame({"cell": ["A"]})
            >>> population = pd.DataFrame({"cell": ["A"], "population": [10.0]})
            >>> options = AssignmentOptions(cell_columns="cell")
            >>> _TableKind(hazard).run(population, options)["population"].tolist()
            [10.0]
        """
        self.check_population(population)
        self.check_options(options)
        return self.assign(population, options)

    def check_population(self, population: object) -> None:
        """Make sure the population is a table or a raster, as this kind needs.

        Args:
            population: The population given to ``assign_population``.

        Returns:
            None.

        Raises:
            TypeError: If a table was given where a raster is needed, or the
                other way around.

        Examples:
            >>> _VectorKind(Path("shapes.gpkg")).check_population(pd.DataFrame())
            Traceback (most recent call last):
            ...
            TypeError: Vector hazards require a population raster, not a table.
        """
        if isinstance(population, pd.DataFrame) != self.population_is_table:
            raise TypeError(self.population_message)

    def check_options(self, options: AssignmentOptions) -> None:
        """Reject any option that is turned on but does not apply to this kind.

        Args:
            options: The options given to ``assign_population``.

        Returns:
            None.

        Raises:
            ValueError: If an option that this kind does not use is turned on.

        Examples:
            >>> kind = _RasterKind(Path("grid.tif"))
            >>> kind.check_options(AssignmentOptions(allow_overlaps=True))
            Traceback (most recent call last):
            ...
            ValueError: allow_overlaps applies only to vector hazards.
        """
        for name, who in _RESTRICTED_OPTIONS:
            if name not in self.applicable and options.turned_on(name):
                raise ValueError(f"{name} applies only to {who}.")

    @abstractmethod
    def assign(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> pd.DataFrame | gpd.GeoDataFrame | RasterAssignment:
        """Add population to the hazard, after the checks have passed.

        Args:
            population: The population given to ``assign_population``.
            options: The options given to ``assign_population``.

        Returns:
            The hazard with population added.
        """


class _TableKind(_Kind[pd.DataFrame]):
    """A plain table of hazard rows, matched to population by key values."""

    applicable = frozenset({"cell_columns", "population_column"})
    population_is_table = True
    population_message = (
        "For a table hazard, population must also be a pandas DataFrame."
    )

    def assign(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> pd.DataFrame:
        """Add population to table rows by matching exact key values.

        Args:
            population: A pandas table of population values.
            options: The options given to ``assign_population``.

        Returns:
            The hazard table with the population column added.

        Examples:
            >>> hazard = pd.DataFrame({"cell": ["A"]})
            >>> population = pd.DataFrame({"cell": ["A"], "population": [10.0]})
            >>> options = AssignmentOptions(cell_columns="cell")
            >>> _TableKind(hazard).assign(population, options)["population"].tolist()
            [10.0]
        """
        return _assign_tabular_population(
            self.hazard,
            cast("pd.DataFrame", population),
            cell_columns=options.cell_columns,
            population_column=options.population_column,
        )


class _VectorKind(_Kind[gpd.GeoDataFrame | Path]):
    """Map shapes, given as a GeoDataFrame or the path of a vector file."""

    applicable = frozenset(
        {
            "population_column",
            "antimeridian",
            "allow_overlaps",
            "keep_polygon_parts",
            "allow_reprojection",
            "allow_partial_coverage",
            "allow_missing_population_data",
        }
    )
    population_message = "Vector hazards require a population raster, not a table."

    def assign(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> gpd.GeoDataFrame:
        """Add population to map shapes.

        Args:
            population: A population raster, grid or catalog choice.
            options: The options given to ``assign_population``.

        Returns:
            A GeoDataFrame with the population column added.

        Examples:
            >>> _VectorKind.applicable >= {"antimeridian", "allow_overlaps"}
            True
        """
        return assign_vector_population(
            self.hazard,
            cast("PopulationSource", population),
            population_column=options.population_column,
            antimeridian=options.antimeridian,
            allow_overlaps=options.allow_overlaps,
            keep_polygon_parts=options.keep_polygon_parts,
            allow_reprojection=options.allow_reprojection,
            allow_partial_coverage=options.allow_partial_coverage,
            allow_missing_population_data=options.allow_missing_population_data,
        )


class _RasterKind(_Kind[DatasetReader | Path]):
    """A raster, given as an open reader or the path of a GeoTIFF."""

    applicable = frozenset(
        {
            "population_column",
            "hazard_band",
            "conservation_tolerance",
            "allow_reprojection",
            "allow_partial_coverage",
            "allow_missing_population_data",
        }
    )
    population_message = "Raster hazards require a population raster, not a table."

    def assign(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> RasterAssignment:
        """Add population to the cells of a raster.

        Args:
            population: A population raster, grid or catalog choice.
            options: The options given to ``assign_population``.

        Returns:
            A ``RasterAssignment`` with the population on the hazard grid.

        Examples:
            >>> _RasterKind.applicable >= {"hazard_band", "conservation_tolerance"}
            True
        """
        return assign_raster_population(
            self.hazard,
            cast("PopulationSource", population),
            population_column=options.population_column,
            hazard_band=options.hazard_band,
            conservation_tolerance=options.conservation_tolerance,
            allow_reprojection=options.allow_reprojection,
            allow_partial_coverage=options.allow_partial_coverage,
            allow_missing_population_data=options.allow_missing_population_data,
        )


@singledispatch
def pick_kind(hazard: object) -> _Kind[Any]:
    """Choose the kind of hazard that matches what was passed in.

    The choice is made by the type of the hazard, so the order of the handlers
    below does not matter. A GeoDataFrame is also a pandas table, and it is
    sent to the map-shape kind because that type is the more specific one.

    Args:
        hazard: A pandas table, a GeoDataFrame, a path to a vector file or a
            GeoTIFF, or an open Rasterio reader.

    Returns:
        The kind that will handle this hazard. A path that does not point to
        a file, or that has an unsupported ending, raises a ``ValueError``.

    Raises:
        TypeError: If the hazard is not one of the supported types.

    Examples:
        >>> type(pick_kind(pd.DataFrame())).__name__
        '_TableKind'
        >>> pick_kind(42)
        Traceback (most recent call last):
        ...
        TypeError: hazard must be a pandas DataFrame, a GeoDataFrame, a path to a vector file, a path to a GeoTIFF, or an open Rasterio DatasetReader.
    """
    raise TypeError(
        "hazard must be a pandas DataFrame, a GeoDataFrame, a path to a vector "
        "file, a path to a GeoTIFF, or an open Rasterio DatasetReader."
    )


@pick_kind.register(pd.DataFrame)
def _pick_table(hazard: pd.DataFrame) -> _Kind[Any]:
    """Pick the table kind.

    A table that is also a file path (an unusual mix) is treated as a path,
    as it always has been.

    Args:
        hazard: A pandas table.

    Returns:
        A table kind holding the hazard.

    Examples:
        >>> type(_pick_table(pd.DataFrame())).__name__
        '_TableKind'
    """
    if isinstance(hazard, PathLike):
        return _pick_path(hazard)
    return _TableKind(hazard)


@pick_kind.register(gpd.GeoDataFrame)
def _pick_vector_frame(hazard: gpd.GeoDataFrame) -> _Kind[Any]:
    """Pick the map-shape kind.

    Args:
        hazard: A GeoDataFrame.

    Returns:
        A map-shape kind holding the hazard.

    Examples:
        >>> type(_pick_vector_frame(gpd.GeoDataFrame())).__name__
        '_VectorKind'
    """
    return _VectorKind(hazard)


@pick_kind.register(DatasetReader)
def _pick_raster_reader(hazard: DatasetReader) -> _Kind[Any]:
    """Pick the raster kind for an open reader.

    Args:
        hazard: An open Rasterio reader.

    Returns:
        A raster kind holding the reader.
    """
    return _RasterKind(hazard)


@pick_kind.register(str)
@pick_kind.register(PathLike)
def _pick_path(hazard: str | PathLike[str]) -> _Kind[Any]:
    """Pick the map-shape or raster kind from the ending of a file name.

    Args:
        hazard: A path to a vector file or a GeoTIFF.

    Returns:
        A map-shape or raster kind holding the path.

    Raises:
        ValueError: If the path does not point to a file, or the ending is not
            supported.

    Examples:
        >>> _pick_path(__file__)
        Traceback (most recent call last):
        ...
        ValueError: The hazard file must end in one of these: .geojson, .gpkg, .json, .shp, .tif, .tiff. Got '.py'.
    """
    path = _existing_path(hazard, parameter="hazard")
    suffix = path.suffix.lower()
    if suffix in _VECTOR_SUFFIXES:
        return _VectorKind(path)
    if suffix in _RASTER_SUFFIXES:
        return _RasterKind(path)
    supported = ", ".join(sorted(_VECTOR_SUFFIXES | _RASTER_SUFFIXES))
    raise ValueError(
        f"The hazard file must end in one of these: {supported}. Got {suffix!r}."
    )


def _assign_tabular_population(
    hazard: pd.DataFrame,
    population: pd.DataFrame,
    *,
    cell_columns: str | Sequence[str],
    population_column: str,
) -> pd.DataFrame:
    """Add population to table hazard rows by matching exact key values.

    Args:
        hazard: Table of hazard rows. Each row has key values.
        population: Table of population values. It has the same key columns.
        cell_columns: One key column, or a sequence of key columns, shared by
            both tables.
        population_column: Name of the population column to read from the
            population table and add to the hazard table.

    Returns:
        The hazard rows, in their original order, with the population column
        added.

    Raises:
        ValueError: If the population column is also a key column, a column is
            missing, a key is empty or repeated, a population value is not a
            normal number of zero or more, or a hazard row has no matching
            population row.

    Examples:
        >>> import pandas as pd
        >>> hazard = pd.DataFrame({"cell": ["A"]})
        >>> population = pd.DataFrame({"cell": ["A"], "population": [10.0]})
        >>> _assign_tabular_population(
        ...     hazard, population, cell_columns="cell", population_column="population"
        ... )["population"].tolist()
        [10.0]
    """
    cells = normalize_columns(cell_columns, parameter="cell_columns")
    if population_column in cells:
        raise ValueError("population_column cannot also be one of the cell_columns.")

    require_columns(hazard, cells, frame_name="hazard")
    require_columns(population, (*cells, population_column), frame_name="population")
    _require_new_population_column(hazard, population_column)

    require_complete_keys(hazard, cells, frame_name="hazard")
    require_complete_keys(population, cells, frame_name="population")
    require_unique_keys(hazard, cells, frame_name="hazard")
    require_unique_keys(population, cells, frame_name="population")

    population_values = numeric_values(
        population,
        population_column,
        frame_name="population",
    )
    if not np.isfinite(population_values).all():
        raise ValueError("Population values must be real numbers, not infinity or NaN.")
    if (population_values < 0).any():
        raise ValueError("Population values cannot be negative.")

    cell_aliases = tuple(f"__cell_{index}" for index in range(len(cells)))
    hazard_keys = hazard.loc[:, list(cells)].rename(
        columns=dict(zip(cells, cell_aliases, strict=True))
    )
    hazard_keys["__row_order"] = np.arange(len(hazard), dtype=np.int64)

    population_work = population.loc[:, list(cells)].rename(
        columns=dict(zip(cells, cell_aliases, strict=True))
    )
    population_work["__population"] = population_values

    assigned = hazard_keys.merge(
        population_work,
        how="left",
        on=list(cell_aliases),
        sort=False,
        validate="one_to_one",
        indicator="__match",
    ).sort_values("__row_order", kind="stable")
    unmatched = assigned["__match"].eq("left_only")
    if unmatched.any():
        count = int(unmatched.sum())
        noun = "row" if count == 1 else "rows"
        raise ValueError(
            f"{count} hazard {noun} had no population row with the same key values."
        )

    result = hazard.copy(deep=False)
    result[population_column] = assigned["__population"].to_numpy(dtype=float)
    return result


def _existing_path(value: str | PathLike[str], *, parameter: str) -> Path:
    """Check that a path points to an existing file and return it.

    Args:
        value: Path to a file.
        parameter: Name of the caller's argument, used in error messages.

    Returns:
        The same path, as a path object.

    Raises:
        ValueError: If the path does not exist or is not a file.

    Examples:
        >>> _existing_path(__file__, parameter="hazard").name
        '_assignment_kinds.py'
    """
    path = Path(value)
    if not path.is_file():
        raise ValueError(
            f"The {parameter} path does not exist or is not a file: {path}."
        )
    return path


def _require_new_population_column(
    hazard: pd.DataFrame,
    population_column: str,
) -> None:
    """Make sure the new population column will not overwrite a hazard column.

    Args:
        hazard: Table of hazard rows.
        population_column: Name of the column that will be added.

    Raises:
        ValueError: If the hazard table already has a column with this name.

    Examples:
        >>> import pandas as pd
        >>> _require_new_population_column(pd.DataFrame({"a": [1]}), "population")
    """
    if population_column in hazard.columns:
        raise ValueError(
            f"hazard already has a column named {population_column!r}. "
            "Choose a different population_column."
        )
