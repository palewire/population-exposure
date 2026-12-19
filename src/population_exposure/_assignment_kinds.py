"""Check options and pick the code for each kind of footprint.

``assign_population`` builds one options object, asks ``_pick_kind`` which kind
of footprint it was given, lets that kind check the options, and then lets it do
the work. The two kinds are map shapes (vector) and a raster.

.. rubric:: Adding an option

To add an option:

1. Add one field to ``AssignmentOptions`` with ``_option(...)``. That one line
   holds the default, the kinds of footprint it applies to (its ``Scope``) and
   how to check its value. The rule that rejects an option on the wrong kind,
   and the wording of its error message, are built from the scope.
2. Add the keyword to the public ``assign_population`` function in
   ``assignment.py``: to the real signature, to each of the four overload
   signatures, to the ``Args`` section of its docstring, and to the
   ``AssignmentOptions(...)`` call in its body.
3. Pass the value on in the ``assign`` method of each kind that uses it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields
from enum import Flag, auto
from functools import singledispatch
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.io import DatasetReader

from population_exposure.raster import assign_raster_population
from population_exposure.vector import assign_vector_population

if TYPE_CHECKING:
    from collections.abc import Callable

    from population_exposure.grid import PopulationSource


class Scope(Flag):
    """The kinds of footprint that an option applies to.

    Scopes can be combined, so ``Scope.VECTOR | Scope.RASTER`` means "map
    shapes and rasters".

    Examples:
        >>> (Scope.VECTOR | Scope.RASTER).describe()
        'vector and raster footprints'
        >>> Scope.RASTER.describe()
        'raster footprints'
        >>> bool(Scope.VECTOR & Scope.RASTER)
        False
    """

    VECTOR = auto()
    RASTER = auto()

    def describe(self) -> str:
        """Name the kinds in this scope in plain words.

        Returns:
            Text such as ``"vector footprints"`` or ``"vector and raster
            footprints"``, ready to use in an error message.

        Examples:
            >>> Scope.VECTOR.describe()
            'vector footprints'
            >>> (Scope.VECTOR | Scope.RASTER).describe()
            'vector and raster footprints'
        """
        names = [str(member.name).lower() for member in Scope if member in self]
        if len(names) > 1:
            return f"{', '.join(names[:-1])} and {names[-1]} footprints"
        return f"{names[0]} footprints"


def _check_column_name(name: str, value: object) -> None:
    """Make sure a value is a column name that is not empty.

    Args:
        name: Name of the option, used in the error message.
        value: The value to check.

    Raises:
        ValueError: If the value is not a non-empty string.

    Examples:
        >>> _check_column_name("population_column", "population")
        >>> _check_column_name("population_column", "")
        Traceback (most recent call last):
        ...
        ValueError: population_column must be a column name that is not empty.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a column name that is not empty.")


def _check_antimeridian(name: str, value: object) -> None:
    """Make sure the antimeridian choice is ``"error"`` or ``"split"``.

    Args:
        name: Name of the option, used in the error message.
        value: The value to check.

    Raises:
        ValueError: If the value is anything else.

    Examples:
        >>> _check_antimeridian("antimeridian", "split")
        >>> _check_antimeridian("antimeridian", "wrap")
        Traceback (most recent call last):
        ...
        ValueError: antimeridian must be 'error' or 'split'.
    """
    if not isinstance(value, str) or value not in {"error", "split"}:
        raise ValueError(f"{name} must be 'error' or 'split'.")


def _check_flag(name: str, value: object) -> None:
    """Make sure a value is exactly True or False.

    Args:
        name: Name of the option, used in the error message.
        value: The value to check.

    Raises:
        TypeError: If the value is not a boolean. Numbers such as 1 do not
            count.

    Examples:
        >>> _check_flag("allow_overlaps", True)
        >>> _check_flag("allow_overlaps", 1)
        Traceback (most recent call last):
        ...
        TypeError: allow_overlaps must be a boolean (True or False).
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean (True or False).")


def _check_band(name: str, value: object) -> None:
    """Make sure a band number is a whole number or None.

    Args:
        name: Name of the option, used in the error message.
        value: The value to check.

    Raises:
        TypeError: If the value is neither None nor a whole number. True and
            False do not count.

    Examples:
        >>> _check_band("footprint_band", 2)
        >>> _check_band("footprint_band", 1.5)
        Traceback (most recent call last):
        ...
        TypeError: footprint_band must be a whole band number or None.
    """
    if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
        raise TypeError(f"{name} must be a whole band number or None.")


def _check_tolerance(name: str, value: object) -> None:
    """Make sure a tolerance is a real number of zero or more, or None.

    Args:
        name: Name of the option, used in the error message.
        value: The value to check.

    Raises:
        ValueError: If the value is not a finite number of zero or more.
            True and False do not count.

    Examples:
        >>> _check_tolerance("conservation_tolerance", 0.001)
        >>> _check_tolerance("conservation_tolerance", -1)
        Traceback (most recent call last):
        ...
        ValueError: conservation_tolerance must be a real number of zero or more.
    """
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a real number of zero or more.")


def _option[Value](
    default: Value,
    scope: Scope,
    check: Callable[[str, object], None] | None = None,
    *,
    rejected_late: bool = False,
) -> Value:
    """Declare one option of ``AssignmentOptions`` in a single place.

    Args:
        default: The value used when the caller does not give one.
        scope: The kinds of footprint the option applies to.
        check: A function that takes the option name and a value and raises
            an error if the value cannot be used. None for no check.
        rejected_late: True if, when several options do not apply, this one
            is reported after the others. This keeps the order of the
            messages the same as it has always been.

    Returns:
        A dataclass field that carries the default and the facts above.

    Examples:
        >>> _option(False, Scope.VECTOR, _check_flag).metadata["scope"]
        <Scope.VECTOR: 1>
    """
    return field(
        default=default,
        metadata={
            "scope": scope,
            "check": check,
            "rejected_late": rejected_late,
        },
    )


@dataclass(frozen=True)
class AssignmentOptions:
    """Every keyword option of ``assign_population``, checked on creation.

    The values cannot be changed after the object is made. Creating one with a
    value of the wrong type or an unusable value raises an error right away.
    The fields are checked in the order they are listed here. Each one is
    declared once with ``_option``, which holds its default, the kinds of
    footprint it applies to and how to check it.

    Attributes:
        population_column: Name of the population column to add.
        antimeridian: ``"error"`` or ``"split"``. Vector footprints only.
        allow_overlaps: True to allow overlapping vector polygons.
        allow_reprojection: True to allow converting to a different CRS.
        allow_partial_coverage: True to allow footprints that are only partly
            covered.
        allow_missing_population_data: True to allow footprints the population
            has no values for. Vector features then get NaN.
        footprint_band: A one-based band number, or None. Raster footprints only.
        conservation_tolerance: The allowed difference as a share of the
            total, or None to use the default. Raster footprints only.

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

    population_column: str = _option(
        "population", Scope.VECTOR | Scope.RASTER, _check_column_name
    )
    antimeridian: Literal["error", "split"] = _option(
        "error", Scope.VECTOR, _check_antimeridian
    )
    allow_overlaps: bool = _option(False, Scope.VECTOR, _check_flag)
    allow_reprojection: bool = _option(
        False, Scope.VECTOR | Scope.RASTER, _check_flag, rejected_late=True
    )
    allow_partial_coverage: bool = _option(
        False, Scope.VECTOR | Scope.RASTER, _check_flag
    )
    allow_missing_population_data: bool = _option(
        False, Scope.VECTOR | Scope.RASTER, _check_flag
    )
    footprint_band: int | None = _option(
        None, Scope.RASTER, _check_band, rejected_late=True
    )
    conservation_tolerance: float | None = _option(None, Scope.RASTER, _check_tolerance)

    def __post_init__(self) -> None:
        """Check every value, raising the first problem found.

        Returns:
            None. A ``TypeError`` or ``ValueError`` is raised by the check of
            the first field that has a value that cannot be used.

        Examples:
            >>> AssignmentOptions(antimeridian="wrap")
            Traceback (most recent call last):
            ...
            ValueError: antimeridian must be 'error' or 'split'.
        """
        for item in fields(self):
            check = item.metadata["check"]
            if check is not None:
                check(item.name, getattr(self, item.name))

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
            >>> AssignmentOptions(population_column="people").turned_on(
            ...     "population_column"
            ... )
            True
        """
        value = getattr(self, name)
        default = _DEFAULTS[name]
        if default is None:
            # An identity check, so an odd value that claims to equal None
            # still counts as set.
            return value is not None
        # A value of another type, such as a NumPy array of column names, is set
        # without being compared, since comparing it could give an array back.
        return not (type(value) is type(default) and bool(value == default))


_DEFAULTS = {item.name: item.default for item in fields(AssignmentOptions)}


@dataclass(frozen=True)
class _Kind(ABC):
    """Shared behavior of the two kinds of footprint.

    A kind knows which population it accepts, which options apply to it, and
    how to run the assignment by calling the worker function for its type.
    Each subclass is a frozen dataclass with a ``footprint`` field.

    Attributes:
        scope: The scope that options must overlap with to apply to this kind.
        population_message: Error text used when the population is the wrong
            type.
    """

    scope: ClassVar[Scope]
    population_message: ClassVar[str]

    def run(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> gpd.GeoDataFrame | xr.Dataset:
        """Check the population and the options, then add population.

        Args:
            population: The population given to ``assign_population``.
            options: The options given to ``assign_population``.

        Returns:
            The footprint with population added. A ``TypeError`` is raised if the
            population is the wrong type for this kind, and a ``ValueError``
            if an option that this kind does not use is turned on.

        Examples:
            >>> kind = _RasterKind(Path("grid.tif"))
            >>> kind.run(pd.DataFrame(), AssignmentOptions())
            Traceback (most recent call last):
            ...
            TypeError: Raster footprints require a population raster, not a table.
        """
        self.check_population(population)
        self.check_options(options)
        return self.assign(population, options)

    def check_population(self, population: object) -> None:
        """Make sure the population is a raster and not a table.

        Args:
            population: The population given to ``assign_population``.

        Returns:
            None.

        Raises:
            TypeError: If a table was given where a raster is needed.

        Examples:
            >>> _VectorKind(gpd.GeoDataFrame()).check_population(pd.DataFrame())
            Traceback (most recent call last):
            ...
            TypeError: Vector footprints require a population raster, not a table.
        """
        if isinstance(population, pd.DataFrame):
            raise TypeError(self.population_message)

    def check_options(self, options: AssignmentOptions) -> None:
        """Reject any option that is turned on but does not apply to this kind.

        The options are looked at in the order they are listed on
        ``AssignmentOptions``, except that the options marked as rejected late
        come last. The first problem is reported.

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
            ValueError: allow_overlaps applies only to vector footprints.
        """
        in_order = sorted(fields(options), key=lambda f: f.metadata["rejected_late"])
        for item in in_order:
            option_scope = item.metadata["scope"]
            if option_scope & self.scope:
                continue
            if options.turned_on(item.name):
                raise ValueError(
                    f"{item.name} applies only to {option_scope.describe()}."
                )

    @abstractmethod
    def assign(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> gpd.GeoDataFrame | xr.Dataset:
        """Add population to the footprint, after the checks have passed.

        Args:
            population: The population given to ``assign_population``.
            options: The options given to ``assign_population``.

        Returns:
            The footprint with population added.
        """


@dataclass(frozen=True)
class _VectorKind(_Kind):
    """Map shapes, given as a GeoDataFrame.

    Attributes:
        footprint: The GeoDataFrame.
    """

    footprint: gpd.GeoDataFrame
    scope = Scope.VECTOR
    population_message = "Vector footprints require a population raster, not a table."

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
            >>> shapes = gpd.GeoDataFrame(geometry=[])
            >>> _VectorKind(shapes).scope.name
            'VECTOR'
        """
        return assign_vector_population(
            self.footprint,
            cast("PopulationSource", population),
            population_column=options.population_column,
            antimeridian=options.antimeridian,
            allow_overlaps=options.allow_overlaps,
            allow_reprojection=options.allow_reprojection,
            allow_partial_coverage=options.allow_partial_coverage,
            allow_missing_population_data=options.allow_missing_population_data,
        )


@dataclass(frozen=True)
class _RasterKind(_Kind):
    """A raster, given as an open reader, the path of a GeoTIFF, or a DataArray.

    Attributes:
        footprint: The open reader, the path of the GeoTIFF, or an xarray
            DataArray.
        suffixes: File endings that mean a path is a raster file.
    """

    footprint: DatasetReader | Path | xr.DataArray
    scope = Scope.RASTER
    suffixes: ClassVar[frozenset[str]] = frozenset({".tif", ".tiff"})
    population_message = "Raster footprints require a population raster, not a table."

    def assign(
        self,
        population: pd.DataFrame | PopulationSource,
        options: AssignmentOptions,
    ) -> xr.Dataset:
        """Add population to the cells of a raster.

        Args:
            population: A population raster, grid or catalog choice.
            options: The options given to ``assign_population``.

        Returns:
            An xarray ``Dataset`` with the footprint and the population on the
            footprint grid.

        Examples:
            >>> ".tif" in _RasterKind.suffixes
            True
        """
        return assign_raster_population(
            self.footprint,
            cast("PopulationSource", population),
            population_column=options.population_column,
            footprint_band=options.footprint_band,
            conservation_tolerance=options.conservation_tolerance,
            allow_reprojection=options.allow_reprojection,
            allow_partial_coverage=options.allow_partial_coverage,
            allow_missing_population_data=options.allow_missing_population_data,
        )


@singledispatch
def _pick_kind(footprint: object) -> _Kind:
    """Choose the kind of footprint that matches what was passed in.

    The choice is made by the type of the footprint, so the order of the handlers
    below does not matter. A GeoDataFrame is also a pandas table, and it is
    sent to the map-shape kind because that type is the more specific one. A
    plain table is refused.

    Args:
        footprint: A GeoDataFrame, a path to a GeoTIFF, an open Rasterio
            reader, or an xarray DataArray.

    Returns:
        The kind that will handle this footprint. A path that does not point to
        a file, or that does not end in ``.tif`` or ``.tiff``, raises a
        ``ValueError``.

    Raises:
        TypeError: If the footprint is not one of the supported types.

    Examples:
        >>> type(_pick_kind(gpd.GeoDataFrame())).__name__
        '_VectorKind'
        >>> _pick_kind(42)
        Traceback (most recent call last):
        ...
        TypeError: footprint must be a GeoDataFrame, a path to a GeoTIFF, an open Rasterio DatasetReader, or an xarray DataArray.
    """
    # Dispatch goes by ``footprint.__class__``, which a path wrapper may point
    # at some other type. Anything that still acts as a path is read as a path.
    if isinstance(footprint, (str, PathLike)):
        return _pick_path(footprint)
    raise TypeError(
        "footprint must be a GeoDataFrame, a path to a GeoTIFF, "
        "an open Rasterio DatasetReader, or an xarray DataArray."
    )


@_pick_kind.register(pd.DataFrame)
def _reject_table(footprint: pd.DataFrame) -> _Kind:
    """Refuse a plain table, and say what to do instead.

    A table that is also a file path (an unusual mix) is treated as a path.

    Args:
        footprint: A pandas table.

    Returns:
        Nothing for a plain table. A table that is also a path goes to the
        raster kind.

    Raises:
        TypeError: If the footprint is a plain table.

    Examples:
        >>> _reject_table(pd.DataFrame())
        Traceback (most recent call last):
        ...
        TypeError: assign_population does not accept a plain table. To add population to a table of grid cells, merge it with the output of sum_population_to_grid(). See the documentation for an example.
    """
    if isinstance(footprint, PathLike):
        return _pick_path(footprint)
    raise TypeError(
        "assign_population does not accept a plain table. To add population to "
        "a table of grid cells, merge it with the output of "
        "sum_population_to_grid(). See the documentation for an example."
    )


@_pick_kind.register(gpd.GeoDataFrame)
def _pick_vector_frame(footprint: gpd.GeoDataFrame) -> _Kind:
    """Pick the map-shape kind.

    Args:
        footprint: A GeoDataFrame.

    Returns:
        A map-shape kind holding the footprint.

    Examples:
        >>> type(_pick_vector_frame(gpd.GeoDataFrame())).__name__
        '_VectorKind'
    """
    return _VectorKind(footprint)


@_pick_kind.register(DatasetReader)
def _pick_raster_reader(footprint: DatasetReader) -> _Kind:
    """Pick the raster kind for an open reader.

    Args:
        footprint: An open Rasterio reader.

    Returns:
        A raster kind holding the reader.
    """
    return _RasterKind(footprint)


@_pick_kind.register(xr.DataArray)
def _pick_data_array(footprint: xr.DataArray) -> _Kind:
    """Pick the raster kind for an xarray DataArray.

    The array is checked later, when the raster is opened.

    Args:
        footprint: A two-dimensional DataArray.

    Returns:
        A raster kind holding the array.

    Examples:
        >>> type(_pick_data_array(xr.DataArray([[1.0]]))).__name__
        '_RasterKind'
    """
    return _RasterKind(footprint)


@_pick_kind.register(xr.Dataset)
def _pick_xarray_dataset(footprint: xr.Dataset) -> _Kind:
    """Refuse an xarray Dataset, which may hold several layers.

    Args:
        footprint: An xarray Dataset.

    Returns:
        Nothing. It always raises.

    Raises:
        TypeError: Always, naming the layers to choose from.

    Examples:
        >>> _pick_xarray_dataset(xr.Dataset({"depth": (("y", "x"), [[1.0]])}))
        Traceback (most recent call last):
        ...
        TypeError: footprint is an xarray Dataset, which can hold several layers, so it is unclear which one is the footprint. Pass one layer as a DataArray, for example footprint['depth']. Its layers are: 'depth'.
    """
    # Keep the names as they are, so a name such as 1 is shown as 1, the key
    # that works, not as the text '1'.
    names = list(footprint.data_vars)
    example = names[0] if names else "name"
    listed = ", ".join(repr(name) for name in names) or "none"
    raise TypeError(
        "footprint is an xarray Dataset, which can hold several layers, so it is "
        "unclear which one is the footprint. Pass one layer as a DataArray, for "
        f"example footprint[{example!r}]. Its layers are: {listed}."
    )


@_pick_kind.register(str)
@_pick_kind.register(PathLike)
def _pick_path(footprint: str | PathLike[str]) -> _Kind:
    """Pick the raster kind for the path of a GeoTIFF.

    Only GeoTIFF paths are accepted. The library does not guess how to open any
    other file. Shapes must be loaded first, for example with
    ``geopandas.read_file``, and the result passed in.

    Args:
        footprint: A path to a GeoTIFF.

    Returns:
        A raster kind holding the path.

    Raises:
        ValueError: If the path does not point to a file, or does not end in
            ``.tif`` or ``.tiff``.

    Examples:
        >>> _pick_path(__file__)
        Traceback (most recent call last):
        ...
        ValueError: A footprint path must be a GeoTIFF ending in .tif or .tiff. Got '.py'. To use map shapes, load the file with geopandas.read_file and pass the GeoDataFrame.
    """
    # A map-shape table or an open reader that is also a path (an unusual mix)
    # is still a table or a reader, the same order the checks always had.
    if isinstance(footprint, gpd.GeoDataFrame):
        return _VectorKind(footprint)
    if isinstance(footprint, DatasetReader):
        return _RasterKind(footprint)
    path = _existing_path(footprint, parameter="footprint")
    suffix = path.suffix.lower()
    if suffix not in _RasterKind.suffixes:
        raise ValueError(
            "A footprint path must be a GeoTIFF ending in .tif or .tiff. "
            f"Got {suffix!r}. To use map shapes, load the file with "
            "geopandas.read_file and pass the GeoDataFrame."
        )
    return _RasterKind(path)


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
        >>> _existing_path(__file__, parameter="footprint").name
        '_assignment_kinds.py'
    """
    path = Path(value)
    if not path.is_file():
        raise ValueError(
            f"The {parameter} path does not exist or is not a file: {path}."
        )
    return path
