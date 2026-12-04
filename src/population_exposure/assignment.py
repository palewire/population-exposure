"""Add population to table, vector and raster hazards.

The main function here looks at the type of hazard and sends it to the right code.

.. rubric:: Why this function has several signatures

What ``assign_population`` returns depends on what you give it. A map-shape
table comes back as a map-shape table, a plain table comes back as a plain
table, and a raster comes back as a ``RasterAssignment``. To say so, the
function is declared several times, once per kind of input. Editors and type
checkers (tools that read your code and warn about mistakes before you run it)
use these declarations to know which result you will get, so they can offer
the right completions and catch misuse early. The declarations change nothing
when the code runs.

===============================  ==================================
What you pass as the hazard      What you get back
===============================  ==================================
A GeoDataFrame (map shapes)      A GeoDataFrame
A table and a population table   A pandas table (DataFrame)
An open raster reader            A ``RasterAssignment``
A file path                      A GeoDataFrame for a map-shape
                                 file, or a ``RasterAssignment``
                                 for a GeoTIFF
===============================  ==================================

A file path is routed by its ending. ``.geojson``, ``.gpkg``, ``.json`` and
``.shp`` files are read as map shapes. ``.tif`` and ``.tiff`` files are read as
rasters.
"""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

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
from population_exposure.raster import (
    RasterAssignment,
    RasterSource,
    assign_raster_population,
)
from population_exposure.vector import assign_vector_population

if TYPE_CHECKING:
    from collections.abc import Sequence

_VECTOR_SUFFIXES = frozenset({".geojson", ".gpkg", ".json", ".shp"})
_RASTER_SUFFIXES = frozenset({".tif", ".tiff"})


@overload
def assign_population(
    hazard: gpd.GeoDataFrame,
    population: RasterSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    hazard_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> gpd.GeoDataFrame:
    # Add population to a GeoDataFrame of map shapes.
    #
    # This signature covers a GeoDataFrame hazard with a population raster. It
    # returns a GeoDataFrame. It is listed on its own so that editors and type
    # checkers know that this kind of input gives this kind of result.
    ...


@overload
def assign_population(
    hazard: pd.DataFrame,
    population: pd.DataFrame,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    hazard_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> pd.DataFrame:
    # Add population to a plain table.
    #
    # This signature covers a pandas table hazard with a pandas population
    # table. It returns a pandas table. It is listed on its own so that editors
    # and type checkers know that this kind of input gives this kind of result.
    ...


@overload
def assign_population(
    hazard: DatasetReader,
    population: RasterSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    hazard_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> RasterAssignment:
    # Add population to an open raster reader.
    #
    # This signature covers an open Rasterio reader hazard with a population
    # raster. It returns a ``RasterAssignment``. It is listed on its own so that
    # editors and type checkers know that this kind of input gives this kind of
    # result.
    ...


@overload
def assign_population(
    hazard: str | PathLike[str],
    population: RasterSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    hazard_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> gpd.GeoDataFrame | RasterAssignment:
    # Add population to a file path.
    #
    # This signature covers a path to a map-shape file or a GeoTIFF. The ending
    # of the file name decides which: map-shape files give a GeoDataFrame and
    # GeoTIFF files give a ``RasterAssignment``. A path alone cannot tell an
    # editor which one it is, so this signature lists both. It is listed on its
    # own so that editors and type checkers know what this kind of input gives.
    ...


def assign_population(
    hazard: pd.DataFrame | gpd.GeoDataFrame | str | PathLike[str] | DatasetReader,
    population: pd.DataFrame | RasterSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    hazard_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> pd.DataFrame | gpd.GeoDataFrame | RasterAssignment:
    """Add an estimated population to each hazard and return the result.

    The estimate comes from one population source and one reference year.

    Vector files, vector tables and raster files are all "spatial" hazards.
    A raster is a grid of cells, each holding one number. A coordinate
    reference system (CRS) is the map system that gives coordinates their
    meaning. Spatial hazards and population data must use the same CRS, and a
    spatial hazard must sit entirely inside the population raster. Table
    hazards match on exact key values and have no CRS. You can relax each
    spatial rule by turning on its ``allow_`` option.

    The result is an estimate. It is not a count of people actually seen, an
    exact count of households, or a count of who was there when the event
    happened. The method depends on the hazard type:

    * Vector hazards add up the share of each population cell that the hazard
      covers.
    * Raster hazards add up the population of all the source cells that fall
      inside each output cell, weighted by how much of each source cell the
      output cell covers.
    * Table hazards look up each row by its exact key values.

    A finer output grid does not add any detail about where people live.

    For spatial hazards, the result reports two separate facts. Coverage
    tells you how much of the hazard sits inside the outer edge of the
    population raster. By default, coverage must be complete. Data support
    tells you how much of the hazard sits on cells that have real population
    values rather than no-data. A no-data cell means the source has nothing
    to say about that place. Partial data support is allowed and reported,
    because coastlines always have some. An error is raised only when a hazard
    has no population values at all, and you can allow that too.

    .. rubric:: Why this function has several signatures

    What comes back depends on what you pass in. The function is declared once
    per kind of input so that editors and type checkers (tools that read your
    code and warn about mistakes before you run it) know which result to
    expect. Nothing changes when the code runs.

    ===============================  ==================================
    What you pass as the hazard      What you get back
    ===============================  ==================================
    A GeoDataFrame (map shapes)      A GeoDataFrame
    A table and a population table   A pandas table (DataFrame)
    An open raster reader            A ``RasterAssignment``
    A file path                      A GeoDataFrame for a map-shape
                                     file, or a ``RasterAssignment``
                                     for a GeoTIFF
    ===============================  ==================================

    A file path is routed by its ending. ``.geojson``, ``.gpkg``, ``.json`` and
    ``.shp`` files are read as map shapes. ``.tif`` and ``.tiff`` files are
    read as rasters.

    Args:
        hazard: A pandas table, a GeoDataFrame, a path to a vector file, a
            path to a GeoTIFF, or an open Rasterio reader.
        population: For a table hazard, a pandas table. For a vector or
            raster hazard, a path to a population-count GeoTIFF, an open
            Rasterio reader, or a catalog choice such as
            ``"worldpop-global-1km:2020"``.
        cell_columns: One key column, or a list of key columns, used only for
            table hazards.
        population_column: Name of the population column to add.
        antimeridian: For vector hazards in longitude and latitude, the
            antimeridian is the line where longitude jumps between 180 and
            -180. ``"error"`` is the safe default and rejects shapes that
            cross it without being split. ``"split"`` treats such an edge as
            taking the shorter way around the globe, and fixes the shapes
            for the calculation only. The geometry you get back is not
            changed.
        allow_overlaps: True to allow vector polygons that overlap each other.
            It applies only to vector hazards.
        keep_polygon_parts: True to accept a vector shape that is a
            GeometryCollection (a mix of shape types) by keeping only its
            polygon parts for the calculation. Lines and points in the
            collection are dropped, never widened into polygons. A collection
            with no polygon parts still raises an error. The geometry you get
            back is not changed, and the rows that lost parts are listed under
            ``"rows_with_dropped_parts"`` in the ``population_assignment``
            entry of ``attrs``. The list appears only when the option is on.
            The default, False, rejects collections. It applies only to
            vector hazards.
        allow_reprojection: True to convert vector shapes into the CRS of the
            population raster. For raster hazards, True converts the
            population raster into the CRS and grid of the hazard. It applies
            only to vector and raster hazards.
        allow_partial_coverage: True to allow a hazard that reaches outside
            the population raster, and to report how much of it was covered.
            This share is not the share of the population that was counted,
            so do not use it to scale up a partial total. For vector
            features, it is an approximate share of the physical surface
            area. For raster hazards, it is the share of the footprint area
            on the population grid. It applies to vector and raster hazards.
        allow_missing_population_data: True to allow a hazard that has no
            population values anywhere under it. Vector features then get
            ``NaN`` instead of a number, because no-data does not mean zero
            people. Partly missing data needs no option. It is always allowed
            and always reported. It applies to vector and raster hazards.
        hazard_band: The band number to use, starting at 1, for a hazard
            raster with more than one band.
        conservation_tolerance: How far apart two totals may be, as a share
            of the total. The two totals are the population under the hazard
            footprint, and the population after it is lined up with the
            hazard grid. This only checks the math of moving population onto
            a new grid. It does not measure how complete or how uncertain the
            data is. It applies only to raster hazards. The default is
            ``1e-6``, or ``1e-3`` when reprojection is used.

    Returns:
        pandas.DataFrame | geopandas.GeoDataFrame | RasterAssignment: The
        hazard with the estimated population added, in the same type as the
        hazard you passed in.

    Raises:
        TypeError: If the hazard and population types do not go together.
        ValueError: If an option does not apply to this type of hazard, or if
            an input cannot be used.

    Note:
        The spatial code this function calls can raise three more errors.
        ``population_exposure.CrsMismatchError`` is raised if the CRS values
        differ and reprojection was not allowed.
        ``population_exposure.MissingPopulationDataError`` is raised if the
        population raster has no values where the hazard sits and missing
        data was not allowed. ``population_exposure.PartialCoverageError`` is
        raised if the hazard reaches outside the population raster and
        partial coverage was not allowed.

    Examples:
        >>> import pandas as pd
        >>> import population_exposure as pe
        >>> hazard = pd.DataFrame({"cell": ["A"]})
        >>> population = pd.DataFrame({"cell": ["A"], "population": [10.0]})
        >>> # Illustrative values: no external source or reference year.
        >>> pe.assign_population(hazard, population, cell_columns="cell")
          cell  population
        0    A        10.0
    """
    _validate_common_options(
        population_column=population_column,
        antimeridian=antimeridian,
        allow_overlaps=allow_overlaps,
        keep_polygon_parts=keep_polygon_parts,
        allow_reprojection=allow_reprojection,
        allow_partial_coverage=allow_partial_coverage,
        allow_missing_population_data=allow_missing_population_data,
        hazard_band=hazard_band,
        conservation_tolerance=conservation_tolerance,
    )

    if isinstance(hazard, gpd.GeoDataFrame):
        if isinstance(population, pd.DataFrame):
            raise TypeError("Vector hazards require a population raster, not a table.")
        if hazard_band is not None:
            raise ValueError("hazard_band applies only to raster hazards.")
        return assign_vector_population(
            hazard,
            population,
            population_column=population_column,
            antimeridian=antimeridian,
            allow_overlaps=allow_overlaps,
            keep_polygon_parts=keep_polygon_parts,
            allow_reprojection=allow_reprojection,
            allow_partial_coverage=allow_partial_coverage,
            allow_missing_population_data=allow_missing_population_data,
        )

    if isinstance(hazard, DatasetReader):
        if isinstance(population, pd.DataFrame):
            raise TypeError("Raster hazards require a population raster, not a table.")
        _reject_vector_only_options(
            antimeridian=antimeridian,
            allow_overlaps=allow_overlaps,
            keep_polygon_parts=keep_polygon_parts,
        )
        return assign_raster_population(
            hazard,
            population,
            population_column=population_column,
            hazard_band=hazard_band,
            conservation_tolerance=conservation_tolerance,
            allow_reprojection=allow_reprojection,
            allow_partial_coverage=allow_partial_coverage,
            allow_missing_population_data=allow_missing_population_data,
        )

    if isinstance(hazard, (str, PathLike)):
        path = _existing_path(hazard, parameter="hazard")
        suffix = path.suffix.lower()
        if suffix in _VECTOR_SUFFIXES:
            if isinstance(population, pd.DataFrame):
                raise TypeError(
                    "Vector hazards require a population raster, not a table."
                )
            if hazard_band is not None:
                raise ValueError("hazard_band applies only to raster hazards.")
            return assign_vector_population(
                path,
                population,
                population_column=population_column,
                antimeridian=antimeridian,
                allow_overlaps=allow_overlaps,
                keep_polygon_parts=keep_polygon_parts,
                allow_reprojection=allow_reprojection,
                allow_partial_coverage=allow_partial_coverage,
                allow_missing_population_data=allow_missing_population_data,
            )
        if suffix in _RASTER_SUFFIXES:
            if isinstance(population, pd.DataFrame):
                raise TypeError(
                    "Raster hazards require a population raster, not a table."
                )
            _reject_vector_only_options(
                antimeridian=antimeridian,
                allow_overlaps=allow_overlaps,
                keep_polygon_parts=keep_polygon_parts,
            )
            return assign_raster_population(
                path,
                population,
                population_column=population_column,
                hazard_band=hazard_band,
                conservation_tolerance=conservation_tolerance,
                allow_reprojection=allow_reprojection,
                allow_partial_coverage=allow_partial_coverage,
                allow_missing_population_data=allow_missing_population_data,
            )
        supported = ", ".join(sorted(_VECTOR_SUFFIXES | _RASTER_SUFFIXES))
        raise ValueError(
            f"The hazard file must end in one of these: {supported}. Got {suffix!r}."
        )

    if isinstance(hazard, pd.DataFrame):
        if not isinstance(population, pd.DataFrame):
            raise TypeError(
                "For a table hazard, population must also be a pandas DataFrame."
            )
        _reject_vector_only_options(
            antimeridian=antimeridian,
            allow_overlaps=allow_overlaps,
            keep_polygon_parts=keep_polygon_parts,
        )
        _reject_spatial_only_options(
            allow_partial_coverage=allow_partial_coverage,
            allow_missing_population_data=allow_missing_population_data,
        )
        if allow_reprojection:
            raise ValueError(
                "allow_reprojection applies only to vector and raster hazards."
            )
        if hazard_band is not None:
            raise ValueError("hazard_band applies only to raster hazards.")
        return _assign_tabular_population(
            hazard,
            population,
            cell_columns=cell_columns,
            population_column=population_column,
        )

    raise TypeError(
        "hazard must be a pandas DataFrame, a GeoDataFrame, a path to a vector "
        "file, a path to a GeoTIFF, or an open Rasterio DatasetReader."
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


def _validate_common_options(
    *,
    population_column: str,
    antimeridian: Literal["error", "split"],
    allow_overlaps: bool,
    keep_polygon_parts: bool,
    allow_reprojection: bool,
    allow_partial_coverage: bool,
    allow_missing_population_data: bool,
    hazard_band: int | None,
    conservation_tolerance: float | None,
) -> None:
    """Check the options that apply to every type of hazard.

    Args:
        population_column: Name of the population column to add.
        antimeridian: How to handle vector shapes that cross the antimeridian.
        allow_overlaps: True to allow overlapping vector polygons.
        keep_polygon_parts: True to keep only the polygon parts of collections.
        allow_reprojection: True to allow converting to a different CRS.
        allow_partial_coverage: True to allow hazards that are only partly covered.
        allow_missing_population_data: True to allow hazards the population
            raster has no values for.
        hazard_band: A one-based band number, or None.
        conservation_tolerance: The allowed difference as a share of the
            total, or None to use the default.

    Returns:
        None.

    Raises:
        TypeError: If a flag is not True or False, or a band number is not a
            whole number.
        ValueError: If the column name or the tolerance cannot be used.

    Examples:
        >>> _validate_common_options(
        ...     population_column="population",
        ...     antimeridian="error",
        ...     allow_overlaps=False,
        ...     keep_polygon_parts=False,
        ...     allow_reprojection=False,
        ...     allow_partial_coverage=False,
        ...     allow_missing_population_data=False,
        ...     hazard_band=None,
        ...     conservation_tolerance=None,
        ... )
    """
    if not isinstance(population_column, str) or not population_column:
        raise ValueError("population_column must be a column name that is not empty.")
    if not isinstance(antimeridian, str) or antimeridian not in {"error", "split"}:
        raise ValueError("antimeridian must be 'error' or 'split'.")
    for name, value in (
        ("allow_overlaps", allow_overlaps),
        ("keep_polygon_parts", keep_polygon_parts),
        ("allow_reprojection", allow_reprojection),
        ("allow_partial_coverage", allow_partial_coverage),
        ("allow_missing_population_data", allow_missing_population_data),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean (True or False).")
    if hazard_band is not None and (
        isinstance(hazard_band, bool) or not isinstance(hazard_band, int)
    ):
        raise TypeError("hazard_band must be a whole band number or None.")
    if conservation_tolerance is not None and (
        isinstance(conservation_tolerance, bool)
        or not isinstance(conservation_tolerance, (int, float))
        or not np.isfinite(conservation_tolerance)
        or conservation_tolerance < 0
    ):
        raise ValueError(
            "conservation_tolerance must be a real number of zero or more."
        )


def _reject_vector_only_options(
    *,
    antimeridian: Literal["error", "split"],
    allow_overlaps: bool,
    keep_polygon_parts: bool,
) -> None:
    """Reject options that only work with vector hazards.

    Args:
        antimeridian: How to handle vector shapes that cross the antimeridian.
        allow_overlaps: True to allow overlapping vector polygons.
        keep_polygon_parts: True to keep only the polygon parts of collections.

    Returns:
        None.

    Raises:
        ValueError: If either option is turned on.

    Examples:
        >>> _reject_vector_only_options(
        ...     antimeridian="error",
        ...     allow_overlaps=False,
        ...     keep_polygon_parts=False,
        ... )
    """
    if antimeridian != "error":
        raise ValueError("antimeridian applies only to vector hazards.")
    if allow_overlaps:
        raise ValueError("allow_overlaps applies only to vector hazards.")
    if keep_polygon_parts:
        raise ValueError("keep_polygon_parts applies only to vector hazards.")


def _reject_spatial_only_options(
    *,
    allow_partial_coverage: bool,
    allow_missing_population_data: bool,
) -> None:
    """Reject options that do not work with table hazards.

    Args:
        allow_partial_coverage: True to allow hazards that are only partly covered.
        allow_missing_population_data: True to allow hazards the population
            raster has no values for.

    Returns:
        None.

    Raises:
        ValueError: If either option is turned on.

    Examples:
        >>> _reject_spatial_only_options(
        ...     allow_partial_coverage=False,
        ...     allow_missing_population_data=False,
        ... )
    """
    if allow_partial_coverage:
        raise ValueError(
            "allow_partial_coverage applies only to vector and raster hazards."
        )
    if allow_missing_population_data:
        raise ValueError(
            "allow_missing_population_data applies only to vector and raster hazards."
        )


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
        'assignment.py'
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
