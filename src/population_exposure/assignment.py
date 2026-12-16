"""Add population to table, vector and raster footprints.

The main function here looks at the type of footprint and sends it to the right code.

The function is declared several times, once per kind of input, so that editors
and type checkers know which result you will get. See the
:func:`assign_population` documentation for the full explanation and the table
of what comes back for each kind of input.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload

from population_exposure._assignment_kinds import AssignmentOptions, _pick_kind

if TYPE_CHECKING:
    from collections.abc import Sequence
    from os import PathLike

    import geopandas as gpd
    import pandas as pd
    from rasterio.io import DatasetReader

    from population_exposure.grid import PopulationSource
    from population_exposure.raster import RasterAssignment


@overload
def assign_population(
    footprint: gpd.GeoDataFrame,
    population: PopulationSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> gpd.GeoDataFrame:
    # Add population to a GeoDataFrame of map shapes.
    #
    # This signature covers a GeoDataFrame footprint with a population raster. It
    # returns a GeoDataFrame. It is listed on its own so that editors and type
    # checkers know that this kind of input gives this kind of result.
    ...


@overload
def assign_population(
    footprint: pd.DataFrame,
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
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> pd.DataFrame:
    # Add population to a plain table.
    #
    # This signature covers a pandas table footprint with a pandas population
    # table. It returns a pandas table. It is listed on its own so that editors
    # and type checkers know that this kind of input gives this kind of result.
    ...


@overload
def assign_population(
    footprint: DatasetReader,
    population: PopulationSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> RasterAssignment:
    # Add population to an open raster reader.
    #
    # This signature covers an open Rasterio reader footprint with a population
    # raster. It returns a ``RasterAssignment``. It is listed on its own so that
    # editors and type checkers know that this kind of input gives this kind of
    # result.
    ...


@overload
def assign_population(
    footprint: str | PathLike[str],
    population: PopulationSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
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
    footprint: pd.DataFrame | gpd.GeoDataFrame | str | PathLike[str] | DatasetReader,
    population: pd.DataFrame | PopulationSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    keep_polygon_parts: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> pd.DataFrame | gpd.GeoDataFrame | RasterAssignment:
    """Add an estimated population to each footprint and return the result.

    The footprint is the area you want a population count for, such as a
    storm's path, an alert zone or a county. It can be a table of rows, a set of
    map shapes or a raster of cells. The estimate comes from one population
    source and one reference year.

    Vector files, vector tables and raster files are all "spatial" footprints.
    A raster is a grid of cells, each holding one number. A coordinate
    reference system (CRS) is the map system that gives coordinates their
    meaning. Spatial footprints and population data must use the same CRS, and a
    spatial footprint must sit entirely inside the population raster. Table
    footprints match on exact key values and have no CRS. You can relax each
    spatial rule by turning on its ``allow_`` option.

    The result is an estimate. It is not a count of people actually seen, an
    exact count of households, or a count of who was there when the event
    happened. The method depends on the footprint type:

    * Vector footprints add up the share of each population cell that the footprint
      covers.
    * Raster footprints add up the population of all the source cells that fall
      inside each output cell, weighted by how much of each source cell the
      output cell covers.
    * Table footprints look up each row by its exact key values.

    A finer output grid does not add any detail about where people live.

    For spatial footprints, the result reports two separate facts. Coverage
    tells you how much of the footprint sits inside the outer edge of the
    population raster. By default, coverage must be complete. Data support
    tells you how much of the footprint sits on cells that have real population
    values rather than no-data. A no-data cell means the source has nothing
    to say about that place. Partial data support is allowed and reported,
    because coastlines always have some. An error is raised only when a footprint
    has no population values at all, and you can allow that too.

    .. rubric:: Why this function has several signatures

    What comes back depends on what you pass in. The function is declared once
    per kind of input so that editors and type checkers (tools that read your
    code and warn about mistakes before you run it) know which result to
    expect. Nothing changes when the code runs.

    .. list-table::
       :header-rows: 1

       * - What you pass as the footprint
         - What you get back
       * - A GeoDataFrame (map shapes)
         - A GeoDataFrame
       * - A table and a population table
         - A pandas table (DataFrame)
       * - An open raster reader
         - A ``RasterAssignment``
       * - A file path
         - A GeoDataFrame for a map-shape file, or a ``RasterAssignment``
           for a GeoTIFF

    A file path is routed by its ending. ``.geojson``, ``.gpkg`` and ``.shp``
    files are read as map shapes. A ``.json`` file is read as GeoJSON, so it
    must hold GeoJSON and not some other kind of JSON. ``.tif`` and ``.tiff``
    files are read as rasters.

    Args:
        footprint: A pandas table, a GeoDataFrame, a path to a vector file, a
            path to a GeoTIFF, or an open Rasterio reader.
        population: For a table footprint, a pandas table. For a vector or
            raster footprint, a path to a population-count GeoTIFF, a
            ``PopulationGrid`` (opened and checked once, for many calls), or a
            catalog choice such as ``"worldpop-global-1km:2020"``. An open
            Rasterio reader is not accepted: pass its path, or make a
            ``PopulationGrid``.
        cell_columns: One key column, or a list of key columns, used only for
            table footprints.
        population_column: Name of the population column to add.
        antimeridian: For vector footprints in longitude and latitude, the
            antimeridian is the line where longitude jumps between 180 and
            -180. ``"error"`` is the safe default and rejects shapes that
            cross it without being split. ``"split"`` treats such an edge as
            taking the shorter way around the globe, and fixes the shapes
            for the calculation only. The geometry you get back is not
            changed.
        allow_overlaps: True to allow vector polygons that overlap each other.
            It applies only to vector footprints.
        keep_polygon_parts: True to accept a vector shape that is a
            GeometryCollection (a mix of shape types) by keeping only its
            polygon parts for the calculation. Lines and points in the
            collection are dropped, never widened into polygons. A collection
            with no polygon parts still raises an error. The geometry you get
            back is not changed, and the rows that lost parts are listed under
            ``"rows_with_dropped_parts"`` in the ``population_assignment``
            entry of ``attrs``. The list appears only when the option is on.
            The default, False, rejects collections. It applies only to
            vector footprints.
        allow_reprojection: True to convert vector shapes into the CRS of the
            population raster. For raster footprints, True converts the
            population raster into the CRS and grid of the footprint. It applies
            only to vector and raster footprints.
        allow_partial_coverage: True to allow a footprint that reaches outside
            the population raster, and to report how much of it was covered.
            This share is not the share of the population that was counted,
            so do not use it to scale up a partial total. For vector
            features, it is an approximate share of the physical surface
            area. For raster footprints, it is the share of the footprint area
            on the population grid. It applies to vector and raster footprints.
        allow_missing_population_data: True to allow a footprint that has no
            population values anywhere under it. Vector features then get
            ``NaN`` instead of a number, because no-data does not mean zero
            people. Partly missing data needs no option. It is always allowed
            and always reported. It applies to vector and raster footprints.
        footprint_band: The band number to use, starting at 1, for a footprint
            raster with more than one band.
        conservation_tolerance: How far apart two totals may be, as a share
            of the total. The two totals are the population under the footprint,
            and the population after it is lined up with the
            footprint grid. This only checks the math of moving population onto
            a new grid. It does not measure how complete or how uncertain the
            data is. It applies only to raster footprints. The default is
            ``1e-6``, or ``1e-3`` when reprojection is used.

    Returns:
        pandas.DataFrame | geopandas.GeoDataFrame | RasterAssignment: The
        footprint with the estimated population added, in the same type as the
        footprint you passed in.

    Note:
        A ``TypeError`` is raised if the footprint and population types do not go
        together, if a true-or-false option is not a boolean, or if
        ``footprint_band`` is not a whole number. A ``ValueError`` is raised if
        ``population_column``, ``antimeridian`` or ``conservation_tolerance``
        has a value that cannot be used, if an option does not apply to this
        type of footprint, or if an input cannot be used.
        The spatial code this function calls can raise three more errors.
        ``population_exposure.CrsMismatchError`` is raised if the CRS values
        differ and reprojection was not allowed.
        ``population_exposure.MissingPopulationDataError`` is raised if the
        population raster has no values where the footprint sits and missing
        data was not allowed. ``population_exposure.PartialCoverageError`` is
        raised if the footprint reaches outside the population raster and
        partial coverage was not allowed.

    Examples:
        >>> import pandas as pd
        >>> import population_exposure as pe
        >>> footprint = pd.DataFrame({"cell": ["A"]})
        >>> population = pd.DataFrame({"cell": ["A"], "population": [10.0]})
        >>> # Illustrative values: no external source or reference year.
        >>> pe.assign_population(footprint, population, cell_columns="cell")
          cell  population
        0    A        10.0
    """
    options = AssignmentOptions(
        cell_columns=cell_columns,
        population_column=population_column,
        antimeridian=antimeridian,
        allow_overlaps=allow_overlaps,
        keep_polygon_parts=keep_polygon_parts,
        allow_reprojection=allow_reprojection,
        allow_partial_coverage=allow_partial_coverage,
        allow_missing_population_data=allow_missing_population_data,
        footprint_band=footprint_band,
        conservation_tolerance=conservation_tolerance,
    )
    return _pick_kind(footprint).run(population, options)
