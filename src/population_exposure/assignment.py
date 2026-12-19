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
    import xarray as xr
    from rasterio.io import DatasetReader

    from population_exposure.grid import PopulationSource


@overload
def assign_population(
    footprint: gpd.GeoDataFrame,
    population: PopulationSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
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
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> xr.Dataset:
    # Add population to an open raster reader.
    #
    # This signature covers an open Rasterio reader footprint with a population
    # raster. It returns an xarray ``Dataset``. It is listed on its own so that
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
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> xr.Dataset:
    # Add population to the path of a GeoTIFF.
    #
    # This signature covers a path to a GeoTIFF footprint. It returns a
    # xarray ``Dataset``. Paths to any other kind of file are refused. It is
    # listed on its own so that editors and type checkers know what this kind
    # of input gives.
    ...


@overload
def assign_population(
    footprint: xr.DataArray,
    population: PopulationSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> xr.Dataset:
    # Add population to a two-dimensional xarray DataArray.
    #
    # This signature covers a DataArray footprint with a population raster. It
    # returns an xarray ``Dataset``, the same one a GeoTIFF of the same grid
    # gives. It is listed on its own so that editors and type checkers know
    # what this kind of input gives.
    ...


def assign_population(
    footprint: pd.DataFrame
    | gpd.GeoDataFrame
    | str
    | PathLike[str]
    | DatasetReader
    | xr.DataArray,
    population: pd.DataFrame | PopulationSource,
    *,
    cell_columns: str | Sequence[str] = ("longitude", "latitude"),
    population_column: str = "population",
    antimeridian: Literal["error", "split"] = "error",
    allow_overlaps: bool = False,
    allow_reprojection: bool = False,
    allow_partial_coverage: bool = False,
    allow_missing_population_data: bool = False,
    footprint_band: int | None = None,
    conservation_tolerance: float | None = None,
) -> pd.DataFrame | gpd.GeoDataFrame | xr.Dataset:
    """Add an estimated population to each footprint and return the result.

    The footprint is the area you want a population count for, such as a
    storm's path, an alert zone or a county. It can be a table of rows, a set of
    map shapes or a raster of cells. The estimate comes from one population
    source and one reference year.

    Map shapes and rasters are both "spatial" footprints.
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
    * Table footprints look up each row by its exact key values. A table made
      by :func:`sum_population_to_grid` can be used as it is. If it has
      ``population_data_fraction`` or ``population_data_complete`` columns,
      they are copied onto the result.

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
         - An xarray ``Dataset``
       * - A file path
         - An xarray ``Dataset``
       * - An xarray ``DataArray``
         - An xarray ``Dataset``

    A file path must be a GeoTIFF ending in ``.tif`` or ``.tiff``. The package
    does not open map-shape files or guess file types. To use map shapes, load
    the file yourself, for example with ``geopandas.read_file``, and pass the
    GeoDataFrame.

    An xarray ``DataArray`` is treated as a raster with one band, and gives the
    same result as the same grid saved as a GeoTIFF. The rules are strict:

    * It must have exactly two dimensions, named ``y`` and ``x``,
      ``latitude`` and ``longitude``, or ``lat`` and ``lon``. Choose one step
      of any others first, for example with ``.sel(time=...)``.
    * Its coordinate system must be given in a ``spatial_ref`` coordinate, as
      raster results and rioxarray's ``write_crs()`` write it. It is never
      guessed from the coordinate names.
    * Its cell centers must be evenly spaced, with ``x`` values growing from
      left to right and ``y`` values shrinking from top to bottom.
    * ``NaN`` means no data.

    An xarray ``Dataset`` is refused, because it is unclear which layer is the
    footprint. Pass one layer, such as ``result["footprint"]``.

    Args:
        footprint: A pandas table, a GeoDataFrame, a path to a GeoTIFF, an
            open Rasterio reader, or a two-dimensional xarray ``DataArray``.
        population: For a table footprint, a pandas table. For a vector or
            raster footprint, a path to a population-count GeoTIFF, a
            ``PopulationGrid`` (opened and checked once, for many calls), or a
            catalog choice such as ``"worldpop-global-1km:2020"``. An open
            Rasterio reader is not accepted: pass its path, or make a
            ``PopulationGrid``.
        cell_columns: One key column, or a list of key columns, used only for
            table footprints.
        population_column: Name of the population column to add. For a
            raster footprint, it names the population variable in the
            Dataset, and it cannot be ``"footprint"``, ``"x"``, ``"y"`` or ``"spatial_ref"``.
        antimeridian: For vector footprints in longitude and latitude, the
            antimeridian is the line where longitude jumps between 180 and
            -180. ``"error"`` is the safe default and rejects shapes that
            cross it without being split. ``"split"`` treats such an edge as
            taking the shorter way around the globe, and fixes the shapes
            for the calculation only. The geometry you get back is not
            changed.
        allow_overlaps: True to allow vector polygons that overlap each other.
            It applies only to vector footprints.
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
            population values anywhere under it. Vector features and table
            rows then get ``NaN`` instead of a number, because no-data does
            not mean zero people. For a table, "no data" is a ``NaN`` in the
            population table on a row a footprint row uses; ``NaN`` on rows no
            footprint row uses is ignored. Partly missing data in a vector or
            raster needs no option. It is always allowed and always reported.
        footprint_band: The band number to use, starting at 1, for a footprint
            raster with more than one band. It does not apply to a
            ``DataArray``, which has one layer.
        conservation_tolerance: How far apart two totals may be, as a share
            of the total. The two totals are the population under the footprint,
            and the population after it is lined up with the
            footprint grid. This only checks the math of moving population onto
            a new grid. It does not measure how complete or how uncertain the
            data is. It applies only to raster footprints. The default is
            ``1e-6``, or ``1e-3`` when reprojection is used.

    Returns:
        pandas.DataFrame | geopandas.GeoDataFrame | xarray.Dataset: The
        footprint with the estimated population added. A table or map shapes
        come back as the same type. A raster comes back as an xarray
        ``Dataset`` with a ``footprint`` variable and a population variable
        named by ``population_column``, on the footprint grid.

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
        allow_reprojection=allow_reprojection,
        allow_partial_coverage=allow_partial_coverage,
        allow_missing_population_data=allow_missing_population_data,
        footprint_band=footprint_band,
        conservation_tolerance=conservation_tolerance,
    )
    return _pick_kind(footprint).run(population, options)
