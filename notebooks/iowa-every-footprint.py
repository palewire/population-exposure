# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How many people live in Iowa? Every footprint, every population map
#
# This notebook counts the people in one place, the state of Iowa, in every
# way the package can be handed a footprint, and with each population map it
# can download. The answers should agree closely where the inputs describe the
# same area, and differ in ways we can explain where they do not.
#
# The footprints:
#
# 1. **Outline** — Iowa's border as a shape in a GeoDataFrame.
# 2. **Raster file** — the same border burned into a GeoTIFF of small cells.
# 3. **Open raster** — that GeoTIFF, already opened with Rasterio.
# 4. **ERA5 DataArray** — the quarter-degree cells of the ERA5 weather grid
#    whose centers fall inside Iowa, as an xarray `DataArray`.
# 5. **ERA5 boxes** — the same ERA5 cells drawn as square shapes in a
#    GeoDataFrame.
# 6. **ERA5 table** — the same ERA5 cells as a table of centers, merged with
#    the output of `sum_population_to_grid()`.
#
# The population maps, all for 2020:
#
# - [WorldPop and CIESIN](https://doi.org/10.5258/SOTON/WP00647): where people
#   live, at about one kilometer.
# - [GHS-POP R2023A](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE)
#   from the European Commission: where people live, on one-kilometer squares
#   in an equal-area map system.
# - [LandScan Global](https://landscan.ornl.gov/) from Oak Ridge National
#   Laboratory: where people are on average over a day and night, at about one
#   kilometer.
#
# NASA's Gridded Population of the World (GPWv4) is left out because it needs a
# personal Earthdata account to download.
#
# For an outside check, the 2020 Census counted **3,190,369** people in Iowa.
#
# **Other sources**
#
# - Iowa's border: the Census Bureau's [2023 cartographic boundary
#   file](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html)
#   for states, at 1:500,000, about 3 MB.
# - Weather grid: [ARCO-ERA5](https://github.com/google-research/arco-era5), a
#   public copy of ERA5 on Google Cloud, read without an account. ERA5 is
#   Copernicus Climate Change Service information, free to use with credit.

# %%
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import xarray as xr
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.transform import from_origin

import population_exposure as pe

# %% [markdown]
# ## Load the population maps
#
# This notebook only reads the population maps from your saved copies and never
# downloads them. If the next cell stops with a missing-file error, download the
# missing one once with `pe.populations.download()`. WorldPop and GHS-POP need
# no answers. LandScan comes through Oak Ridge's download form, which asks who
# is downloading, so pass your own email address, primary use and sector as
# `landscan_email`, `landscan_primary_use` and `landscan_sector`.

# %%
POPULATIONS = {
    "WorldPop": "worldpop-global-1km:2020",
    "GHS-POP": "ghsl-r2023a-mollweide-1km:2020",
    "LandScan": "landscan-global:2020",
}
paths = {
    name: pe.populations.download(selection, offline=True)
    for name, selection in POPULATIONS.items()
}
for name, selection in POPULATIONS.items():
    info = pe.populations.info(selection)
    print(f"{name}: {info.crs}, {info.resolution}")

# %% [markdown]
# GHS-POP uses a different map system (World Mollweide) from the footprints,
# which are in longitude and latitude. The package refuses to mix map systems
# unless told it may convert one to the other, so for GHS-POP we pass
# `allow_reprojection=True`. Shapes are converted into Mollweide, while
# GHS-POP is converted onto the cells of a raster or DataArray footprint. That
# also loosens the check that no people are lost
# or added along the way, from one in a million to one in a thousand.


# %%
def options_for(name: str) -> dict:
    """Return the extra arguments one population map needs.

    Args:
        name: A key of ``POPULATIONS``.

    Returns:
        Keyword arguments for ``pe.assign_population``.

    Examples:
        >>> options_for("WorldPop")
        {}
    """
    return {"allow_reprojection": True} if name == "GHS-POP" else {}


# %% [markdown]
# ## 1. The outline
#
# We read the Census Bureau's state outlines straight from its website and keep
# Iowa. Its coordinates are in the NAD83 map system, which we convert to WGS 84
# longitude and latitude (EPSG:4326) to match WorldPop and LandScan. The two
# differ by about a meter here.

# %%
STATES_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip"
iowa = gpd.read_file(STATES_URL).query("STUSPS == 'IA'")[["NAME", "geometry"]]
iowa = iowa.to_crs("EPSG:4326").reset_index(drop=True)
west, south, east, north = iowa.total_bounds
print(
    f"Iowa spans {west:.2f} to {east:.2f} longitude, {south:.2f} to {north:.2f} latitude"
)

# %% [markdown]
# ## 2. and 3. The raster
#
# We burn the outline into a grid of cells a hundredth of a degree wide, about
# 0.7 by 1.1 kilometers here. A cell gets 1 when its center is inside Iowa and
# no data otherwise. The file goes in a temporary folder that is deleted when
# the notebook stops.

# %%
RASTER_STEP = 0.01
raster_west = np.floor(west / RASTER_STEP) * RASTER_STEP - RASTER_STEP
raster_north = np.ceil(north / RASTER_STEP) * RASTER_STEP + RASTER_STEP
width = round((east - raster_west) / RASTER_STEP) + 2
height = round((raster_north - south) / RASTER_STEP) + 2
transform = from_origin(raster_west, raster_north, RASTER_STEP, RASTER_STEP)
burned = rasterize(
    [(iowa.geometry.iloc[0], 1)],
    out_shape=(height, width),
    transform=transform,
    fill=0,
    dtype="uint8",
)
cells = np.where(burned == 1, 1.0, np.nan).astype("float32")

scratch = tempfile.TemporaryDirectory()
iowa_tif = Path(scratch.name) / "iowa.tif"
with rasterio.open(
    iowa_tif,
    "w",
    driver="GTiff",
    width=width,
    height=height,
    count=1,
    dtype="float32",
    crs=CRS.from_epsg(4326),
    transform=transform,
    nodata=np.nan,
) as dst:
    dst.write(cells, 1)
print(f"{width:,} by {height:,} cells, {int(np.nansum(cells)):,} of them in Iowa")

# %% [markdown]
# ## 4. The ERA5 grid
#
# ERA5 has weather for every hour since 1940 on a grid of quarter-degree cells.
# We read the peak air temperature two meters above the ground on Aug. 24, 2023,
# a hot day across the Midwest, over a box a little larger than Iowa. Any value
# would do for counting people; the temperature just gives the cells something
# to show.
#
# ERA5 counts longitude east from 0 to 360, so we renumber it to run from -180
# to 180 like the population maps.

# %%
DAY = pd.Timestamp("2023-08-24")
era5 = xr.open_zarr(
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    chunks=None,
    storage_options={"token": "anon"},
)
temperature = era5["2m_temperature"].sel(
    time=slice(DAY, DAY + pd.Timedelta(hours=23)),
    latitude=slice(north + 0.5, south - 0.5),
)
temperature = temperature.assign_coords(
    longitude=(temperature.longitude + 180) % 360 - 180
).sortby("longitude")
temperature = temperature.sel(longitude=slice(west - 0.5, east + 0.5))
box = (temperature.max("time") - 273.15).load()
box.name = "peak_temperature_c"
box = box.assign_coords(
    spatial_ref=xr.DataArray(0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()})
)
print(", ".join(f"{name}: {size:,}" for name, size in box.sizes.items()))

# %% [markdown]
# ## Two ways to pick the ERA5 squares
#
# Each ERA5 value stands for a square a quarter of a degree on each side,
# centered on its longitude and latitude. Here that is about 13 miles wide and
# 17 miles tall (21 by 28 kilometers). Iowa's border cuts through many of them,
# so we try two rules:
#
# - **Centers in Iowa** keeps a square when its center is inside the border.
#   It leaves out parts of Iowa and takes in parts of its neighbors.
# - **Touching Iowa** keeps every square that shares any area with Iowa. It
#   covers all of Iowa, plus parts of its neighbors.
#
# We also measure how much of each square's area is in Iowa, in degrees of
# longitude and latitude.
#
# A square has only four corners. GHS-POP uses a different map system, so the
# package converts the shapes into it. In that system the north-south sides of
# a square are gentle curves. The package adds points along a side only where
# it bows more than a tenth of a population cell, which is 100 meters for
# GHS-POP. A 28-kilometer side bows less than that, about 17 meters, so it is
# drawn as one straight line and leaves out a thin sliver. A shorter side bows
# even less, so a whole square and its clipped piece leave out different
# slivers. Splitting each side into short pieces first keeps the curve. Without
# it, the square holding Council Bluffs gains about 130 people when it is
# clipped, and the checks below fail.

# %%
iowa_shape = iowa.geometry.iloc[0]
HALF = 0.125
EDGE_STEP = 0.001  # degrees, about 100 meters
squares = box.drop_vars("spatial_ref").to_dataframe().reset_index()
squares = gpd.GeoDataFrame(
    squares,
    geometry=shapely.segmentize(
        shapely.box(
            squares.longitude - HALF,
            squares.latitude - HALF,
            squares.longitude + HALF,
            squares.latitude + HALF,
        ),
        max_segment_length=EDGE_STEP,
    ),
    crs="EPSG:4326",
)
shapes = squares.geometry.to_numpy()
squares["area_in_iowa"] = shapely.area(
    shapely.intersection(shapes, iowa_shape)
) / shapely.area(shapes)
squares["center_in_iowa"] = shapely.contains_xy(
    iowa_shape, squares.longitude, squares.latitude
)
squares["touches_iowa"] = squares["area_in_iowa"] > 0
squares["inside_iowa"] = squares.geometry.within(iowa_shape)
print(f"{int(squares.center_in_iowa.sum()):,} squares have their centers in Iowa")
print(f"{int(squares.touches_iowa.sum()):,} squares touch Iowa")
print(f"{int(squares.inside_iowa.sum()):,} squares lie wholly inside Iowa")

# %% [markdown]
# Each rule becomes three footprints with the same squares:
#
# - a `DataArray` on the ERA5 grid, with `NaN` (no data) in the squares it
#   leaves out,
# - a GeoDataFrame of the squares as shapes,
# - a table of square centers, to merge with `sum_population_to_grid()`.
#
# The touching squares also get a fourth footprint: each square **clipped** to
# Iowa's border, so a square half in Iowa keeps only its Iowa half.


# %%
def era5_footprints(keep: pd.Series) -> tuple[xr.DataArray, gpd.GeoDataFrame]:
    """Turn a choice of ERA5 squares into a DataArray and a GeoDataFrame.

    Args:
        keep: True for each row of ``squares`` to keep.

    Returns:
        The ERA5 grid with ``NaN`` in the squares left out, and the kept squares
        as shapes with their centers in ``longitude`` and ``latitude``.

    Examples:
        >>> grid, shapes = era5_footprints(squares["touches_iowa"])  # doctest: +SKIP
    """
    mask = xr.DataArray(
        keep.to_numpy().reshape(box.shape), dims=box.dims, coords=box.coords
    )
    kept = squares[keep][["longitude", "latitude", "peak_temperature_c", "geometry"]]
    return box.where(mask), kept.reset_index(drop=True)


centered_grid, centered_squares = era5_footprints(squares["center_in_iowa"])
touching_grid, touching_squares = era5_footprints(squares["touches_iowa"])
clipped_squares = touching_squares.assign(
    geometry=touching_squares.geometry.intersection(iowa_shape)
)
outside_pieces = touching_squares.assign(
    geometry=touching_squares.geometry.difference(iowa_shape)
)
outside_pieces = outside_pieces[~outside_pieces.geometry.is_empty]

# %% [markdown]
# ## Count the people
#
# For the raster and DataArray footprints, `assign_population()` gives every
# cell of the grid its people, including the cells that hold no data. We add up
# only the cells with data.
#
# `sum_population_to_grid()` works only with population maps in longitude and
# latitude, so the table route has no GHS-POP answer. It also adds up the whole
# world before we merge, which takes a minute or two for each map.


# %%
def inside_total(exposed: xr.Dataset) -> float:
    """Add up the people in the cells of a raster result that have data.

    Args:
        exposed: The Dataset ``pe.assign_population`` returns for a raster or
            DataArray footprint.

    Returns:
        The total population where the footprint is not ``NaN``.

    Examples:
        >>> inside_total(exposed)  # doctest: +SKIP
        3190369.0
    """
    return float(exposed["population"].where(exposed["footprint"].notnull()).sum())


def table_total(grid: pd.DataFrame | None, kept: gpd.GeoDataFrame) -> float:
    """Merge ERA5 square centers with a whole-world grid of people and add up.

    Args:
        grid: The output of ``pe.sum_population_to_grid``, or None for a
            population map it cannot read.
        kept: The ERA5 squares, with their centers in ``longitude`` and
            ``latitude``.

    Returns:
        The total population of the squares, or ``NaN`` when ``grid`` is None.

    Examples:
        >>> table_total(None, touching_squares)
        nan
    """
    if grid is None:
        return float("nan")
    joined = kept[["longitude", "latitude"]].merge(
        grid,
        on=["longitude", "latitude"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    assert (joined["_merge"] == "both").all()
    return float(joined["population"].sum())


def table_cells(grid: pd.DataFrame | None, kept: gpd.GeoDataFrame) -> pd.Series:
    """Look up the people in each ERA5 square in a whole-world grid of people.

    Args:
        grid: The output of ``pe.sum_population_to_grid``, or None for a
            population map it cannot read.
        kept: The ERA5 squares, with their centers in ``longitude`` and
            ``latitude``.

    Returns:
        The people in each square, in the order of ``kept``, or all ``NaN``
        when ``grid`` is None.

    Examples:
        >>> table_cells(None, touching_squares).isna().all()
        True
    """
    if grid is None:
        return pd.Series(np.nan, index=kept.index)
    joined = kept[["longitude", "latitude"]].merge(
        grid, on=["longitude", "latitude"], how="left", validate="one_to_one"
    )
    return pd.Series(joined["population"].to_numpy(), index=kept.index)


def grid_cells(exposed: xr.Dataset, kept: gpd.GeoDataFrame) -> pd.Series:
    """Read the people in each ERA5 square from a DataArray result.

    Args:
        exposed: The Dataset ``pe.assign_population`` returns for a DataArray
            footprint.
        kept: The ERA5 squares, with their centers in ``longitude`` and
            ``latitude``.

    Returns:
        The people in each square, in the order of ``kept``.

    Examples:
        >>> grid_cells(exposed, touching_squares).sum()  # doctest: +SKIP
        4196064.0
    """
    people = exposed["population"].sel(
        y=xr.DataArray(kept.latitude.to_numpy(), dims="square"),
        x=xr.DataArray(kept.longitude.to_numpy(), dims="square"),
    )
    return pd.Series(people.to_numpy(), index=kept.index)


def shapes_total(shapes: gpd.GeoDataFrame, path: Path, extra: dict) -> pd.Series:
    """Count the people in each shape.

    Args:
        shapes: The shapes to count people in.
        path: The population raster.
        extra: Extra arguments for ``pe.assign_population``.

    Returns:
        The people in each shape, in the same order.

    Examples:
        >>> shapes_total(iowa, paths["WorldPop"], {}).sum()  # doctest: +SKIP
        3201286.0
    """
    return pe.assign_population(shapes, path, **extra)["population"]


rows = {}
per_square = {}
per_cell = {}
for name, path in paths.items():
    extra = options_for(name)
    grid = (
        None if name == "GHS-POP" else pe.sum_population_to_grid(path, cell_size=0.25)
    )
    with rasterio.open(iowa_tif) as opened:
        opened_total = inside_total(pe.assign_population(opened, path, **extra))
    whole = shapes_total(touching_squares, path, extra)
    clipped = shapes_total(clipped_squares, path, extra)
    per_square[name] = pd.DataFrame({"whole": whole, "clipped": clipped})
    for rule, era5_grid, kept in [
        ("ERA5 centers in Iowa", centered_grid, centered_squares),
        ("ERA5 touching Iowa", touching_grid, touching_squares),
    ]:
        per_cell[(rule, name)] = pd.DataFrame(
            {
                "DataArray": grid_cells(
                    pe.assign_population(era5_grid, path, **extra), kept
                ),
                "Squares": shapes_total(kept, path, extra),
                "Table": table_cells(grid, kept),
            }
        )
    rows[name] = {
        ("Iowa", "1. Outline"): float(shapes_total(iowa, path, extra).sum()),
        ("Iowa", "2. Raster file"): inside_total(
            pe.assign_population(iowa_tif, path, **extra)
        ),
        ("Iowa", "3. Open raster"): opened_total,
        ("ERA5 centers in Iowa", "4. DataArray"): inside_total(
            pe.assign_population(centered_grid, path, **extra)
        ),
        ("ERA5 centers in Iowa", "5. Squares"): float(
            shapes_total(centered_squares, path, extra).sum()
        ),
        ("ERA5 centers in Iowa", "6. Table"): table_total(grid, centered_squares),
        ("ERA5 touching Iowa", "7. DataArray"): inside_total(
            pe.assign_population(touching_grid, path, **extra)
        ),
        ("ERA5 touching Iowa", "8. Squares"): float(whole.sum()),
        ("ERA5 touching Iowa", "9. Table"): table_total(grid, touching_squares),
        ("ERA5 touching Iowa", "10. Squares clipped to Iowa"): float(clipped.sum()),
        ("ERA5 touching Iowa", "11. Pieces outside Iowa"): float(
            shapes_total(outside_pieces, path, extra).sum()
        ),
    }

crosstab = pd.DataFrame(rows)
crosstab.index.names = ["squares", "footprint"]
crosstab.style.format("{:,.0f}", na_rep="not available")

# %% [markdown]
# Row 11 is not a way to count Iowa. It counts the parts of the touching squares
# that lie outside the border, for the checks below.
#
# ## Compare with the census
#
# Each answer for Iowa divided by the 2020 Census count.

# %%
CENSUS_2020 = 3_190_369
(
    crosstab.drop(index="11. Pieces outside Iowa", level="footprint") / CENSUS_2020
).style.format("{:.3f}", na_rep="not available")

# %% [markdown]
# ## Check that the grid routes agree, square by square
#
# The ERA5 squares reach the package three ways: as an xarray `DataArray`, as
# shapes in a GeoDataFrame, and as a pandas table merged with the output of
# `sum_population_to_grid()`. They use different code to count the people, so
# they should agree on every square, not just in total. For each rule and
# population map, we compare each route with the DataArray, square by square,
# as a share of that square's people. A square with fewer than one person
# counts as one, so near-empty squares do not divide by zero.
#
# With WorldPop and LandScan the routes must agree to one in a million. With
# GHS-POP, the DataArray route moves the people onto the ERA5 grid while the
# shape route moves the squares into GHS-POP's map system. The package allows
# up to one in a thousand for a conversion like that, so we use the same limit
# there. The table route cannot read GHS-POP.

# %%
records = []
for (rule, name), cells in per_cell.items():
    limit = 1e-3 if name == "GHS-POP" else 1e-6
    scale = cells["DataArray"].clip(lower=1)
    for route in ["Squares", "Table"]:
        if cells[route].isna().all():
            continue
        difference = float(((cells[route] - cells["DataArray"]).abs() / scale).max())
        assert difference < limit, f"{rule}, {name}: {route}"
        records.append(
            {
                "squares": rule,
                "comparison": f"{route} vs DataArray",
                "population map": name,
                "largest difference": difference,
            }
        )
agreement = pd.DataFrame(records).pivot(
    index=["squares", "comparison"],
    columns="population map",
    values="largest difference",
)[list(paths)]
agreement.style.format("{:.2g}", na_rep="not available")

# %% [markdown]
# ## Check that clipping counts the right share
#
# When a shape covers only part of a population cell, the package counts that
# part of the cell's people, by area. If that is right, three things must hold
# for every population map:
#
# 1. The clipped squares cover exactly Iowa, so they add up to the outline.
# 2. Cutting a square in two does not lose or add anyone, so the clipped squares
#    plus the pieces outside Iowa add up to the whole touching squares.
# 3. No clipped square has more people than the whole square, and a square that
#    lies wholly inside Iowa keeps all of them.
#
# The next cell stops with an error if any of them fails. It prints the largest
# difference it found for each, as a share of the total, or for check 3, as a
# share of that one square's people. The limit is one in a million.

# %%
TOLERANCE = 1e-6
inside_whole = squares.loc[squares.touches_iowa, "inside_iowa"].to_numpy()
checks = {}
for name in paths:
    totals = crosstab[name]
    outline = totals[("Iowa", "1. Outline")]
    clipped = totals[("ERA5 touching Iowa", "10. Squares clipped to Iowa")]
    whole = totals[("ERA5 touching Iowa", "8. Squares")]
    outside = totals[("ERA5 touching Iowa", "11. Pieces outside Iowa")]
    each = per_square[name]
    # Each square is judged against its own people. The floor of one person
    # keeps squares with almost nobody from dividing by zero.
    scale = each.whole.clip(lower=1)
    gain = (each.clipped - each.whole) / scale
    loss = ((each.whole - each.clipped).abs() / scale)[inside_whole]
    checks[name] = {
        "clipped vs outline": abs(clipped - outline) / outline,
        "clipped + outside vs whole": abs(clipped + outside - whole) / whole,
        "most a clipped square gains": float(gain.max()),
        "most a whole-inside square loses": float(loss.max()),
    }
    for check, difference in checks[name].items():
        assert difference < TOLERANCE, f"{name}: {check}"
pd.DataFrame(checks).style.format("{:.2g}")

# %% [markdown]
# ## People follow where people live, not the area
#
# Clipping keeps each population cell's share by area, but people are not
# spread evenly across a square. Here are the border squares with the most
# people, using WorldPop. The share of a square's area inside Iowa can be far
# from the share of its people inside Iowa. The busiest square, centered at
# 96.00 W, 41.25 N, is mostly Omaha, Nebraska: 14% of its area is in Iowa,
# but only 5% of its people. The square on the Quad Cities has less than 40% of
# its area in Iowa but about half of its people.

# %%
border = touching_squares[["longitude", "latitude"]].assign(
    area_in_iowa=squares.loc[squares.touches_iowa, "area_in_iowa"].to_numpy(),
    inside_iowa=squares.loc[squares.touches_iowa, "inside_iowa"].to_numpy(),
    people=per_square["WorldPop"]["whole"].to_numpy(),
    people_in_iowa=per_square["WorldPop"]["clipped"].to_numpy(),
)
border["share_of_people_in_iowa"] = border.people_in_iowa / border.people
border = border[~border.inside_iowa].drop(columns="inside_iowa").nlargest(8, "people")
border.style.format(
    {
        "longitude": "{:.2f}",
        "latitude": "{:.2f}",
        "area_in_iowa": "{:.2f}",
        "people": "{:,.0f}",
        "people_in_iowa": "{:,.0f}",
        "share_of_people_in_iowa": "{:.2f}",
    }
).hide(axis="index")

# %% [markdown]
# ## What this shows
#
# - **Same cells, same answer.** The raster file and the open raster give the
#   same count. For each rule, the DataArray, the squares and the table give
#   the same count too, to within about one person with GHS-POP. They cover the
#   same cells, so the package adds up the same people whichever way they
#   arrive.
# - **Long straight edges need care when map systems differ.** The package
#   adds points along an edge only where it bows more than a tenth of a
#   population cell, so a long, gently curving edge can still come out
#   straight. Split long edges into short pieces first, as we did for the
#   squares, or the converted shape will be slightly off. Here that was worth about 100
#   people in the busiest border square.
# - **Outline versus raster.** The raster counts a hundredth-of-a-degree cell as
#   Iowa when its center is inside the border, so it gains and loses slivers
#   along the edges. The outline counts the exact share of each population cell
#   inside the border. The two differ by less than one person in a thousand.
# - **Squares with centers in Iowa come up short.** They miss more Iowans than
#   they take in from next door, because Iowa's larger border cities sit right
#   on its edges: the Quad Cities and Burlington on the Mississippi, and Sioux
#   City and Council Bluffs on the Missouri.
# - **Squares touching Iowa come up long.** They take in all of Iowa plus
#   nearly a million people next door, most of them in Omaha.
# - **Clipped squares add up to the outline.** Cutting the touching squares to
#   the border gives back the outline's total, and the pieces inside and outside
#   add up to the whole squares. A coarse grid is fine for weather, but to add
#   its squares up to a state, clip them to the state as shapes. A DataArray or a
#   table can only keep or drop whole squares.
# - **Population maps differ.** WorldPop and GHS-POP estimate where people
#   live. LandScan estimates where people are over a whole day and night, so it
#   is not expected to match the census.
# - The ERA5 temperatures are only there to give the grid cells values; this
#   notebook does not count anyone's exposure to heat.
