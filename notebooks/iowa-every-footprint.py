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
# ## 4. The ERA5 grid as a DataArray
#
# ERA5 has weather for every hour since 1940 on a grid of quarter-degree cells.
# We read the peak air temperature two meters above the ground on Aug. 24, 2023,
# a hot day across the Midwest, over a box a little larger than Iowa. Any value
# would do for counting people; the temperature just gives the cells something
# to show.
#
# ERA5 counts longitude east from 0 to 360, so we renumber it to run from -180
# to 180 like the population maps. Then we keep the cells whose centers are in
# Iowa and set the rest to `NaN`, which means no data.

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

lon, lat = np.meshgrid(box.longitude.values, box.latitude.values)
inside = shapely.contains_xy(iowa.geometry.iloc[0], lon, lat)
peak = box.where(inside)
peak.name = "peak_temperature_c"
peak = peak.assign_coords(
    spatial_ref=xr.DataArray(0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()})
)
print(f"{int(inside.sum()):,} ERA5 cells have their centers in Iowa")
print(f"Hottest of them: {float(peak.max()):.1f} C")

# %% [markdown]
# ## 5. and 6. The same ERA5 cells as boxes and as a table

# %%
HALF = 0.125
era5_cells = (
    peak.to_dataframe()
    .reset_index()
    .dropna(subset=["peak_temperature_c"])[
        ["longitude", "latitude", "peak_temperature_c"]
    ]
)
era5_boxes = gpd.GeoDataFrame(
    era5_cells,
    geometry=shapely.box(
        era5_cells.longitude - HALF,
        era5_cells.latitude - HALF,
        era5_cells.longitude + HALF,
        era5_cells.latitude + HALF,
    ),
    crs="EPSG:4326",
)
print(f"{len(era5_boxes):,} boxes")

# %% [markdown]
# ## Count the people
#
# For the raster and DataArray footprints, `assign_population()` gives every
# cell of the grid its people, including the cells outside Iowa that hold no
# data. We add up only the cells inside Iowa.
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


def table_total(name: str) -> float:
    """Merge the ERA5 cells with a whole-world grid of people and add them up.

    Args:
        name: A key of ``POPULATIONS``.

    Returns:
        The total population of the ERA5 cells, or ``NaN`` for a population
        map that ``sum_population_to_grid`` cannot read.

    Examples:
        >>> table_total("GHS-POP")  # doctest: +SKIP
        nan
    """
    if name == "GHS-POP":
        return float("nan")
    grid = pe.sum_population_to_grid(paths[name], cell_size=0.25)
    joined = era5_cells.merge(
        grid,
        on=["longitude", "latitude"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    assert (joined["_merge"] == "both").all()
    return float(joined["population"].sum())


rows = {}
for name, path in paths.items():
    extra = options_for(name)
    with rasterio.open(iowa_tif) as opened:
        opened_total = inside_total(pe.assign_population(opened, path, **extra))
    rows[name] = {
        "1. Outline": float(
            pe.assign_population(iowa, path, **extra)["population"].sum()
        ),
        "2. Raster file": inside_total(pe.assign_population(iowa_tif, path, **extra)),
        "3. Open raster": opened_total,
        "4. ERA5 DataArray": inside_total(pe.assign_population(peak, path, **extra)),
        "5. ERA5 boxes": float(
            pe.assign_population(era5_boxes, path, **extra)["population"].sum()
        ),
        "6. ERA5 table": table_total(name),
    }

crosstab = pd.DataFrame(rows)
crosstab.index.name = "footprint"
crosstab.style.format("{:,.0f}", na_rep="not available")

# %% [markdown]
# ## Compare with the census
#
# Each answer divided by the 2020 Census count for Iowa.

# %%
CENSUS_2020 = 3_190_369
(crosstab / CENSUS_2020).style.format("{:.3f}", na_rep="not available")

# %% [markdown]
# ## Why the ERA5 cells come up short
#
# A quarter-degree cell is about 13 miles wide and 17 miles tall (21 by 28
# kilometers) here. Keeping the cells whose centers are in Iowa leaves out parts
# of Iowa near the border and takes in parts of the neighboring states. We count
# both with WorldPop, using the outline and the ERA5 boxes as shapes.

# %%
iowa_shape = iowa.geometry.iloc[0]
era5_cover = shapely.union_all(era5_boxes.geometry.values)
edges = gpd.GeoDataFrame(
    {"piece": ["Iowa outside the ERA5 cells", "ERA5 cells outside Iowa"]},
    geometry=[iowa_shape.difference(era5_cover), era5_cover.difference(iowa_shape)],
    crs="EPSG:4326",
)
edges = pe.assign_population(edges, paths["WorldPop"])
edges[["piece", "population"]].style.format({"population": "{:,.0f}"})

# %% [markdown]
# ## What this shows
#
# - **Same cells, same answer.** The raster file and the open raster give the
#   same count, and so do the three ERA5 footprints. They cover the same cells,
#   so the package adds up the same people whichever way they arrive. The one
#   exception is small: with GHS-POP, the ERA5 DataArray and the ERA5 boxes
#   differ by about 100 people out of 3 million, because the conversion runs
#   in opposite directions. For a grid, the package moves GHS-POP onto the
#   footprint's longitude and latitude cells. For shapes, it moves the boxes
#   into GHS-POP's Mollweide map system.
# - **Outline versus raster.** The raster counts a hundredth-of-a-degree cell as
#   Iowa when its center is inside the border, so it gains and loses slivers
#   along the edges. The outline counts the exact share of each population cell
#   inside the border. The two differ by less than one person in a thousand.
# - **Outline versus ERA5.** The ERA5 cells miss far more Iowans than they take
#   in from next door, because Iowa's larger border cities sit right on its
#   edges: the Quad Cities and Burlington on the Mississippi, and Sioux City and
#   Council Bluffs on the Missouri. A coarse grid is fine for weather, but its
#   cells will not add up to a state.
# - **Population maps differ.** WorldPop and GHS-POP estimate where people
#   live. LandScan estimates where people are over a whole day and night, so it
#   is not expected to match the census.
# - The ERA5 temperatures are only there to give the grid cells values; this
#   notebook does not count anyone's exposure to heat.
