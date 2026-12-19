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
# # How many people sat under extreme heat in southern Europe?
#
# This notebook adds population counts to an **xarray footprint**. Climate and
# weather data usually arrives in xarray, a Python library for labeled grids.
# A grid of numbers in xarray is called a `DataArray`. `assign_population()`
# takes one directly, so there is no need to save it as a GeoTIFF first.
#
# The day is **July 18, 2023**, during a heat wave across southern Europe. We
# take the hottest hour of the day in each cell of ERA5, a widely used global
# weather dataset from the European Centre for Medium-Range Weather Forecasts
# (ECMWF), and count the people living under each level of heat.
#
# **Sources**
#
# - Weather: [ARCO-ERA5](https://github.com/google-research/arco-era5), a public
#   copy of ERA5 on Google Cloud, read without an account. ERA5 is
#   Copernicus Climate Change Service information, free to use with credit.
# - Population: [WorldPop and CIESIN's 2020 residential population
#   estimates](https://doi.org/10.5258/SOTON/WP00647), at about one kilometer.
#   WorldPop is free to download, and the package fetches it if it is not
#   already in its cache.
#
# The weather step reads a few megabytes from the cloud and takes seconds.

# %%
import pandas as pd
import xarray as xr
from rasterio.crs import CRS

import population_exposure as pe

# %% [markdown]
# ## Get one day of weather
#
# ERA5 has weather for every hour since 1940 on a grid of quarter-degree
# cells. We read the air temperature two meters above the ground for the 24
# hours of July 18, 2023 (in UTC), over a box from Portugal to Greece and
# Turkey's western coast. Then we keep each cell's **highest** value of the
# day and turn kelvin into Celsius.

# %%
DAY = pd.Timestamp("2023-07-18")
NORTH, SOUTH = 48.0, 35.0
WEST, EAST = -10.0, 30.0

era5 = xr.open_zarr(
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    chunks=None,
    storage_options={"token": "anon"},
)
temperature = era5["2m_temperature"].sel(
    time=slice(DAY, DAY + pd.Timedelta(hours=23)),
    latitude=slice(NORTH, SOUTH),
)

# %% [markdown]
# ## Line the longitudes up with the population map
#
# ERA5 counts longitude east from 0 all the way round to 360. Population
# rasters run from -180 to 180. In ERA5's numbering, Portugal and Spain sit near
# 350 while Italy and Greece sit between 0 and 30, so our box falls in two
# pieces at the two ends of the grid.
#
# We renumber the longitudes to run from -180 to 180 and sort them, so the box
# is one piece again with west on the left. Only then do we cut it out.

# %%
temperature = temperature.assign_coords(
    longitude=(temperature.longitude + 180) % 360 - 180
).sortby("longitude")
temperature = temperature.sel(longitude=slice(WEST, EAST))

peak = (temperature.max("time") - 273.15).load()
peak.name = "peak_temperature_c"
print(", ".join(f"{name}: {size:,}" for name, size in peak.sizes.items()))
print(f"Hottest cell: {float(peak.max()):.1f} C")

# %% [markdown]
# ## Say which map system the grid uses
#
# The package never guesses the map system, also called the coordinate
# reference system (CRS), from coordinate names such as `latitude`. We name it
# by adding a `spatial_ref` coordinate. ERA5's longitudes and latitudes are
# degrees on the WGS 84 globe, which has the code EPSG:4326. With
# [rioxarray](https://corteva.github.io/rioxarray/) installed,
# `peak.rio.write_crs("EPSG:4326")` does the same thing.

# %%
peak = peak.assign_coords(
    spatial_ref=xr.DataArray(0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()})
)

# %% [markdown]
# Without that coordinate, the package stops and says how to add one:

# %%
try:
    pe.assign_population(peak.drop_vars("spatial_ref"), "worldpop-global-1km:2020")
except ValueError as error:
    print(error)

# %% [markdown]
# ## Add the people
#
# `assign_population()` checks that the cells are evenly spaced with north at
# the top, then adds up the WorldPop cells that fall inside each quarter-degree
# cell. The result is an xarray `Dataset` with two layers on the ERA5 grid: the
# footprint (our peak temperature) and the population.
#
# Cells over the sea have no population data. They come back as `NaN`, not zero,
# because no data does not mean nobody lives there. Sums skip them.
#
# The result also carries notes about the population source and the checks in
# its `attrs`. They include where the file sits on this computer, so we leave
# them out of the preview and print a few below.

# %%
exposed = pe.assign_population(peak, "worldpop-global-1km:2020")
exposed.drop_attrs(deep=False)

# %%
facts = exposed.attrs["population_assignment"]
print(f"People in the box: {float(exposed['population'].sum()):,.0f}")
print(f"Share of the box with population data: {facts['population_data_fraction']:.3f}")
print(
    "Population lost or added while moving it onto the ERA5 grid: "
    f"{facts['conservation_relative_difference']:.2g} of the total"
)

# %% [markdown]
# ## Count people at each level of heat
#
# We use simple cutoffs in the peak air temperature of each cell. They are
# round numbers for illustration, not official warning levels.

# %%
LEVELS = [
    ("Below 35 C", float("-inf"), 35),
    ("35-40 C", 35, 40),
    ("40-45 C", 40, 45),
    ("45 C and above", 45, float("inf")),
]
rows = []
for label, low, high in LEVELS:
    in_level = (exposed["footprint"] >= low) & (exposed["footprint"] < high)
    rows.append(
        {
            "peak temperature": label,
            "cells": int(in_level.sum()),
            "people": float(exposed["population"].where(in_level).sum()),
        }
    )
summary = pd.DataFrame(rows)
summary["share"] = summary["people"] / summary["people"].sum()
summary.style.format({"cells": "{:,}", "people": "{:,.0f}", "share": "{:.3f}"})

# %% [markdown]
# ## The result goes straight back in
#
# A layer of the result is itself a `DataArray` with a `spatial_ref`
# coordinate, so it can be the footprint of another call. Here we pass the
# `footprint` layer back in, name the new population layer `people`, and get
# the same counts.

# %%
again = pe.assign_population(
    exposed["footprint"], "worldpop-global-1km:2020", population_column="people"
)
print(again["people"].equals(exposed["population"]))

# %% [markdown]
# ## What this shows, and what it does not
#
# - Each person gets the **peak** air temperature of their quarter-degree cell,
#   which is about 17 miles (28 kilometers) wide at these latitudes. Cities,
#   shade, air conditioning and time spent outdoors change what anyone actually
#   felt.
# - Air temperature leaves out humidity, wind and sunshine. The hottest-day
#   notebook uses the Universal Thermal Climate Index (UTCI), which folds them
#   in.
# - The peak is one hour per cell, and different cells peak at different hours.
#   The day is in UTC, which is two or three hours behind local summer time in
#   most of this box.
# - WorldPop 2020 counts where people live, three years before the heat wave.
#   It is not where they were that day.
# - For a grid that covers the whole globe, use `sum_population_to_grid()` with
#   `LongitudeRange.STARTS_AT_ZERO` and merge it with a table of cells using
#   pandas, as the hottest-day notebook does.
