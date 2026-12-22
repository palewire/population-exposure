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
# # Checking `assign_population_by_cell` against CIESIN's own grid
#
# **Downloads.** The notebook uses two CIESIN files. The first run downloads
# them from NASA Earthdata, which needs your Earthdata token in the
# `EARTHDATA_TOKEN` environment variable. Set it in your terminal, never in a
# notebook. Later runs read the saved copies and need no token.
#
# 1. **GPWv4 Revision 11 population count, 2020, 30 arc-second**, saved by
#    `pe.populations.download("gpwv4-r11-count:2020")`. About 405 MB.
# 2. **The same count added up to 15 arc-minute (quarter-degree) cells**, from
#    the same [CIESIN data set](https://sedac.ciesin.columbia.edu/data/set/gpw-v4-population-count-rev11).
#    It is saved next to the package's own downloads. If you already have the
#    `.tif`, set `GPW_15_MIN_TIFF` to its path instead.
#
# **The question.** Every other test of `assign_population_by_cell` compares the
# function with itself. Here we compare it with numbers somebody else
# produced. CIESIN publishes the same population count at 30 arc-seconds and,
# added up, at 15 arc-minutes. If we cut the world into countries, share each
# 30 arc-second pixel among the quarter-degree cells, and add the countries
# back together cell by cell, we should land on CIESIN's quarter-degree numbers.
#
# **What it tests.** Sharing people among irregular borders worldwide, using a
# grid taken from an xarray `DataArray`. GPW's cell edges sit on multiples of
# 0.25 degrees, not their centers, which is the case `grid=` was built for.
#
# **What it does not test.**
#
# - It checks the arithmetic, not the data. It is one population product at two
#   resolutions, so it says nothing about whether GPW's estimates are good.
# - It does not test the hardest case. GPW's pixels line up with its cells, so
#   no pixel straddles a cell edge. The continent example on the docs homepage
#   uses WorldPop, whose pixels do straddle, but without outside numbers.
#
# **Sources and licenses.** GPWv4 is CC BY 4.0: free to use with credit to
# CIESIN, Columbia University and NASA SEDAC (doi 10.7927/H4JW8BX5). The country
# outlines are Natural Earth 1:50m, public domain, kept in
# `scripts/data/ne_50m_admin_0_countries.zip`.

# %%
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import altair as alt
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import style
import xarray as xr
from platformdirs import user_cache_path

import population_exposure as pe

style.apply()

# %% [markdown]
# ## Get the files
#
# The 30 arc-second raster comes from the package's cache, downloaded on the
# first run. The quarter-degree file comes from `GPW_15_MIN_TIFF` if it is set.
# Otherwise it is downloaded once into the package's cache folder.

# %%
POPULATION = "gpwv4-r11-count:2020"
population_path = pe.populations.download(POPULATION)

QUARTER_DEGREE_URL = (
    "https://data.earthdata.nasa.gov/nasa-earth/human-dimensions/"
    "sedac-root/downloads/data/gpw-v4/gpw-v4-population-count-rev11/"
    "gpw-v4-population-count-rev11_2020_15_min_tif.zip"
)
QUARTER_DEGREE_FILE = "gpw_v4_population_count_rev11_2020_15_min.tif"


class SameSiteLogin(HTTPRedirectHandler):
    """Drop the Earthdata token if a redirect changes the scheme, host or port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Return the redirected request, without the token anywhere else."""
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        before, after = urlsplit(req.full_url), urlsplit(newurl)
        if redirected is not None and (after.scheme, after.netloc) != (
            before.scheme,
            before.netloc,
        ):
            redirected.remove_header("Authorization")
        return redirected


def quarter_degree_file() -> Path:
    """Return CIESIN's quarter-degree GeoTIFF, downloading it the first time."""
    if os.environ.get("GPW_15_MIN_TIFF"):
        return Path(os.environ["GPW_15_MIN_TIFF"])
    target = (
        user_cache_path("population-exposure")
        / "gpw-15-min-check"
        / QUARTER_DEGREE_FILE
    )
    if target.is_file():
        return target
    token = os.environ.get("EARTHDATA_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set EARTHDATA_TOKEN in your terminal for the first run.")
    request = Request(QUARTER_DEGREE_URL, headers={"Authorization": f"Bearer {token}"})
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        archive = Path(folder) / "download.zip"
        with build_opener(SameSiteLogin).open(request, timeout=120) as response:
            with archive.open("wb") as out:
                shutil.copyfileobj(response, out)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extract(QUARTER_DEGREE_FILE, folder)
        Path(folder, QUARTER_DEGREE_FILE).replace(target)
    return target


quarter_degree_path = quarter_degree_file()
print(population_path)
print(quarter_degree_path)

# %% [markdown]
# ## CIESIN's quarter-degree grid
#
# We read it into an xarray `DataArray` with two dimensions, `y` and `x`, and a
# `spatial_ref` coordinate that says the coordinates are longitude and
# latitude. Its values are CIESIN's published counts. `assign_population_by_cell`
# only uses its cells, so we keep the values for the comparison later.

# %%
with rasterio.open(quarter_degree_path) as source:
    values = source.read(1, masked=True).astype("float64").filled(np.nan)
    transform = source.transform
    crs = source.crs
    print(source.width, source.height, source.bounds, source.nodata)

published = xr.DataArray(
    values,
    dims=("y", "x"),
    coords={
        "y": transform.f + transform.e * (np.arange(values.shape[0]) + 0.5),
        "x": transform.c + transform.a * (np.arange(values.shape[1]) + 0.5),
        "spatial_ref": xr.DataArray(0, attrs={"crs_wkt": crs.to_wkt()}),
    },
    name="published",
)
published.x.values[:3], published.y.values[:3]

# %% [markdown]
# ## Pieces that cover the land
#
# Natural Earth's countries leave gaps along coasts and have no shape for the
# sea. We add "Rest of world", which is the whole raster minus every country.
# The pieces then cover everything with no gaps and no overlaps, so every
# person in the file lands in some piece.
#
# We cut "Rest of world" in two at longitude 0, a west piece and an east piece.
# A single shape that spans the raster from -180 to 180 is refused by
# `antimeridian="split"`, which could not keep its outlines valid when we
# tried it. Each half works.

# %%
countries = gpd.read_file(
    "zip://" + str(Path("../scripts/data/ne_50m_admin_0_countries.zip").resolve())
)
countries = countries[["ADMIN", "geometry"]].rename(columns={"ADMIN": "piece"})
countries["geometry"] = shapely.make_valid(countries.geometry.values)
countries = countries.set_crs(4326, allow_override=True)

with rasterio.open(population_path) as source:
    west, south, east, north = source.bounds
# The raster edges can stick out a hair past the globe. Keep the pieces on it.
west, east = max(west, -180), min(east, 180)
south, north = max(south, -90), min(north, 90)
land = shapely.union_all(countries.geometry.values)
rest = {
    "Rest of world (west)": shapely.box(west, south, 0, north).difference(land),
    "Rest of world (east)": shapely.box(0, south, east, north).difference(land),
}
pieces = pd.concat(
    [
        countries,
        gpd.GeoDataFrame(
            {"piece": list(rest)}, geometry=list(rest.values()), crs=countries.crs
        ),
    ],
    ignore_index=True,
)
print(len(pieces), "pieces")

# %% [markdown]
# ## Break every piece down by quarter-degree cell
#
# `antimeridian="split"` is needed because Russia and Fiji cross the 180 degree
# line. `allow_missing_population_data=True` lets through Antarctica and a few
# tiny islands with no GPW values. Their cells still get rows, with a
# population of `NaN` (unknown), not 0; only pieces entirely off the raster get
# no rows. The sums below skip the `NaN` values. We do not turn on
# `allow_overlaps`, because that would count some people twice and the totals
# below would no longer add up. If the call stops because two countries
# overlap, write that down and trim the overlap.

# %%
by_cell = pe.assign_population_by_cell(
    pieces,
    POPULATION,
    grid=published,
    antimeridian="split",
    allow_partial_coverage=True,
    allow_missing_population_data=True,
)
print(f"{len(by_cell):,} rows")
by_cell.head()

# %% [markdown]
# ## Outside check: add up by cell and compare with CIESIN
#
# Each row is one piece in one cell. Adding the pieces cell by cell should give
# CIESIN's published number. CIESIN stores its counts as 32-bit decimals, which
# carry about seven digits, so we call a cell a match when the two agree to one
# part in a million, or to one hundredth of a person, whichever is larger.
# Cells CIESIN leaves empty (the sea) count as zero.

# %%
ours = by_cell.groupby(["y", "x"])["population"].sum().rename("ours")
table = published.to_dataframe().reset_index().set_index(["y", "x"])
table = table.join(ours).fillna({"published": 0.0, "ours": 0.0})
table["gap"] = table["ours"] - table["published"]
table["allowed"] = np.maximum(1e-6 * table["published"].abs(), 0.01)
table["outside"] = table["gap"].abs() > table["allowed"]

print(f"Cells compared:          {len(table):,}")
print(f"Published total:         {table.published.sum():,.0f}")
print(f"Our total:               {table.ours.sum():,.0f}")
print(f"Largest gap in a cell:   {table.gap.abs().max():,.4f} people")
print(f"Cells outside the bound: {int(table.outside.sum()):,}")

# %% [markdown]
# The cells with the largest gaps, if any:

# %%
worst = table.assign(size=table.gap.abs()).nlargest(15, "size")
worst[["published", "ours", "gap"]].style.format("{:,.4f}")

# %% [markdown]
# ## Inside check: the pieces add up to `assign_population`
#
# Each piece's rows should add up to what `assign_population` counts for the
# same piece, to within about one part in a million.

# %%
direct = pe.assign_population(
    pieces,
    POPULATION,
    antimeridian="split",
    allow_partial_coverage=True,
    allow_missing_population_data=True,
)
inside = pd.DataFrame(
    {
        "by_cell": by_cell.groupby(level=0)["population"].sum(),
        "direct": direct["population"],
    }
).fillna(0.0)
inside["gap"] = inside.by_cell - inside.direct
inside["relative"] = inside.gap.abs() / inside.direct.where(inside.direct > 0)
print(f"Largest relative gap: {inside.relative.max():.2e}")
print(f"Largest gap in people: {inside.gap.abs().max():,.6f}")

# %% [markdown]
# ## Where are the biggest gaps?
#
# If there are cells outside the bound, this map shows them. An empty map is
# the good result.

# %%
bad = table[table.outside].reset_index()
if bad.empty:
    print("No cells are outside the bound.")
else:
    bad["size"] = bad.gap.abs()
    chart = (
        alt.Chart(bad)
        .mark_circle(color=style.ORANGE, opacity=0.7)
        .encode(
            x=alt.X("x:Q", title="Longitude", scale=alt.Scale(domain=[-180, 180])),
            y=alt.Y("y:Q", title="Latitude", scale=alt.Scale(domain=[-90, 90])),
            size=alt.Size("size:Q", title="Gap (people)"),
            tooltip=["x", "y", "published", "ours", "gap"],
        )
        .properties(width=640, height=320)
    )
    # Altair refuses tables over 5,000 rows by default. Lift that limit for
    # this one chart, since a bad run could have more failing cells than that.
    with alt.data_transformers.disable_max_rows():
        chart.display()

# %% [markdown]
# ## What to write down after running it
#
# - The largest gap and the number of cells outside the bound.
# - Whether any piece needed special handling, such as an overlap between two
#   countries.
# - Remember the limits at the top: this checks the arithmetic of sharing
#   people among borders, not the quality of the population estimates.
