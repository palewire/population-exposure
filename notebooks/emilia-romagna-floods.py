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
# # How many people lived in the Emilia-Romagna flood zones?
#
# This notebook adds population counts to a **vector footprint**: map shapes
# (polygons) drawn around an area. The shapes here are the flooded areas that
# the European Union's Copernicus Emergency Management Service mapped after the
# floods that hit Emilia-Romagna, Italy, in May 2023 (activation
# [EMSR664](https://mapping.emergency.copernicus.eu/activations/EMSR664/)).
#
# Copernicus also published a count of people affected in each area. Those
# counts came from the same service's own population layer. We run the same
# kind of count with the package and put the two side by side.
#
# **What to know before reading the results**
#
# - Copernicus rounds its counts. They look like two significant figures
#   (7,200, 3,900, 11,000), so each published number really stands for a small
#   range. The chart shows that range.
# - Copernicus does not say which release of its population grid it used. We
#   use the current 100 m grid (GHS-POP R2023A, year 2020). We did not tune the
#   choice to fit the published numbers.
#
# **Sources**
#
# - Flood shapes and published counts: Copernicus EMS rapid mapping,
#   EMSR664, grading products for areas of interest 1 to 7. Contains
#   Copernicus EMS data © European Union. Area 8 (Montalbano) has no
#   published count, so it is left out.
# - Population: [GHS-POP R2023A](https://human-settlement.emergency.copernicus.eu/),
#   100 m, 2020, from the European Commission's Joint Research Centre.
#   Reuse is allowed with credit.

# %%
from pathlib import Path

import altair as alt
import geopandas as gpd
import pandas as pd
import rasterio
import style
from rasterio.merge import merge

import population_exposure as pe

style.apply()

# %% [markdown]
# ## The footprints
#
# The flood shapes and the grid are too big to keep in the repository. They
# live in `~/data/`:
#
# - `~/data/example-footprints/emsr664/all/`: one folder per area, from the
#   "grading product" zip for each area on the EMSR664 page.
# - `~/data/ghsl-100m-tiles/x/`: the two GHS-POP tiles that cover the region,
#   `R4_C19` and `R4_C20`, from the
#   [JRC download page](https://human-settlement.emergency.copernicus.eu/download.php).
#
# The package reads one file, so the next cell stitches the two tiles into a
# single GeoTIFF the first time it runs.

# %%
DATA = Path.home() / "data"
FLOODS = DATA / "example-footprints" / "emsr664" / "all"
TILES = sorted((DATA / "ghsl-100m-tiles" / "x").glob("*R4_C*.tif"))
GRID = DATA / "ghsl-100m-tiles" / "ghsl100_emilia_romagna_2020.tif"

if not GRID.exists():
    sources = [rasterio.open(path) for path in TILES]
    mosaic, transform = merge(sources)
    profile = sources[0].profile | {
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": transform,
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(GRID, "w", **profile) as out:
        out.write(mosaic)
    for source in sources:
        source.close()
GRID

# %% [markdown]
# Copernicus's published counts, from each area's summary table. The bounds
# assume the numbers were rounded to two significant figures: for example,
# "7,200" could be anything from 7,150 to 7,250. Rounding to two figures is
# finer below 10,000 than above it, so "10,000" can only mean 9,950 to 10,500.

# %%
PUBLISHED = pd.DataFrame(
    [
        (1, "Forlì", 11_000, 10_500, 11_500),
        (2, "Lugo", 10_000, 9_950, 10_500),
        (3, "Castel Bolognese", 7_200, 7_150, 7_250),
        (4, "Faenza", 3_900, 3_850, 3_950),
        (5, "Cesena", 20, 19.5, 20.5),
        (6, "Budrio", 150, 145, 155),
        (7, "Ravenna", 7_000, 6_950, 7_050),
    ],
    columns=["area", "name", "published", "low", "high"],
).set_index("area")

# %%
shapes = {}
for path in sorted(FLOODS.rglob("*observedEventA*.json")):
    number = int(path.name.split("AOI")[1][:2])
    if number not in PUBLISHED.index:
        continue
    flooded = gpd.read_file(path)
    flooded = flooded[flooded.geometry.notna()].to_crs("ESRI:54009")
    flooded["geometry"] = flooded.geometry.make_valid().buffer(0)
    # The flood polygons overlap one another in the files. Merging them means
    # nobody is counted twice.
    shapes[number] = flooded.dissolve()
assert set(shapes) == set(PUBLISHED.index), "A flood area's files are missing"
len(shapes)

# %% [markdown]
# ## Add the people
#
# We reproject each footprint into the grid's own coordinate system first, then
# let `assign_population()` add up each cell's share that falls inside the
# flood shape.

# %%
rows = []
for number, footprint in shapes.items():
    exposed = pe.assign_population(footprint, GRID)
    rows.append({"area": number, "people": float(exposed["population"].sum())})
results = PUBLISHED.join(pd.DataFrame(rows).set_index("area"))
results["difference"] = results["people"] / results["published"] - 1
results["inside_range"] = results["people"].between(results["low"], results["high"])
results.round({"people": 0, "difference": 3})

# %%
total = results[["published", "people", "low", "high"]].sum()
total_row = pd.DataFrame(
    {
        "published": [total["published"]],
        "people": [round(total["people"])],
        "difference": [total["people"] / total["published"] - 1],
        "low": [total["low"]],
        "high": [total["high"]],
    },
    index=["All seven"],
)
total_row.round({"difference": 3})

# %% [markdown]
# ## Compare with Copernicus
#
# **Where we agree.** The biggest area, Forlì, lands inside its rounding
# range, and Lugo is 2 percent under its lower bound. Across all seven areas
# our total is within about 2 percent of Copernicus's, though just under the
# lowest total its rounding allows (38,565).
#
# **Where we do not.** Lugo, Castel Bolognese, Faenza, Cesena, Budrio and
# Ravenna fall outside their rounding ranges: from about 3 to 7 percent off for the
# larger areas, and by 4 and 45 people in the two tiny ones. Rounding does not
# explain those gaps.
#
# We cannot say why. Copernicus does not state which release of its population
# grid it used or exactly how it counts, and none of the grids we tried
# (GHS-POP R2023A for 2015, 2020 and 2025, and the older 250 m R2019A) matched
# all seven areas. We report all of that instead of picking the version that
# looks best.

# %% [markdown]
# ## Chart
#
# One row per area. The grey bar is the range the published number could
# really stand for. The dot is our count.

# %%
plot = results.reset_index()
plot["low_diff"] = plot["low"] / plot["published"] - 1
plot["high_diff"] = plot["high"] / plot["published"] - 1
order = plot.sort_values("published", ascending=False)["name"].tolist()
domain = [-0.35, 0.12]

bands = (
    alt.Chart(plot)
    .mark_bar(color=style.LIGHT, height=14)
    .encode(
        y=alt.Y("name:N", sort=order, title=None),
        x=alt.X(
            "low_diff:Q",
            scale=alt.Scale(domain=domain),
            title="Our count compared with Copernicus's",
            axis=alt.Axis(
                tickCount=6,
                labelExpr="datum.value == 0 ? '0%' : format(datum.value, '+.0%')",
            ),
        ),
        x2="high_diff:Q",
    )
)
zero = (
    alt.Chart(pd.DataFrame({"x": [0]}))
    .mark_rule(color=style.DARK, strokeDash=[6, 4], strokeWidth=1.5)
    .encode(x=alt.X("x:Q", scale=alt.Scale(domain=domain)))
)
dots = (
    alt.Chart(plot)
    .mark_circle(size=200, opacity=1)
    .encode(
        y=alt.Y("name:N", sort=order),
        x=alt.X("difference:Q", scale=alt.Scale(domain=domain)),
        tooltip=[
            alt.Tooltip("name:N", title="Area"),
            alt.Tooltip("published:Q", title="Copernicus", format=",.0f"),
            alt.Tooltip("people:Q", title="Our count", format=",.0f"),
            alt.Tooltip("difference:Q", title="Difference", format="+.1%"),
        ],
    )
)
chart = (bands + zero + dots).properties(
    width=520,
    height=260,
    title=alt.Title(
        "People in the May 2023 Emilia-Romagna flood zones",
        subtitle="Our count against Copernicus's. Grey is the rounding range.",
    ),
)
chart

# %%
style.save(chart, "emilia-romagna-floods")

# %% [markdown]
# ## What this shows, and what it does not
#
# - The counts are where people live, not who was in the water. Flood maps
#   made from satellite images miss water under trees and between buildings,
#   so the shapes are an estimate too.
# - The tiny areas (Cesena, Budrio) hold fewer than 200 people, so a gap of a
#   few dozen is a big percentage and a small number of people.
# - A 100 m grid gives much better counts than the 1 km grids for shapes this
#   small. On the 1 km grids the package supports, a similar count for Castel
#   Bolognese came out 13 to 49 percent low.
# - Copernicus's own counts are not an independent truth. Both counts are
#   estimates built from the same kind of population grid.
