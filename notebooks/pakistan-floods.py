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
# # How many people lived in Pakistan's 2022 flood zone?
#
# This notebook adds population counts to a **vector footprint**: map shapes
# (polygons) drawn around an area. The shapes here are flood extents that the
# United Nations Satellite Centre (UNOSAT) mapped from NOAA satellite images
# during the catastrophic Pakistan floods of summer 2022 (event
# FL20220808PAK).
#
# UNOSAT also published how many people it counted as "potentially exposed or
# living close to flooded areas" for each period and province. It used
# **WorldPop 2020** population. We count with the same population source and
# put the numbers side by side.
#
# **What to know first**
#
# - UNOSAT calls its counts preliminary. One is rounded ("about 33 million").
# - The package's `worldpop-global-1km:2020` is the older WorldPop 2020 release
#   UNOSAT used, not the newer R2025A files. That matters: in our own
#   earlier tests, which this notebook does not repeat, other grids gave quite
#   different totals for the July-August shape (about 21 to 24 million for
#   LandScan and GHSL, about 39 million for GPWv4, against 33.6 million here).
#   Most of the flooded land is farmland, which grids place people on very
#   differently.
# - We did not tune anything to fit. The footprints are UNOSAT's own files,
#   with invalid geometry repaired.
#
# **Sources**
#
# - Flood extents and published counts: UNOSAT, FL20220808PAK, through the
#   [Humanitarian Data Exchange](https://data.humdata.org/) (CC BY-SA). Counts
#   come from UNOSAT's maps and its September 8, 2022 assessment.
# - Province boundaries: OCHA Pakistan subnational boundaries (CC BY-IGO).
# - Population: WorldPop and CIESIN, Global 2000-2020 1 km mosaics (CC BY 4.0).

# %%
from pathlib import Path

import altair as alt
import geopandas as gpd
import pandas as pd
import style

import population_exposure as pe

style.apply()

# %% [markdown]
# ## The footprints
#
# The files are too big to keep in the repository. They live in
# `~/data/example-footprints/pakistan-unosat/`:
#
# - `full/x/FL20220808PAK_SHP/`: UNOSAT's full shapefile package, from the
#   [HDX page](https://data.humdata.org/dataset/satellite-detected-water-extents-between-03-and-23-august-2022-over-pakistan)
#   (`FL20220808PAK_SHP.zip`, unzipped).
# - `shp/`: the July-August extent from the
#   [01-29 August HDX page](https://data.humdata.org/dataset/satellite-detected-water-extents-between-01-and-29-august-2022-over-pakistan).
# - `admin/x/`: province boundaries from the
#   [HDX boundaries page](https://data.humdata.org/dataset/cod-ab-pak).
#
# Each period is a separate map of where flood water was seen. UNOSAT printed
# the flooded area on its maps, so we can check that we have the right file.

# %%
ROOT = Path.home() / "data" / "example-footprints" / "pakistan-unosat"
PACKAGE = ROOT / "full" / "x" / "FL20220808PAK_SHP"

# (label, file, published people, published flooded area in square km)
PERIODS = [
    (
        "3-23 Aug",
        PACKAGE / "VIIRS_20220803_20220823_FloodExtent_PAK.shp",
        19_368_010,
        55_063,
    ),
    (
        "25-31 Aug",
        PACKAGE / "VIIRS_20220825_20220831_FloodExtent_PAK.shp",
        23_717_896,
        68_964,
    ),
    (
        "1-7 Sep",
        PACKAGE / "VIIRS_20220901_20220907_FloodExtent_PAK.shp",
        21_814_554,
        59_789,
    ),
    (
        "1 Jul-31 Aug",
        ROOT / "shp" / "VIIRS_20220701_20220831_FloodExtent_PAK.shp",
        33_000_000,
        85_000,
    ),
]


def read_flood(path):
    """Read one flood extent and repair its geometry.

    Args:
        path: Path to a UNOSAT flood-extent shapefile.

    Returns:
        A one-row GeoDataFrame with the flooded area merged into one shape.
    """
    flood = gpd.read_file(path)
    flood = flood[flood.geometry.notna()].copy()
    flood["geometry"] = flood.geometry.make_valid().buffer(0)
    return flood.dissolve().reset_index(drop=True)[["geometry"]]


floods = {label: read_flood(path) for label, path, _, _ in PERIODS}
areas = pd.DataFrame(
    [
        {
            "period": label,
            "our_area_km2": floods[label].to_crs(6933).area.sum() / 1e6,
            "published_area_km2": area,
        }
        for label, _, _, area in PERIODS
    ]
).set_index("period")
areas.round(0)

# %% [markdown]
# This is a check that the total area is consistent, not proof that the shapes
# are identical. Equal areas could still cover different ground. The first three
# areas agree with UNOSAT's printed areas to within 0.2 percent. UNOSAT's
# July-August total is printed only as "about 85,000 square km", and ours is
# within 2 percent of that.
#
# Two other UNOSAT files did not pass this check, so we leave them out.
# UNOSAT's full package holds a 1-31 August extent of about 83,900 square km,
# but its published August table says 75,505. Its July-August file in the full
# package covers about 94,600 square km, not the 85,000 UNOSAT printed. The
# separate HDX download of the July-August extent does match, so we use that.

# %% [markdown]
# ## Add the people
#
# `assign_population()` adds up each population cell's share that falls inside
# the flood shape.
#
# This notebook only reads WorldPop from your saved copies and never downloads
# it for you. If the next cell stops with a missing-file error, run
# `pe.populations.download("worldpop-global-1km:2020")` once (about 1 GB) and try
# again.

# %%
WORLDPOP = pe.populations.download("worldpop-global-1km:2020", offline=True)

rows = []
for label, _, published, _ in PERIODS:
    exposed = pe.assign_population(floods[label], WORLDPOP)
    rows.append(
        {
            "comparison": label,
            "published": published,
            "people": float(exposed["population"].sum()),
        }
    )
national = pd.DataFrame(rows)
national["difference"] = national["people"] / national["published"] - 1
national.round({"people": 0, "difference": 3})

# %% [markdown]
# ## By province
#
# UNOSAT's 3-23 August map also lists a count for each province. We cut the
# flood extent along province lines and count each piece.

# %%
PROVINCES = {
    "Balochistan": 734_410,
    "Islamabad": 8_940,
    "Khyber Pakhtunkhwa": 690_330,
    "Punjab": 7_198_590,
    "Sindh": 10_735_750,
}
boundaries = gpd.read_file(ROOT / "admin" / "x" / "pak_admin1.shp")
boundaries = boundaries[boundaries["adm1_name"].isin(PROVINCES)]
boundaries = boundaries[["adm1_name", "geometry"]].set_index("adm1_name")

flood = floods["3-23 Aug"].to_crs(boundaries.crs)
rows = []
for name, published in PROVINCES.items():
    shape = gpd.GeoDataFrame(
        geometry=[boundaries.loc[name, "geometry"].buffer(0)], crs=boundaries.crs
    )
    piece = (
        gpd.overlay(flood, shape, how="intersection").dissolve().reset_index(drop=True)
    )
    exposed = pe.assign_population(piece[["geometry"]], WORLDPOP)
    rows.append(
        {
            "comparison": name,
            "published": published,
            "people": float(exposed["population"].sum()),
        }
    )
provinces = pd.DataFrame(rows)
provinces["difference"] = provinces["people"] / provinces["published"] - 1
provinces.round({"people": 0, "difference": 3})

# %% [markdown]
# ## Compare with UNOSAT
#
# **Whole country.** All four national counts are within 2 percent of UNOSAT's
# and all four are a little higher (+0.9 to +1.9 percent).
#
# **Provinces.** All five are higher too, from +0.8 percent in Sindh to +5.5
# percent in Islamabad. Islamabad is tiny (about 9,000 people), so a gap of a
# few hundred is a large percentage. Sindh and Punjab hold nearly everyone in
# the flood zone and sit within 2 percent.
#
# **Why a little high?** We cannot say. UNOSAT counted only its cloud-free
# analysis area and used the boundary files of Pakistan's census office. We
# used OCHA's boundaries and did not clip to the cloud-free area. Either could
# add up to a percent or two. UNOSAT's July-August count is printed only as
# "about 33 million" with no stated rounding rule, so we do not read the +1.9
# percent for that period as inside or outside any rounding range.

# %% [markdown]
# ## Chart
#
# One dot per comparison. The dashed line is UNOSAT's published count.

# %%
results = pd.concat([national, provinces], ignore_index=True)
results["group"] = ["Whole country"] * len(national) + ["3-23 Aug, by province"] * len(
    provinces
)
order = results["comparison"].tolist()
domain = [-0.02, 0.08]

dots = (
    alt.Chart(results)
    .mark_circle(size=200, opacity=1)
    .encode(
        y=alt.Y("comparison:N", sort=order, title=None),
        x=alt.X(
            "difference:Q",
            title="Our count compared with UNOSAT's",
            scale=alt.Scale(domain=domain),
            axis=alt.Axis(
                tickCount=6,
                labelExpr="datum.value == 0 ? '0%' : format(datum.value, '+.0%')",
            ),
        ),
        color=alt.Color(
            "group:N",
            scale=alt.Scale(
                domain=["Whole country", "3-23 Aug, by province"],
                range=[style.ORANGE, style.MID],
            ),
            legend=alt.Legend(title=None, orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("comparison:N", title="Comparison"),
            alt.Tooltip("published:Q", title="UNOSAT", format=",.0f"),
            alt.Tooltip("people:Q", title="Our count", format=",.0f"),
            alt.Tooltip("difference:Q", title="Difference", format="+.1%"),
        ],
    )
)
zero = (
    alt.Chart(pd.DataFrame({"x": [0]}))
    .mark_rule(color=style.DARK, strokeDash=[6, 4], strokeWidth=1.5)
    .encode(x=alt.X("x:Q", scale=alt.Scale(domain=domain)))
)
chart = (zero + dots).properties(
    width=520,
    height=300,
    title=alt.Title(
        "People in Pakistan's 2022 flood zones",
        subtitle="Our WorldPop count against UNOSAT's published counts",
    ),
)
chart

# %%
style.save(chart, "pakistan-floods")

# %% [markdown]
# ## What this shows, and what it does not
#
# - Counts are where people live, not who was in the water. Many people left
#   or were not at home.
# - Satellite flood maps miss water under cloud and in dense areas, so the
#   shapes are an estimate too.
# - This match depends on the population grid. UNOSAT used the WorldPop 2020
#   release, and so did we. Other grids, such as GHSL, LandScan and GPW, place
#   people differently on farmland and give very different totals for the same
#   shapes.
# - UNOSAT's numbers are preliminary and are not an independent truth. They are
#   a published analysis that we can follow step by step.
