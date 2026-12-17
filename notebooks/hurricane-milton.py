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
# # How many people lived in Hurricane Milton's strongest winds?
#
# This notebook adds population counts to a **vector footprint**: map shapes
# (polygons) drawn around an area. The shapes here are the wind swaths the
# National Hurricane Center (NHC) published for Hurricane Milton, which struck
# Florida in October 2024. A swath is the area the storm's winds actually
# crossed, built after the fact from measurements.
#
# The U.S. Census Bureau published its own count of people exposed to Milton's
# winds in its
# [post-landfall report](https://www2.census.gov/topics/preparedness/events/hurricanes/milton/post-landfall-report-hurricane-milton.pdf):
# **3,616,066** people in hurricane-force winds (64 knots and up) and
# **21,547,613** in tropical-storm-force winds (34 knots and up). Census used
# NHC data from October 10, 2024 and its own gridded population. We run the
# same kind of count with several public population sources and see where we
# land.
#
# **Sources**
#
# - Wind swath: [NHC best-track GIS data, AL142024](https://www.nhc.noaa.gov/gis/).
#   NOAA information is public domain unless noted otherwise. This is the
#   final swath from the post-season data, which can differ a little from the
#   October 10 version Census used.
# - Population: each source is a different estimate. Read
#   `pe.populations.info()` before you choose one for a story.

# %%
from pathlib import Path

import altair as alt
import geopandas as gpd
import pandas as pd
import style

import population_exposure as pe

style.apply()

# %% [markdown]
# ## The footprint
#
# The swath file is too big to keep in the repository. It is an NHC download
# kept in `~/data/example-footprints/milton/`. To get it, download
# `al142024_best_track.zip` from the NHC link above and put it there.

# %%
SWATH = (
    Path.home() / "data" / "example-footprints" / "milton" / "al142024_best_track.zip"
)
winds = gpd.read_file(f"zip://{SWATH}", layer="AL142024_windswath")
winds[["RADII"]].assign(area_square_degrees=winds.geometry.area.round(1))

# %% [markdown]
# Each polygon is one wind speed: 34, 50 or 64 knots, where a knot is about
# 1.15 miles per hour. The 64-knot shapes are the hurricane-force winds. A
# swath can be several pieces, so we merge each wind speed into one shape.

# %%
hurricane_force = winds[winds["RADII"] == 64].dissolve()
tropical_storm_force = winds[winds["RADII"] == 34].dissolve()

# %% [markdown]
# ## Add the people
#
# The NHC files label their coordinates with a plain sphere, not the usual
# Earth shape, so the package stops and asks us to say reprojection is fine
# (`allow_reprojection=True`). The shift is far smaller than a population cell.

# %%
CENSUS = {64: 3_616_066, 34: 21_547_613}
SOURCES = [
    "ghsl-r2023a-mollweide-1km:2020",
    "gpwv4-r11-count:2020",
    "landscan-global:2020",
    "landscan-global:2024",
]

rows = []
for knots, footprint in [(64, hurricane_force), (34, tropical_storm_force)]:
    for selection in SOURCES:
        exposed = pe.assign_population(footprint, selection, allow_reprojection=True)
        rows.append(
            {
                "knots": knots,
                "source": selection,
                "people": float(exposed["population"].sum()),
                "census": CENSUS[knots],
            }
        )
results = pd.DataFrame(rows)
results["difference"] = results["people"] / results["census"] - 1
results.round({"people": 0, "difference": 3})

# %% [markdown]
# ## Compare with Census
#
# **Hurricane-force winds.** Every source lands within about 11 percent of the
# Census count, and LandScan 2024 is within 1 percent. That is the kind of
# agreement we hoped for, since these are different population estimates
# computed on different grids. The sources differ among themselves by about as
# much as they differ from Census.
#
# **Tropical-storm-force winds.** We count 13 to 14 million people. Census
# counts 21.5 million, so we are about 40 percent low and no choice of source
# closes that. We do not know why. The two analyses may have used differently
# shaped 34-knot areas (Census used the swath as of October 10, we use the
# final one), or Census may have counted people differently in the wide
# outer band. We have not found the cause, and it should be run down before
# anyone cites this number. The hurricane-force match should not be read as
# proof that the whole method matches Census.

# %% [markdown]
# ## Chart
#
# One dot per population source, with Census as the vertical line.

# %%
LABELS = {
    "ghsl-r2023a-mollweide-1km:2020": "GHSL 2020",
    "gpwv4-r11-count:2020": "GPWv4 2020",
    "landscan-global:2020": "LandScan 2020 (ambient)",
    "landscan-global:2024": "LandScan 2024 (ambient)",
}
hurricane = results[results["knots"] == 64].copy()
hurricane["label"] = hurricane["source"].map(LABELS)
hurricane["people_label"] = hurricane["people"].map("{:,.0f}".format)

order = hurricane.sort_values("people")["label"].tolist()
dots = (
    alt.Chart(hurricane)
    .mark_circle(size=220, opacity=1)
    .encode(
        y=alt.Y("label:N", sort=order, title=None),
        x=alt.X(
            "people:Q",
            title="People in hurricane-force winds",
            scale=alt.Scale(domain=[3_000_000, 3_800_000]),
            axis=alt.Axis(format="~s", tickCount=5),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Source"),
            alt.Tooltip("people:Q", title="People", format=",.0f"),
            alt.Tooltip("difference:Q", title="Versus Census", format="+.1%"),
        ],
    )
)
census_line = (
    alt.Chart(pd.DataFrame({"people": [CENSUS[64]], "text": ["Census: 3,616,066"]}))
    .mark_rule(color=style.DARK, strokeWidth=2, strokeDash=[6, 4])
    .encode(x=alt.X("people:Q", scale=alt.Scale(domain=[3_000_000, 3_800_000])))
)
census_text = (
    alt.Chart(pd.DataFrame({"people": [CENSUS[64]], "text": ["Census Bureau: 3.62M"]}))
    .mark_text(align="right", dx=-6, dy=-120, color=style.DARK, fontSize=12)
    .encode(
        x=alt.X("people:Q", scale=alt.Scale(domain=[3_000_000, 3_800_000])),
        text="text:N",
    )
)
chart = (census_line + census_text + dots).properties(
    width=520,
    height=220,
    title=alt.Title(
        "People in Hurricane Milton's hurricane-force winds",
        subtitle="Four population sources against the U.S. Census Bureau count",
    ),
)
chart

# %%
style.save(chart, "hurricane-milton")

# %% [markdown]
# ## What this shows, and what it does not
#
# - The counts are where people live (or, for LandScan, are present on an
#   average day), not who was in the winds during the storm. Many people
#   evacuated.
# - The swath is the NHC's best reconstruction. It is not a measurement at
#   every address.
# - The tropical-storm-force gap with Census is unexplained.
