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
# 1.15 miles per hour. The 64-knot shapes are the hurricane-force winds.
#
# Watch out: each shape is a ring that leaves out the faster winds inside it.
# The 34-knot shape has a hole where the 50- and 64-knot winds blew. To count
# everyone in tropical-storm-force winds (34 knots **or more**) we have to merge
# all the shapes. Using only the 34-knot ring would skip Tampa and Orlando.

# %%
hurricane_force = winds[winds["RADII"] == 64].dissolve()
tropical_storm_force = winds.dissolve()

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
# **Hurricane-force winds.** The four sources run from 11 percent below to 1
# percent below the Census count. LandScan 2024 is the closest.
#
# **Tropical-storm-force winds.** Now that every wind band is counted, the
# sources run from 8 percent to 18 percent above the Census count.
#
# These are different population estimates computed on different grids, so they
# should not agree exactly, and the gaps are about as big as the differences
# among the sources themselves. We cannot close the gap further because Census
# used its own population grid, the Gridded Environmental Impacts Frame, which
# we do not have. We also used the final swath published after the season. Census
# used the version NHC issued on October 10, 2024, which covers a smaller area.
# We checked that version from a web archive copy. It lowers every count by 2 to
# 5 percent, which helps the tropical-storm number and hurts the hurricane one.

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
# - The gaps with Census come from different population grids and a different
#   version of the swath. We cannot remove them.
