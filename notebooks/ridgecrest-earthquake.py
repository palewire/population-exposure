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
# # How many people felt the Ridgecrest earthquake?
#
# This notebook adds population counts to a **raster footprint**. A raster is a
# map made of a grid of square cells, and here each cell holds how strongly the
# ground shook, on the Modified Mercalli Intensity (MMI) scale.
#
# The footprint is the shaking map for the magnitude 7.1 earthquake near
# Ridgecrest, California, on July 5, 2019 (local time; July 6 in UTC). The U.S. Geological Survey (USGS)
# publishes it, and USGS also published how many people its PAGER system
# estimated lived at each level of shaking. That gives us a published answer to
# compare with. We run `population-exposure` on the same map and see how close
# it gets.
#
# **Sources**
#
# - Shaking map: [USGS PAGER, event ci38457511](https://earthquake.usgs.gov/product/losspager/ci38457511/us/1562429005114/grid.xml).
#   U.S. government information is public domain unless noted otherwise.
# - Population: LandScan 2017 ambient population from Oak Ridge National
#   Laboratory. "Ambient" means the average number of people present over a
#   day, not where they sleep. USGS does not say which LandScan year PAGER used.
#   2017 is our best inference, so a small gap from PAGER is expected.

# %%
from pathlib import Path

import pandas as pd
import style

import population_exposure as pe

style.apply()

# %% [markdown]
# ## The footprint
#
# The shaking map is a small GeoTIFF that already lives in this repository's
# test fixtures, so there is nothing to download.

# %%
FOOTPRINT = Path("..") / "tests" / "fixtures" / "pager_ridgecrest" / "mmi.tif"
POPULATION = "landscan-global:2017"

# %% [markdown]
# ## Add the people
#
# `assign_population()` lines up the population grid with the shaking grid.
#
# This notebook only reads LandScan from your saved copies and never downloads
# it for you. ORNL's download form asks who is downloading, so the answers
# should be yours. If the next cell stops with a missing-file error, download
# the file once with your own details and run the notebook again:
#
# ```python
# pe.populations.download(
#     "landscan-global:2017",
#     landscan_email="you@example.com",
#     landscan_primary_use="Analyst",
#     landscan_sector="Other",
# )
# ```

# %%
population_path = pe.populations.download(POPULATION, offline=True)
exposed = pe.assign_population(FOOTPRINT, population_path)
mmi = exposed.footprint
people = exposed.population
print(f"People in the whole shaking map: {float(people.sum()):,.0f}")

# %% [markdown]
# ## Count people at each level of shaking
#
# MMI is a scale from I (not felt) to X (extreme). Each level covers the values
# from 0.5 below it to 0.5 above it. For example, level VI is 5.5 up to, but not
# including, 6.5.

# %%
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
# The numbers PAGER published for the same event, from level I to level X.
PAGER = [0, 10642442, 17902502, 21545813, 601968, 1721, 44915, 200, 0, 0]

rows = []
for level, published in enumerate(PAGER, start=1):
    in_band = (mmi >= level - 0.5) & (mmi < level + 0.5)
    rows.append(
        {
            "level": ROMAN[level - 1],
            "population_exposure": float(people.where(in_band).sum()),
            "pager": published,
        }
    )
comparison = pd.DataFrame(rows)
comparison["difference"] = comparison["population_exposure"] - comparison["pager"]
comparison.round(0).style.format(
    dict.fromkeys(["population_exposure", "pager", "difference"], "{:,.0f}")
)

# %% [markdown]
# ## Compare with PAGER
#
# The totals are the quickest check. Then look level by level.

# %%
ours_total = comparison["population_exposure"].sum()
pager_total = comparison["pager"].sum()
print(f"population-exposure: {ours_total:,.0f}")
print(f"PAGER:               {pager_total:,.0f}")
print(f"Gap:                 {ours_total / pager_total - 1:+.2%}")

# %% [markdown]
# The totals land within a fraction of a percent. Levels II through V, where
# nearly everyone is, are within about 12 percent. The strongest levels hold
# tens of thousands of people in total (level VII alone is 33,041 in our count
# and 44,915 in PAGER's), so a few cells moving from one level to the next
# changes the counts a lot. Level VI is the biggest relative gap: we count 8,888
# people and PAGER published 1,721. We cannot say why from the published
# material. USGS does not name PAGER's population year or how it assigns people
# to shaking levels, so this notebook shows the gap and does not explain it away.

# %% [markdown]
# ## What this shows, and what it does not
#
# - The counts come from a 2017 ambient population grid, not from who was
#   awake and in the area at 8:19 p.m. Pacific time on July 5, 2019.
# - PAGER does not name its LandScan year or spell out how it assigns people to
#   shaking levels. We match its total closely and the large levels roughly. We
#   do not claim to reproduce it exactly.
# - Shaking levels here are the mean values on the published map. Real shaking
#   varies block by block.
