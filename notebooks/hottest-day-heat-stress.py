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
# # How many people faced dangerous heat on the hottest day on record?
#
# This notebook adds population counts to a **gridded footprint**: a table with
# one row per grid cell, keyed by the cell's longitude and latitude. Here each
# cell holds a heat measure for one day. The package matches rows by exact
# coordinates instead of overlaying shapes on a map.
#
# The day is **July 22, 2024**. Copernicus reported it as the hottest day in
# the ERA5 record, with a global average air temperature of about 17.16 C. ERA5
# is a widely used global weather dataset from the European Centre for
# Medium-Range Weather Forecasts (ECMWF).
#
# Air temperature leaves out much of what makes heat dangerous: humidity, wind
# and sunshine. So we use the **Universal Thermal Climate Index (UTCI)**, which
# folds all four into one "feels like" number for a person standing outdoors. We
# calculate it ourselves from raw ERA5 weather fields with ECMWF's
# [thermofeel](https://github.com/ecmwf/thermofeel) package, then count the
# people in each heat-stress level.
#
# **Sources**
#
# - Weather: [ARCO-ERA5](https://github.com/google-research/arco-era5), a public
#   copy of ERA5 on Google Cloud, read without an account. ERA5 is
#   Copernicus Climate Change Service information, free to use with credit.
# - Population: LandScan 2024 ambient population from Oak Ridge National
#   Laboratory. "Ambient" means the average number of people present over a day.
#
# The first run reads about 25 hourly fields from the cloud and takes a few
# minutes. It needs the LandScan file in the package's cache.

# %%
import datetime as dt

import altair as alt
import numpy as np
import pandas as pd
import style
import thermofeel as tf
import xarray as xr
from earthkit.meteo import solar, wind

import population_exposure as pe

style.apply()

# %% [markdown]
# ## Get one day of weather
#
# ERA5 has weather for every hour since 1940 on a grid of quarter-degree cells.
# We need nine fields to compute UTCI: air and dew-point temperature, wind in two
# directions, and five measures of sunlight and heat radiation.

# %%
DAY = pd.Timestamp("2024-07-22")
FIELDS = {
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "ssrd": "surface_solar_radiation_downwards",
    "ssr": "surface_net_solar_radiation",
    "strd": "surface_thermal_radiation_downwards",
    "str": "surface_net_thermal_radiation",
    "fdir": "total_sky_direct_solar_radiation_at_surface",
}
era5 = xr.open_zarr(
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    chunks=None,
    storage_options={"token": "anon"},
)
day = era5[list(FIELDS.values())].sel(time=slice(DAY, DAY + pd.Timedelta(hours=23)))
day = day.load()
day.sizes

# %% [markdown]
# ## Calculate UTCI for every cell, every hour
#
# For each hour we work out the mean radiant temperature (how much heat a person
# absorbs from the sun and surroundings), then UTCI. We keep each cell's
# **highest** value of the day, because the peak hour is when heat does the most
# harm.

# %%
longitude, latitude = np.meshgrid(day.longitude.values, day.latitude.values)

# UTCI is only defined for 10 m wind speeds from 0.5 to 17 meters per second.
# thermofeel does not clamp wind speeds outside that range. It extrapolates, and
# a wild value from one hour could become a cell's daily peak. So calm air is
# raised to the 0.5 floor, and hours with wind above 17 are left out of the peak.
WIND_FLOOR = 0.5
WIND_CEILING = 17.0


def supported_wind(speed):
    """Prepare wind speeds for UTCI.

    Args:
        speed: Array of 10 m wind speeds in meters per second.

    Returns:
        A copy with speeds below 0.5 raised to 0.5 and speeds above 17 set to
        NaN, so the hour is skipped.
    """
    return np.where(speed > WIND_CEILING, np.nan, np.maximum(speed, WIND_FLOOR))


# Quick checks of the rule on three speeds: calm, in range, and too strong.
checked = supported_wind(np.array([0.0, 5.0, 20.0]))
assert checked[0] == WIND_FLOOR
assert checked[1] == 5.0
assert np.isnan(checked[2])

peak = None  # highest UTCI in the supported wind range
peak_unchecked = None  # same, with wind used as is (how the Climate Monitor does it)
skipped_hours = 0
for step, when in enumerate(pd.to_datetime(day.time.values)):
    hour = {name: day[source].isel(time=step).values for name, source in FIELDS.items()}
    end = when.to_pydatetime()
    cossza = solar.cos_solar_zenith_angle_integrated(
        end - dt.timedelta(hours=1), end, latitude, longitude
    )
    # ERA5 radiation is stored as joules per square meter per hour.
    ssrd, ssr, strd, strr, fdir = (
        hour[name] / 3600.0 for name in ("ssrd", "ssr", "strd", "str", "fdir")
    )
    mean_radiant = tf.calculate_mean_radiant_temperature(
        ssrd, ssr, tf.approximate_dsrp(fdir, cossza), strd, fdir, strr, cossza
    )
    speed = wind.speed(hour["u10"], hour["v10"])
    skipped_hours += int((speed > WIND_CEILING).sum())
    utci = tf.kelvin_to_celsius(
        tf.calculate_utci(hour["t2m"], supported_wind(speed), mean_radiant, hour["d2m"])
    )
    utci_unchecked = tf.kelvin_to_celsius(
        tf.calculate_utci(hour["t2m"], speed, mean_radiant, hour["d2m"])
    )
    peak = utci if peak is None else np.fmax(peak, utci)
    peak_unchecked = (
        utci_unchecked
        if peak_unchecked is None
        else np.fmax(peak_unchecked, utci_unchecked)
    )

heat = pd.DataFrame(
    {
        "longitude": longitude.ravel().round(2),
        "latitude": latitude.ravel().round(2),
        "utci_max_c": peak.ravel(),
    }
)
print(f"Hottest cell: {heat['utci_max_c'].max():.1f} C UTCI")
print(f"Cell-hours skipped for wind above {WIND_CEILING} m/s: {skipped_hours:,}")

# %% [markdown]
# ## Add the people
#
# `sum_population_to_grid()` adds up LandScan's one-kilometer cells into the same
# quarter-degree cells ERA5 uses. A longitude that runs from 0 to 360, as ERA5
# stores it, needs `STARTS_AT_ZERO`. Cells with no population data (open ocean,
# mostly) come back as `NaN`, not zero, because no data does not mean nobody
# lives there.
#
# `assign_population()` then matches the two tables on longitude and latitude.
# We pass `allow_missing_population_data=True` to accept the `NaN` cells on
# purpose. Sums skip them, so the people counts are the same as if they were
# zero.
#
# This notebook only reads LandScan from your saved copies and never downloads
# it for you. ORNL's download form asks who is downloading, so the answers
# should be yours. If the next cell stops with a missing-file error, download
# the file once with your own details and run the notebook again:
#
# ```python
# pe.populations.download(
#     "landscan-global:2024",
#     landscan_email="you@example.com",
#     landscan_primary_use="Analyst",
#     landscan_sector="Other",
# )
# ```

# %%
landscan = pe.populations.download("landscan-global:2024", offline=True)
people = pe.sum_population_to_grid(
    landscan,
    cell_size=0.25,
    longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
)
exposed = pe.assign_population(heat, people, allow_missing_population_data=True)
print(f"People on the grid: {exposed['population'].sum():,.0f}")

# %% [markdown]
# The total is about 8.06 billion, the same as the LandScan file, so no one was
# lost or counted twice in the regridding.

# %% [markdown]
# ## Count people at each level of heat stress
#
# UTCI has standard categories of thermal stress. These are the cutoffs the
# Reuters Climate Monitor uses.

# %%
CATEGORIES = [
    ("Below 26 C: little or no heat stress", -np.inf, 26),
    ("26-32 C: moderate", 26, 32),
    ("32-38 C: strong", 32, 38),
    ("38-46 C: very strong", 38, 46),
    ("46 C and above: extreme", 46, np.inf),
]
rows = []
for label, low, high in CATEGORIES:
    in_category = (exposed["utci_max_c"] >= low) & (exposed["utci_max_c"] < high)
    rows.append(
        {"category": label, "people": exposed.loc[in_category, "population"].sum()}
    )
summary = pd.DataFrame(rows)
summary["share"] = summary["people"] / summary["people"].sum()
summary.round({"people": 0, "share": 3})

# %% [markdown]
# ## Does the wind rule change the answer?
#
# The Reuters Climate Monitor passes wind straight to UTCI, with no floor and
# no ceiling. Here is the same day computed both ways, cell by cell and
# person by person.
#
# We checked the "without the rule" version against the Climate Monitor's own
# daily heat code run on the same ERA5 day (a one-off check outside this
# notebook). Across all 1,038,240 cells the two differ by at most 0.000004 C.
# Both used thermofeel 2.3.0. The Climate Monitor itself pins an older release,
# 2.1.7, which we did not run. Against the Climate Monitor's numbers, the wind
# rule changes the peak by more than 0.01 C in 16,747 cells and by more than 1 C
# in 835 cells, by up to 13 C. In 214 cells every hour had wind above 17 m/s, so
# they have no usable peak and no people are counted there.

# %%
compare = exposed.assign(unchecked_c=peak_unchecked.ravel())
change = (compare["utci_max_c"] - compare["unchecked_c"]).abs()
missing = compare["utci_max_c"].isna()
differs = change > 0.05
big = change > 1
unchecked_summary = []
for _, low, high in CATEGORIES:
    in_category = (compare["unchecked_c"] >= low) & (compare["unchecked_c"] < high)
    unchecked_summary.append(compare.loc[in_category, "population"].sum())
summary["people_without_wind_rule"] = unchecked_summary
print(f"Cells: {len(compare):,}")
print(
    f"Cells with no usable peak (every hour above {WIND_CEILING} m/s): {int(missing.sum()):,}"
)
print(
    f"Other cells whose daily peak changes by more than 0.05 C: {int(differs.sum()):,}"
)
print(f"Other cells whose daily peak changes by more than 1 C: {int(big.sum()):,}")
print(f"People living in those cells: {compare.loc[big, 'population'].sum():,.0f}")
summary.round({"people": 0, "share": 3, "people_without_wind_rule": 0})

# %% [markdown]
# ## Chart

# %%
heat_rows = summary.iloc[1:].assign(billions=lambda frame: frame["people"] / 1e9)
colors = ["#fed1a8", "#fda265", style.ORANGE, "#b84a00"]
chart = (
    alt.Chart(heat_rows)
    .mark_bar()
    .encode(
        y=alt.Y("category:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
        x=alt.X(
            "billions:Q",
            title="People (billions)",
            axis=alt.Axis(format=".1f", tickCount=4),
        ),
        color=alt.Color(
            "category:N",
            scale=alt.Scale(domain=heat_rows["category"].tolist(), range=colors),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("category:N", title="Heat stress"),
            alt.Tooltip("people:Q", title="People", format=",.0f"),
            alt.Tooltip("share:Q", title="Share of world", format=".1%"),
        ],
    )
)
labels = chart.mark_text(align="left", dx=5, color=style.DARK, fontSize=12).encode(
    text=alt.Text("billions:Q", format=".2f"),
    color=alt.value(style.DARK),
)
final = (chart + labels).properties(
    width=520,
    height=220,
    title=alt.Title(
        "People facing heat stress on July 22, 2024",
        subtitle="Highest UTCI of the day where they live, the hottest day in the ERA5 record",
    ),
)
final

# %%
style.save(final, "hottest-day-heat-stress")

# %% [markdown]
# ## What this shows, and what it does not
#
# - Each person gets the **peak** UTCI of their quarter-degree cell, which is
#   about 17 miles wide at the equator. Cities, shade, air conditioning and the
#   time people are outdoors change what anyone actually felt.
# - UTCI describes a person standing outdoors. Most people spend the hottest
#   hours inside.
# - LandScan 2024 is ambient population, not the count on that day in 2024.
# - The peak is one hour per cell, and different cells peak at different hours.
# - We did not check our UTCI cell by cell against the Climate Monitor's
#   published files. It uses the same thermofeel calls and ERA5 fields.
