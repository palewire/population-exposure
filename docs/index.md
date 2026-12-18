# population-exposure

Add population counts to footprint tables, map shapes (polygons), and raster cells. The footprint is the area you want a population count for, such as a storm's path, an alert zone or a county. It can be a table of rows, a set of map shapes, or a raster. A raster is a map made of a grid of square cells, each holding one number.

## Installation

```console
pip install population-exposure
```

Python 3.12 or newer is required.

## Quick start with a registry source

Pass a `source-id:YYYY` choice directly to `assign_population()`. If there is
no checked copy, Python warns before downloading. The warning shows the source,
year, estimated download size, and where the file will be cached. Later calls
reuse the checked copy without another download warning.

This example uses the observed wind swath (the area the storm's winds actually
crossed) for 2024 Hurricane Helene, published by the
[National Hurricane Center](https://www.nhc.noaa.gov/gis/). It is a map made
after the storm from measured data, not a forecast cone. A wind speed of
64 knots is hurricane force. The result uses a **2020 WorldPop residential
baseline**, not a count of the people who were there during the 2024 storm.
Check `pe.populations.info()` for the source's limitations, and report the
source and year with your result.

```python
import geopandas as gpd

import population_exposure as pe

population_selection = "worldpop-global-1km:2020"
url = "zip+https://www.nhc.noaa.gov/gis/best_track/al092024_best_track.zip"
winds = gpd.read_file(url, layer="AL092024_windswath")
hurricane_force = winds[winds["RADII"] == 64].dissolve()
exposed = pe.assign_population(hurricane_force, population_selection)
print(
    f"{population_selection} residential baseline: {exposed['population'].sum():,.1f}"
)
```

NWS information is public domain unless specifically noted otherwise; see the
[NOAA/NWS use terms](https://www.weather.gov/disclaimer).

## Population registry

The built-in registry is a short, hand-picked list of population-count sources.
Pick one with its exact `source-id:YYYY` name, such as `worldpop-global-1km:2020`.
Before you download anything, `pe.populations.info()` shows the source's
license, how to cite it, its known weak spots, and how big the download is. The
package runs basic checks on each downloaded or registered file. It checks
the shape of the grid, that the count values are valid, and that the total is in
a believable range. Some download paths also skip the check of the year marker
in the file. These checks are not a scientific review, and they do not prove the
file really came from the publisher.

| Source | Population, years, and grid | How counts are placed | Choose it for | Access and main limitation |
| --- | --- | --- | --- | --- |
| [`worldpop-global-1km`](https://doi.org/10.5258/SOTON/WP00647) | **Residential**, modeled estimates.<br>2000-2020, yearly.<br>30 arc-seconds (about 1 km). | The archived, unconstrained Global 2000-2020 1 km mosaic, not its separately published UN-adjusted branch. | Annual residential estimates. | Automatic CC BY download (about 0.8-1.2 GB/year).<br>**Limitation:** annual model layers, not annual local census observations. |
| [`ghsl-r2023a-mollweide-1km`](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE) | **Residential**, modeled and harmonized estimates.<br>1975-2020, five-year epochs.<br>1 km World Mollweide equal-area grid. | Census and administrative totals are distributed with built-up data. | Comparable historical residential snapshots and area-based work. | Automatic download under the [European Commission reuse notice](https://eur-lex.europa.eu/eli/dec/2011/833/oj).<br>**Limitation:** not independent of built-up footprints; nominal cell size is not source-total precision. |
| [`gpwv4-r11-count`](https://doi.org/10.7927/H4JW8BX5) | **Residential** reference-year estimates.<br>2000-2020, five-year epochs.<br>30 arc-seconds (about 1 km). | Census and register totals are allocated proportionally from source units. | A transparent census-based baseline. | CC BY download with Earthdata authentication (about 405 MB/epoch).<br>**Limitation:** source units vary by place; 1 km cells are not 1 km enumeration. |
| [`landscan-global`](https://doi.org/10.48690/1532445) | **Ambient**, un-warned average 24-hour presence.<br>2000-2024 yearly, then 2026 (no 2025 release).<br>30 arc-seconds (about 1 km). | Ambient counts estimate where people may be present, rather than home residence. | Disaster response and presence-style exposure. | Download through ORNL's form under CC BY 4.0 (about 130 MB/year).<br>**Limitation:** not residents or event-time occupancy; annual releases can change methods and inputs. |

Choose first by what the population numbers mean, the year they describe, and
the scale of your analysis. Then look at how well the source covers your place
and how much detail it has there. A source's grid size does not tell you how
precise its census data is or how accurate it is. For GHS-POP, choose the
reference year that best matches the baseline you want to study. The registry
offers one every five years. Each is an estimate of residents for that single
year. It is not an observed count, and it is not an average over five years. It
does not count the people who were physically there during an event.

GPW needs an Earthdata token (a login key from NASA's Earthdata service). Set
`EARTHDATA_TOKEN` for shorthand, or pass `earthdata_token=` to
`pe.populations.download()`. LandScan comes through a short form on ORNL's
website (see below). WorldPop and GHSL download straight from their publishers,
but the files can still be big.

Download a population raster once, then reuse the local file path it gives you
in later map-shape or raster work. Always record the source and year with your
result:

```python
import population_exposure as pe

population_selection = "worldpop-global-1km:2020"
population = pe.populations.download(population_selection)
print(f"Population source and year: {population_selection}")
```

`pe.populations.download()` checks the raster and saves a copy on your computer
(a cache). By default it saves to your user account's cache folder, so every
project you run can share the same checked files. If you call it again with the
same selection, it reuses the saved file unless you pass `refresh=True`. To save
somewhere else, use `cache_dir=` or set `POPULATION_EXPOSURE_CACHE_DIR`.
Set `POPULATION_EXPOSURE_OFFLINE=1` to prevent the package from contacting
population publishers; an uncached choice then tells you how to obtain or
register a copy. To see cache reuse, transfers and retries in your application
logs, enable `INFO` output for the `population_exposure.populations` logger.

Every assignment checks that the population values are real, not negative, and
not all missing. Reading every cell of a world-sized grid takes several seconds,
so the answer is remembered. For catalog files it comes from the saved receipt.
For a GeoTIFF you supply, a small record is kept in memory and in a `validation`
folder inside the same cache folder. It is used only while the file's full path,
size and modification time are unchanged. If the file changes, or the record
cannot be read or written, the whole grid is checked again. In-memory and
virtual rasters, rasters you open yourself and pass in, and GeoTIFFs with
sidecar files (such as a `.msk` mask) are always checked in full.

LandScan downloads like the other sources, but ORNL gives out its files through
a form that asks for an email address, what you will use the data for (primary
use) and the kind of place you work (sector). ORNL uses the answers to count
who downloads LandScan. The package fills in the form for you. By default it
sends the package maintainer's email address and answers `"Other"` to both
questions. Shorthand warns before it submits the form with those defaults.
To send your own answers instead, download explicitly first, so ORNL counts
you:

```python
from population_exposure.populations import LandScanPrimaryUse, LandScanSector

landscan_selection = "landscan-global:2019"
landscan_population = pe.populations.download(
    landscan_selection,
    landscan_email="you@example.com",
    landscan_primary_use=LandScanPrimaryUse.ANALYST,
    landscan_sector=LandScanSector.NONPROFIT,
)
print(f"Population source and year: {landscan_selection}")
```

```{admonition} If you are writing code for someone else
:class: tip

This includes coding agents and AI assistants. Before you call
`download()` for LandScan, ask the person you are working for which email
address, primary use and sector to send, and pass them in. Do not leave the
defaults in place for them, and do not make up an address.
```

The answers go only to ORNL, and they are not saved in the cache. Each answer
is checked before anything is sent. A mistyped choice stops with an error that
lists the accepted choices. The choices are the ones ORNL's form offers. You
can pass the enum member or its text value:

| Option | Enum | Members and the text ORNL receives |
| --- | --- | --- |
| `landscan_primary_use` | `LandScanPrimaryUse` | `SCIENTIST_RESEARCHER` (`"Scientist/Researcher"`), `GEOSPATIAL_ENGINEER` (`"Geospatial Engineer"`), `POLICYMAKER` (`"Policymaker"`), `ANALYST` (`"Analyst"`), `PROFESSOR_TEACHER_EDUCATOR` (`"Professor/Teacher/Educator"`), `STUDENT` (`"Student"`), `HOBBYIST` (`"Hobbiest"`, ORNL's spelling), `OTHER` (`"Other"`) |
| `landscan_sector` | `LandScanSector` | `COMMERCIAL`, `GOVERNMENT`, `EDUCATION`, `NONPROFIT`, `OTHER` (each sent as the same word, such as `"Nonprofit"`) |

The form is not a documented ORNL service, so it may change without notice. If
a download stops working, get the file from
[landscan.ornl.gov](https://landscan.ornl.gov/) by hand and register it. A
GeoTIFF is an ordinary image file that also stores map locations. Registration
checks the year, grid, and count values the file claims. It cannot confirm
that the file is a real ORNL LandScan release. That is up to you:

```python
landscan_population = pe.populations.register(
    "landscan-global:2019",
    "/path/to/your-2019-landscan.tif",
)
```

### When a download fails

Publishers' servers are sometimes slow, busy or briefly down, and some work
and school networks block them. `pe.populations.download()` handles the common
cases for you:

- **It tries again.** When a connection drops, times out or a server says it
  is busy, the download waits and tries again, up to three more times by
  default. The waits grow from 2 seconds to at most a minute, and a server's
  request to wait longer is followed. Each try picks up where the last one
  stopped. Pass `retries=` (0 to 10) to change how many times it tries:

  ```python
  population = pe.populations.download("worldpop-global-1km:2020", retries=6)
  ```

  Wrong files, missing files and refused logins are not retried, since trying
  again would not help.
- **It checks every file against a known fingerprint.** The package lists the
  SHA-256 fingerprint of each LandScan, GHSL and GPW file the publishers
  released. A downloaded or registered file that does not match is refused
  and not saved, so a damaged or swapped file never reaches your results.
- **It tells you what to try next.** When every try fails, the error names the
  server and the problem, then lists next steps.

If a download keeps failing:

1. Run the same command again later. Anything already downloaded is kept,
   except for LandScan: ORNL's download links expire, so a new run starts the
   LandScan file over.
2. Open the address from the error in a web browser. If it opens there but not
   in Python, a firewall or proxy on your network may be in the way. Python
   uses the `HTTPS_PROXY` setting, and your network team can tell you what it
   should be.
3. Download the file by hand from the publisher's page, then add it with
   `pe.populations.register()`. Registered files get the same checks,
   including the fingerprint check when one is known.

## Raster footprint exposure

The [M 7.1 Ridgecrest earthquake](https://earthquake.usgs.gov/earthquakes/eventpage/ci38457511)
struck near Searles Valley, California, on July 6, 2019. The official USGS
ShakeMap archive for it includes a 10 MB Modified Mercalli Intensity (MMI) grid.
MMI rates how strong the shaking felt. The archive stores the grid in an ESRI
float raster format. So this example saves the MMI values as a GeoTIFF on the
WGS 84 grid (the standard latitude-longitude system used by GPS) before it adds
population. To match the 2019 quake year, it uses the **LandScan 2019 ambient
population**. "Ambient" means the average number of people present over a day,
not where they sleep. The result is the population that source and year assign
to the shaken cells. It is not a count of who was there at the moment of the
quake.

```python
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import rasterio

import population_exposure as pe

archive_url = (
    "https://earthquake.usgs.gov/product/shakemap/ci38457511/"
    "atlas/1594160054783/download/raster.zip"
)
archive_path = Path("ridgecrest-shakemap-raster.zip")
footprint_directory = Path("ridgecrest-shakemap")
urlretrieve(archive_url, archive_path)
with ZipFile(archive_path) as archive:
    archive.extract("mmi_mean.flt", footprint_directory)
    archive.extract("mmi_mean.hdr", footprint_directory)

with rasterio.open(footprint_directory / "mmi_mean.flt") as source:
    profile = source.profile | {"driver": "GTiff", "crs": "EPSG:4326"}
    with rasterio.open("ridgecrest-mmi.tif", "w", **profile) as destination:
        destination.write(source.read(1), 1)

exposed = pe.assign_population("ridgecrest-mmi.tif", landscan_population)
pager_vi_or_greater_population = float(
    exposed.population.where(exposed.footprint >= 5.5).sum()
)
print(
    "LandScan 2019 ambient population represented at MMI VI or greater: "
    f"{pager_vi_or_greater_population:,.1f}"
)
```

This is raster-to-raster work. The population counts are moved onto the same
grid as the MMI cells. The final sum counts only cells at MMI VI or stronger,
which is a value of 5.5 or higher. That cutoff follows the one used by PAGER,
the USGS system that estimates earthquake impact. This works differently from
the map-shape method shown above (where each polygon gets the population of the
cells it covers) and from the exact table match shown below.

## `assign_population()` options

`assign_population(footprint, population, *, cell_columns=("longitude",
"latitude"), population_column="population", antimeridian="error",
allow_overlaps=False, allow_reprojection=False,
allow_partial_coverage=False, allow_missing_population_data=False,
footprint_band=None, conservation_tolerance=None)` picks the right method based on the kinds of
inputs you give it.

| Option | Meaning |
| --- | --- |
| `footprint` | A pandas table, a GeoPandas frame (a table with a column of map shapes), a GeoTIFF path, or an open Rasterio reader. A path to a map-shape file is not accepted: load it with `gpd.read_file` and pass the result. |
| `population` | For a footprint table, a pandas table. For map shapes and rasters, use the path to a one-band GeoTIFF of population counts, a `pe.PopulationGrid`, or an exact registry selection. An open Rasterio reader is not accepted; pass its file path, or make a `pe.PopulationGrid`. |
| `cell_columns` | The name of one key column, or a list of key columns, used to match table rows. Only for table footprints; any other kind of footprint stops with an error if you set it. The default is `longitude` and `latitude`. |
| `population_column` | The name of the new column that holds the population. It defaults to `population`. It cannot be the name of a column the footprint already has. |
| `antimeridian` | What to do with a shape in longitude and latitude that crosses the antimeridian (the line at 180 degrees longitude, where the map wraps around) without being split in two. The safe default, `"error"`, stops with an error. `"split"` takes the short way across the line for the calculation only, and leaves the shapes in your result unchanged. Only used with map-shape footprints. |
| `allow_overlaps` | Allows polygons that overlap each other. The default is `False`, because adding up separate totals for overlapping shapes would count the shared area more than once. Only used with map-shape footprints. |
| `allow_reprojection` | Lets the package convert between coordinate systems for you. (A coordinate system, or CRS, is the way a map turns locations on the round Earth into flat numbers.) For map-shape footprints, the shapes are moved into the population raster's CRS. For raster footprints, the population raster is reshaped to fit the footprint's CRS and grid. The default is `False`, so a mismatch stops with an error. |
| `allow_partial_coverage` | Allows a footprint that reaches past the outer edge of the population raster, and reports how much of it the raster covered. This includes a footprint entirely outside the raster, which gets zero coverage and no population (`NaN` for a map shape). The default is `False`, so a footprint only partly covered stops with an error. Used with map-shape and raster footprints. |
| `allow_missing_population_data` | Allows a footprint where the population raster has no values anywhere. The default is `False`, so a footprint that sits only on no-data stops with an error. Map-shape features get `NaN` (not a number, meaning unknown), never `0`. This works row by row: if only some features have no values, only those rows are `NaN` and the rest are worked out as usual. A footprint with only some missing data needs no permission. It is always allowed and always reported. Used with map-shape and raster footprints. |
| `footprint_band` | The number of the footprint band to use, counting from 1. Only used with footprint rasters that have more than one band (layer). A raster with one band uses band 1 automatically. |
| `conservation_tolerance` | How far the totals may differ when a population raster is lined up with a footprint raster. This checks only the math of moving counts onto a new grid. Only for raster footprints; any other kind of footprint stops with an error if you set it. It defaults to `1e-6` when both rasters use the same CRS, or `1e-3` when `allow_reprojection=True`. |

### Shapes that arrive as a GeometryCollection

Some boundary files hold shapes that are GeometryCollections, which are bundles
of other shapes. The National Weather Service zone files are an example: about
2% of their zones (381 of 21,209 in the files Reuters Data Wire publishes) are
bundles of polygons. The package refuses every GeometryCollection, whether it
holds only polygons or also lines and points, and the error tells you to merge
it first. Cleaning the file is your job, and doing it before the call keeps it
in plain sight.

The parts of a bundle often overlap a little. Listing them together as one
MultiPolygon would make an invalid shape, which the package also refuses, so
merge them. `explode` splits each bundle into polygons and `dissolve` joins
them back, one row per zone:

```python
parts = zones.explode(index_parts=False).explode(index_parts=False)
assert (parts.geom_type == "Polygon").all(), "a zone holds a line or a point"
zones = parts.dissolve(by="zone_id")
```

The `assert` stops the work if a bundle holds a line or a point. Drop those
parts yourself, with `parts = parts[parts.geom_type == "Polygon"]`, only if you
have decided they do not matter. Neighboring zones, and a forecast zone and a
county, overlap each other, so also pass `allow_overlaps=True` and do not add
their totals together.

The package returns population as a plain number with any fraction a cell
share leaves behind. It does not round to whole people, because rounding hides
real uncertainty. If you want whole people, round the column yourself:

```python
exposed = pe.assign_population(footprint, population)
exposed["population"] = exposed["population"].round()
```

`NaN` stays `NaN` when you round.

For tables, the key values must be filled in and must be unique in both inputs.
The package never rounds them, trims spaces, or cleans them up in any other way.
If a footprint row has no match, you get an error. The package does not guess a
population or leave it blank.

Map-shape inputs need a coordinate system. Their shapes must be valid, must not
be empty, and must be a `Polygon` or `MultiPolygon`.

Table keys must be complete and unique in both inputs. They are never rounded,
trimmed, or otherwise normalized. An unmatched footprint row raises an error
rather than receiving a guessed or missing population value.

Vector inputs must have a coordinate system and valid, non-empty `Polygon` or
`MultiPolygon` geometry.

### Totals under overlapping weather zones

This is the recipe for counting people under National Weather Service alert or
forecast zones. Each choice has a reason:

1. **Flatten bundles first.** Use the `explode` and `dissolve` steps in the
   section above. The package refuses a GeometryCollection.
2. **Pass `allow_overlaps=True`.** Neighboring zones, and a forecast zone and a
   county, overlap each other. The package counts each zone on its own.
3. **Pass `allow_missing_population_data=True`.** Zones in places the
   population raster does not cover, such as American Samoa, would otherwise
   stop the call. They come back as `NaN`, meaning unknown.
4. **Round, and decide what unknown means.** The package never rounds and never
   turns unknown into `0`. Do both yourself if your output needs them.

You do not need `allow_partial_coverage` or `allow_reprojection` when the zones
and the population raster are both in longitude and latitude and the raster
covers the zones. You need `antimeridian="split"` only if a zone crosses the
180 degree line. The 21,209 published zones did not need any of these.

```python
zones = zones.explode(index_parts=False).explode(index_parts=False)
zones = zones.dissolve(by="zone_id")  # flatten bundles, one row per zone
exposed = pe.assign_population(
    zones,
    population,
    allow_overlaps=True,
    allow_missing_population_data=True,
)
exposed["population"] = exposed["population"].round().fillna(0)  # your choice
```

**Do not add up the zone totals.** Two zones that overlap both count the people
in the shared area, so their sum is too high. To total people under several
zones, merge the zones into one shape and count that shape. Everyone is
counted once:

```python
one_shape = gpd.GeoDataFrame(geometry=[zones.union_all()], crs=zones.crs)
total = pe.assign_population(one_shape, population)["population"].iloc[0]
```

Counting a merged shape can differ from the sum of the zone totals by a person
or two after rounding. That is the rounding the package leaves to you.

## Coordinate systems

The footprint and the population must use the same coordinate system. If they do
not, the package stops and explains the problem. It does not quietly move your
boundaries:

```text
footprint and population coordinate systems do not match: footprint uses EPSG:4326
and population uses ESRI:54009. Matching coordinate systems are required by
default because reprojection moves boundaries and can shift population into or
out of the result. For a vector footprint, transform the footprint with
footprint.to_crs("ESRI:54009"), or opt in to automatic reprojection with
pe.assign_population(footprint, population, allow_reprojection=True), which adds
enough points along every boundary to keep curves accurate. For a raster
footprint, warp the population raster to the footprint grid instead.
```

The package is strict here because switching coordinate systems really does
change the result. It is not just a change of format. Pick the direction that
fits your footprint:

- **Map-shape footprint:** move the footprint shapes into the population raster's CRS.
  A straight line in one coordinate system is usually a curve in another. If you
  move only the corners, you can cut off those curves and change the answer.
- **Raster footprint:** reshape the population raster to fit the footprint's CRS and
  grid. The package does this with sum resampling, a method that adds up the
  counts so no people are created or lost. It changes how the grid is laid out,
  and it can cause a very small difference in the totals.

For map shapes, you can move the footprint yourself and keep full control:

```python
import population_exposure as pe

aligned = footprint.to_crs("ESRI:54009")
exposed = pe.assign_population(aligned, population)
```

Or ask the package to do it for you:

```python
import population_exposure as pe

exposed = pe.assign_population(footprint, population, allow_reprojection=True)
```

When the package moves map shapes for you, it adds extra points along each
boundary. It keeps adding points until the moved line is within a tenth of one
population cell of the true curve. So accuracy is judged against the population
grid. Holes and shapes with several parts get the same treatment.

Some shapes cross the antimeridian, the line at 180 degrees longitude where the
map wraps around. In any longitude-latitude coordinate system, a boundary edge
that jumps more than half a turn around the globe, and has not been split,
causes an error. Without that error, the package would read it as going the long
way around the world. Half a turn is 180 degrees, or 200 grads, depending on the
units that coordinate system uses. You can split the shape yourself, or you can
ask the package to take the shorter route:
```python
exposed = pe.assign_population(footprint, population, antimeridian="split")
```

When you ask for this, the package unwraps the rings that make up each shape,
splits them at the 180-degree line, and shifts the pieces into the longitude
range of the population raster. It does this before any conversion between
coordinate systems you asked for. It works with polygons, multipolygons, and
holes. Shapes that are already split, and shapes that are already safe, are not
changed. The adjusted shapes are used only to work out overlaps, coverage, data
support, and population. Your result keeps your original shapes. If a shape goes
beyond the area that the population raster's projection can show, you still get
an error.

For rasters, automatic reprojection reshapes the population raster to fit the footprint grid:

```python
import population_exposure as pe

assignment = pe.assign_population(
    "footprint.tif",
    "population-counts.tif",
    allow_reprojection=True,
)
```

The reshaped raster uses coverage-weighted sum resampling. Each footprint cell gets
the counts from the parts of population cells that overlap it, in proportion to
the overlap. The package then reports how far the totals drifted apart. That
number checks the math only. It does not check the population data, and it is
not a margin of error.

Table matching works by exact keys and has no coordinate system, so none of this
applies to it.

## Two questions about support

Before you trust a population number, two separate things must be true.

1. **Coverage.** Does the population raster reach over the footprint? A polygon that
   hangs half off the edge of a national raster is not fully covered.
2. **Data support.** Does the raster hold real values there? Where a grid's
   makers had nothing to say, such as over ocean or unmapped land, the grid
   usually records a no-data marker instead of a number.

These are different questions, and the package treats them separately. A footprint
can sit well inside a raster's edge and still land entirely on no-data.

A no-data cell does not mean zero people. It means there is no answer. It does
not mean the place is empty. What no-data means depends on the source. Some
rasters write no-data over ocean. Some write it over any cell their model did
not reach. Some write a real `0` for empty land. The package cannot tell these
cases apart, so it never turns no-data into a number.

The two rules are different because the two problems are different. If the
raster never reaches part of your shape, you can fix that by clipping the shape
or choosing a better raster. So **coverage is strict by default**. Missing
values inside the raster are a fact about the source, and no amount of care
removes them. A coastline is full of them. So **partial data support is allowed
and reported**. Only **zero data support stops the work**, because then there is
nothing to add up. You can allow that case on purpose.

| Rule | Default | How to allow it |
| --- | --- | --- |
| Coverage: footprint reaches past the raster | Error | `allow_partial_coverage=True` |
| Data support: some values missing | Allowed, and reported in every result | Nothing needed |
| Data support: no values at all | Error | `allow_missing_population_data=True` |

| Rule | Default | Opt-in |
| --- | --- | --- |
| Coverage: footprint reaches past the raster | Raises | `allow_partial_coverage=True` |
| Data support: some values missing | Allowed, reported in every result | none needed |
| Data support: no values at all | Raises | `allow_missing_population_data=True` |

### Coverage

A footprint must sit inside the population raster. If part of it reaches past the
raster's edge, the population total would quietly leave out everyone in the
missing part. So the package stops:

```text
1 footprint feature reaches outside the population raster: 'zone-a' covered 50.0%.
Complete coverage is required by default because the returned population would
otherwise leave out everyone in the part of the feature the raster does not
reach. Clip or revise the geometry so it fits inside the raster, or opt in with
pe.assign_population(footprint, population, allow_partial_coverage=True), which
returns the partial total plus the 'population_coverage_fraction' and
'population_coverage_complete' columns.
```

Clip or redraw the shape, or choose to accept the partial answer:

```python
import population_exposure as pe

exposed = pe.assign_population(footprint, population, allow_partial_coverage=True)
print(exposed[["population", "population_coverage_fraction"]])
```

`population_coverage_fraction` is a share of physical surface area. It is not a
share of the population. Do not use it to scale up the partial population total.

Allowing partial coverage adds two columns. They make sure nobody mistakes a partial result for a complete one:
complete one:

| Column | Meaning |
| --- | --- |
| `population_coverage_fraction` | The share of the feature's **physical surface area on Earth** that sits inside the raster, from 0 to 1. It is measured along the curve of the Earth, using the WGS84 ellipsoid (the standard model of the Earth's shape). It is not the share of people counted. Do not use it to scale up or guess at the partial population total, because people are not spread evenly. A feature that is fully covered reports exactly `1.0`. |
| `population_coverage_complete` | `True` when the whole feature sits inside the raster. It uses the population grid to decide, which is the same test the strict default uses. It is exactly the same as `population_coverage_fraction == 1.0`, so the two can never disagree. |

A footprint that reaches past the raster's edge by a tiny **distance** still
counts as fully covered. The allowance is one ten-thousandth of the shorter side
of one population cell, so it is about 0.09 meters for LandScan. It is measured
as a distance along the edge, not as a share of the footprint's area. This matters
because real world files often stop a hair short of the edge of the world. The
LandScan file ends 1.4e-8 degrees short of 180 degrees east and 7e-10 degrees
short of 90 degrees south. A footprint that reaches those edges is covered, and
`population_coverage_fraction` is exactly `1.0`. A footprint that reaches past the
edge by more than the allowance is partial. Its fraction is the real share
inside the raster, kept just under 1 if the share is that close to 1. The error
names how far the footprint reaches past each side, and shows enough digits to
tell, for example, `99.99%` from `100.0%`. The same allowance applies to
vector footprints, to raster footprints, and to the population data check.

For longitude-latitude coordinates, the package breaks
each boundary edge into pieces no longer than 0.1 degrees. In the package's
testing, this kept the area error in each latitude band below `1e-6` of the
total.

Coverage is measured against the raster's outer edge only. No-data cells inside
that edge still count as covered. So an ordinary coastal polygon passes the
coverage test and is judged on data support instead. A feature that sits
completely outside the raster is an error by default. With
`allow_partial_coverage=True` it is not an error. That feature gets `NaN`
population, a `population_coverage_fraction` of `0.0`, and `False` for both
`population_coverage_complete` and `population_data_complete` (its
`population_data_fraction` is `0.0`). The other features in the same batch are
worked out as usual. The package cannot work out the physical-area share for a polygon that
covers half the Earth or more, or comes too close to that size to measure
reliably. Split a polygon like that into smaller ones first.

By default the package does not wrap longitudes around the globe. A polygon
drawn from 170 to -170 degrees has to be handled in one of three ways. You can
split it at the antimeridian. You can pass `antimeridian="split"`. Or you can
write it as 170 to 190 degrees, if the raster reaches past 180 degrees. On a
raster that runs from -180 to 180, a polygon from 170 to 190 degrees is half
outside the raster. The error says so. The raster has no wrapped edge that would
hint at a shorter route.

### Shapes drawn past 180 degrees

A shape that crosses the date line can be drawn in two ways, and each needs its
own fix. Check which one you have before you pick a setting.

- **The shape jumps from one end of the map to the other.** Its edge runs from
  178 degrees east to -178 degrees, which is the long way around the world. Pass
  `antimeridian="split"`. The package cuts the shape at the date line and
  counts both pieces.
- **The shape keeps counting past 180.** Its coordinates run from 178 to 181
  degrees, as some mapping tools write them. `antimeridian="split"` does not fix
  this, because the shape has no jump to split. On a raster that runs from -180
  to 180, the part past 180 is outside the raster, and the error says how far.
  Move that part back into range before you call the package: cut the shape at
  180 and shift the eastern piece west by 360 degrees.

```python
from shapely.affinity import translate
from shapely.geometry import box

shape = box(178.4, 0, 181.5, 2)  # runs 1.5 degrees past 180

west = shape.intersection(box(-180, -90, 180, 90))
east = shape.intersection(box(180, -90, 540, 90))
fixed = west.union(translate(east, xoff=-360))
```

`fixed` is now a shape in two pieces, one ending at 180 and one starting at
-180, and the package counts it as it would any other. A shape that lies
entirely past 180 has an empty western piece, so `fixed` is just the eastern
piece moved into range. Apply this to the geometry column of your table before
you call `pe.assign_population()`.

If the footprint also uses a different coordinate system, you get the
coordinate-system error first. With `allow_reprojection=True`, coverage is
measured on the shape after it has been moved correctly.

### Data support

Every map-shape result reports how much real population data was behind it. You
do not need to ask. These two columns are always added:

| Column | Meaning |
| --- | --- |
| `population_data_fraction` | The share of the feature's area that has real population values, from 0 to 1. It is measured by adding up the area of the valid source cells **on the flat coordinate grid the population raster uses**. No-data cells count against it, and so does any area outside the raster. A feature with values everywhere reports exactly `1.0`. |
| `population_data_complete` | `True` when every part of the feature has population values. It is exactly the same as `population_data_fraction == 1.0`, so the two can never disagree. |

The two fractions are measured in different ways. Neither one is a share of the population.
population.

| | `population_coverage_fraction` | `population_data_fraction` |
| --- | --- | --- |
| Question | How much of the feature does the grid reach over? | How much of the feature does the grid have values for? |
| Measured on | The physical surface of the Earth, along its curve, using the WGS84 ellipsoid | The flat coordinate grid the population raster uses |
| What counts against it | Area outside the raster's outer edge | No-data cells, and area outside the raster |

The difference is real. It is not a rounding detail. On EPSG:4326 (the common
longitude-latitude system) the grid is measured in degrees, and equal areas in
degrees are not equal areas on the ground. A band from 0 to 40 degrees of
latitude is half the size of a band from 0 to 80 in degrees. But it is about 65
percent of the ground area, because degree-wide cells get smaller as you move
toward the poles. So on a population raster in longitude and latitude,
`population_data_fraction` answers a question about the grid. It does not
answer a question about the surface of the Earth.

Neither fraction is a multiplier for population. Do not scale up or guess at a
partial total with either one. People are not spread evenly across a feature.
Data is usually missing in the places where the source could not model people,
so the part you could not measure is the part you know least about.

The package decides whether data is complete by comparing any gap to one
population cell, not to the whole feature. A gap of about a billionth of a cell
or less (`1e-9`) is rounding noise. Anything bigger is real. That includes a
half-cell gap, and a whole missing cell, no matter how large the feature is.

A coastal polygon that stretches over water is common, so a feature with only
partial support is allowed. Its total is the sum of the cells that do have
values. The share tells you how much of the feature those cells covered:

```python
exposed = pe.assign_population(coastline, population)
print(exposed[["population", "population_data_fraction"]])
```

A feature with no population data anywhere is different. There is nothing to add
up. So the package stops instead of reporting a zero it cannot back up:

```text
1 footprint feature has no population values anywhere the raster covers it:
'zone-a' has population data for 0.0%. Every cell the raster supplies there is
no-data. No-data records that the population source has nothing to say about a
place, so it is not evidence that nobody lives there and is not reported as
zero. Use a population raster with values there, or opt in with
pe.assign_population(footprint, population, allow_missing_population_data=True),
which returns NaN for those features alongside the
'population_data_fraction' and 'population_data_complete' columns.
```

If you want the unknown answer, ask for it:

```python
exposed = pe.assign_population(
    footprint,
    population,
    allow_missing_population_data=True,
)
```

Those features get `NaN`, which means unknown. They never get `0`. If a cell
really records zero people, the package keeps it as `0`, and the feature reports
complete data support. This way, a place that is truly empty never looks like a
place with no data.

## Raster results

A raster footprint comes back as an [xarray](https://docs.xarray.dev/)
`Dataset`: two layers of numbers on the footprint grid, with the map position of
every cell. It is the raster version of what the other footprints give back,
your footprint with the population added.

- `footprint` holds the footprint values from the band you chose.
- `population` holds the estimated people in each cell. `population_column`
  changes this name. It cannot be `"footprint"`, `"x"`, `"y"` or
  `"spatial_ref"`, because the result already uses those names.
- `x` and `y` are the map positions of the cell centers, in the footprint's
  coordinate system.
- `spatial_ref` holds the coordinate system and the cell layout, in the form
  [rioxarray](https://corteva.github.io/rioxarray/) and GDAL read. With
  rioxarray installed, `exposed.rio.crs` gives the coordinate system back.
- `attrs` holds two dictionaries, `population_assignment` and
  `population_source`, laid out the same way as for map shapes. The keys are
  listed below.

Cells with no data hold `NaN` in both layers. Footprint values stored as whole
numbers come back as decimal numbers so they can hold `NaN`; no value changes.
xarray skips `NaN` when it adds up, so you can select and sum directly:

```python
import population_exposure as pe

exposed = pe.assign_population("ridgecrest-mmi.tif", "population-counts.tif")
strong = exposed.population.where(exposed.footprint >= 5.5).sum()
corner = exposed.isel(y=slice(0, 100), x=slice(0, 100))
```

The whole result is worked out before `assign_population` returns. The
population is moved onto the footprint grid once, and the same numbers are
used for the conservation check below. No file stays open afterward. The
result holds about 14 bytes per cell, so a grid of 10,000 by 10,000 cells
needs about 1.4 GB of memory. For a fine world grid, use
`sum_population_to_grid` and match the table to your data instead.

Moving the population onto the grid needs memory of its own, apart from the
result. The package warps the population file in pieces, and it cuts any piece
that would reach over more than 4,096 by 4,096 population cells. This matters
when footprint cells are much bigger than population cells, such as a
quarter-degree grid over a 1 km file: without the cut, one piece could cover
most of the file. In testing on world files, peak memory stayed near 5 GB.
A single footprint cell is never cut, so one cell that covers more than
4,096 by 4,096 population cells is still read in one piece.

Part of that peak is GDAL's cache of recently read parts of files. GDAL sizes
it at 5% of the computer's memory by default, and the package leaves that
setting to you. To use less memory, set the `GDAL_CACHEMAX` environment
variable to a size in megabytes before Python starts, for example
`GDAL_CACHEMAX=256`.

The footprint must have north at the top. A rotated or sheared footprint
raster is refused; warp it to a north-up grid first.

To save the result, Zarr keeps everything, including `attrs`:

```python
exposed.to_zarr("ridgecrest-population.zarr")
```

NetCDF stores only text and numbers as attributes, so turn the two
dictionaries into JSON text first:

```python
import json

saved = exposed.copy()
saved.attrs = {
    key: json.dumps(value, default=str) for key, value in exposed.attrs.items()
}
saved.to_netcdf("ridgecrest-population.nc")
```

The package lines the population up with the footprint's coordinate system and grid
using coverage-weighted sum resampling. This adds up counts. It does not
estimate in-between values. The package then compares the total after lining up
with the population covered by the footprint. The footprint is the whole
outer edge of the footprint grid. It includes cells that are no-data, and it
includes cells a footprint threshold would leave out. It is not just the cells you
selected. The package raises an error when the difference is bigger than:

```text
conservation_tolerance * max(1, covered_population)
```

This check is about arithmetic. It asks whether moving the counts onto the new
grid created or lost people. It uses only the population that the two rasters
could provide in the first place. It cannot tell you whether the population
raster reached over the whole footprint, or whether it had values there. For that,
read `coverage_complete` and `data_complete` in
`attrs["population_assignment"]`. This difference is not a margin of error.

When two rasters already share a coordinate system, the package only has to move
counts to a new grid. That is simple arithmetic, so the allowed difference is
`1e-6`. Warping from one coordinate system to another is not exact. GDAL, the
mapping software the package relies on, assigns source cells to destination
cells only approximately. In our testing, the difference ran between about
`6e-5` and `4e-4`. So the allowed difference with `allow_reprojection=True` is
`1e-3`. That is still tight enough to catch the much bigger errors that come
from using the wrong footprint. Very coarse population grids, only a few hundred
cells across, can go over the limit. For those, raise `conservation_tolerance`
yourself. The error message tells you this.

`attrs["population_assignment"]` reports what really happened, so nothing is
hidden:

| Key | Meaning |
| --- | --- |
| `method` | `"raster_sum_resampling"`. Map shapes say `"exactextract_sum"`. |
| `population_crs` | The coordinate system of the population raster. |
| `population_band` | The population band that was read. It is always `1`. |
| `footprint_band` | The footprint band that was read, starting at 1. |
| `reprojected` | `True` when the population was reshaped from a different coordinate system. |
| `partial_coverage_allowed` | `True` when you chose to allow a footprint that reaches past the population raster. |
| `missing_population_data_allowed` | `True` when you chose to allow missing population data. |
| `coverage_fraction` | The share of the footprint grid that sits inside the population raster's outer edge, from 0 to 1. It is measured on the flat coordinate grid the population raster uses. |
| `coverage_complete` | `True` when the whole footprint grid sits inside that edge. |
| `data_fraction` | The share of the footprint's area that has real population values, from 0 to 1. It is measured by adding up the area of the valid source cells on the flat coordinate grid the population raster uses. It is not physical surface area on Earth, and it is not a share of the population. No-data cells and area past the raster's edge both count against it. Map-shape features report the same measure. It counts as complete unless the gap is larger than about a billionth (`1e-9`) of one population cell. The test is against one cell, not against the whole footprint. |
| `data_complete` | `True` when the population raster has values under the whole footprint. |
| `source_total` | The total of the valid population counts in the source raster. |
| `covered_total` | The source population counted inside the footprint, using coverage-weighted allocation. |
| `aligned_total` | The population total after it was lined up with the footprint grid. It is the sum of the `population` layer. |
| `conservation_tolerance` | The difference that was allowed. |
| `conservation_relative_difference` | The difference between the two totals caused by moving the counts to the new grid, as a share of the covered total. It is a check on the math. It does not measure completeness or margin of error. A value around `1e-10` is ordinary rounding from adding billions of numbers: on the LandScan 2024 world file moved onto a 0.25 degree world grid, the totals differ by about 1.5 people out of 8.06 billion. |

The first seven keys are the same ones map shapes record. Map shapes report
coverage and data support for each feature in columns instead, because each
feature has its own answer. `attrs["population_source"]` describes the
population source, the same way for both.

The same two rules apply as for map-shape footprints. By default, the footprint raster
must sit entirely inside the population raster. Cells past its edge would come
back as `NaN`, the same as cells with no data, so the default stops instead:

```text
The footprint raster reaches outside the population raster. Only 50% of its
grid sits inside. ... By default, coverage must be complete, because cells
beyond the population raster would come back as NaN, the same as cells with
no data.
```

Use `allow_partial_coverage=True` to accept this and read the two coverage keys.
A footprint raster that is entirely outside the population raster is an error by
default, and the error lists the bounds of both. With
`allow_partial_coverage=True` it is not an error. The coverage fraction is `0.0`,
the data fraction is `0.0`, both "complete" keys are `False`, and every cell
comes back without a population value. If the population raster has no
values anywhere under the footprint grid, you get a `MissingPopulationDataError`,
unless you pass `allow_missing_population_data=True`.

Population outside the footprint is not part of the covered total, and
neither are population no-data cells. Cells that really record zero people come
back as `0`. Cells with no population data under them at all come back as `NaN`.
So a truly empty place and a place with no data stay apart.

Data support is measured on the population raster's own cells, not on the lined-up
output. Sum resampling adds up whatever values a footprint cell overlaps, and it
treats the rest as nothing. So an output cell that was only half covered by real
data can still look like an ordinary number. `population_data_fraction` tells
you when that happened. The usual cause is a footprint grid that is coarser than
the population grid.

Every valid population value must be a finite, non-negative **count per cell**.
Finite means not infinite and not `NaN`. Cells you have marked as no-data,
including with a `NaN` marker, are allowed. The package treats them as missing,
not as zero. Rasters marked as density (people per area) are rejected. The
package will not quietly treat them as counts.

When you give the package a file path, it opens and closes the file for each
step. A footprint can also be an open Rasterio reader. If you give it one, you
own that reader and the package never closes it. The result does not need the
reader afterward, so you can close it as soon as the call returns. A population
raster is never accepted as an open reader, only as a path, a catalog choice or
a `pe.PopulationGrid`, so the package always knows which file it is checking.

### Calling many times

Each call has a small fixed cost: about 12 milliseconds for one shape on the
LandScan world file, most of it spent on table handling, not on counting
people. One call with many shapes costs far less per shape (about 0.6
milliseconds each for 1,000 shapes). So the best way to process many shapes is
to put them in one table and make one call.

If your shapes arrive one at a time, make a `pe.PopulationGrid` once and pass
it as `population` every time. It opens the file and checks every cell one
time. A file path is checked once and remembered. The grid also saves a few
milliseconds on each call by not reopening the file. An open Rasterio reader is
not accepted as `population`: the package could not tell whether the file behind
it had been swapped, and would have to read every cell again on every call,
which takes seconds on a world file. Pass the reader's path instead.

```python
import population_exposure as pe

with pe.PopulationGrid("landscan-global-2024.tif") as grid:
    for footprint in footprints:
        exposed = pe.assign_population(footprint, grid)
```

Close the grid when you finish (the `with` block does it). Do not replace the
file while the grid is open. Every result is finished before the call
returns, so raster results keep working after the grid closes. A grid takes a
file path or a catalog choice, not an open reader.

### World grids and the date line

The date line (180 degrees, where -180 and 180 are the same place) matters when
the footprint grid covers the whole world.

- **A grid whose outer edge matches the world's edge works as normal.** A world
  grid of 0.5 degree cells from -180 to 180 degrees gives exact totals, and
  nothing is split.
- **A grid whose cells are centered on multiples of the cell size sticks out
  past the edge.** Climate grids such as ERA5 are like this: the first column
  is centered on -180 degrees, so half of it lies west of the world. By
  default, the package stops with a `PartialCoverageError` that says how far
  the grid reaches past the edge.
- **With `allow_partial_coverage=True`, it runs, and it says what it left out.**
  The first column holds only the people on the raster's side of the edge. A
  grid that stops short of 180 degrees leaves out the people in the sliver
  after its last column. `coverage_fraction` in `attrs["population_assignment"]` records the
  share of the grid that sits inside the raster. The package does not fold the
  two ends of the date line into one column.

To add people to a grid that is centered on multiples of its cell size, use
`pe.sum_population_to_grid()` (see below). By default it folds the date line
into one cell, and the total does not change.

## Bring your own population raster

If you already have a good local dataset, use a one-band GeoTIFF of finite,
non-negative population counts. Write down its source or release, its reference
year, and whether it counts residents or ambient (daily average) population. For
map-shape footprints, pass the file path directly:
its path directly:

```python
import geopandas as gpd

import population_exposure as pe

footprint = gpd.read_file("flood-zones.geojson")
exposed = pe.assign_population(footprint, "population-counts.tif")
```

The result keeps your original shapes and coordinate system. When a population
cell crosses a polygon's boundary, the package counts only the share of the
cell that the polygon covers. So totals can include fractions of a person. Your
raster must use the same coordinate system as the footprint, and it must reach past
every polygon. If it does not, you get an error that explains how to fix it by
hand and which option to turn on instead. The raster's no-data marker matters
too. The package treats no-data as a missing answer, never as zero people.

## Sum population onto a grid

A population raster often has much smaller cells than you want to map. For
example, the LandScan file has cells about one kilometer wide, and a map or a
model may want quarter-degree cells instead. `sum_population_to_grid()` adds up
the people in each larger cell. A small cell that straddles two larger cells is
split between them in proportion to how much of it each one covers, so the
grand total does not change. The shares are measured on the flat grid of
longitude and latitude degrees, not on the ground. Degree-wide cells are
smaller on the ground near the poles, so this is a share of the grid, not of
the physical surface area. Weighting by true ground area is not supported:
the raster must be in longitude and latitude degrees, and a raster in an
equal-area or other projected system is refused.

```python
import population_exposure as pe

cells = pe.sum_population_to_grid("landscan-global-2024.tif", cell_size=0.25)
cells.head()
```

The result has one row per cell, from north to south. Within a row, the cells
run from the smallest longitude to the largest:

- `longitude` and `latitude` are the center of the cell.
- `population` is the number of people in the cell.
- `data_fraction` is the share of the cell's area that has population data. It is measured over the part of the cell that lies inside the raster, so a cell at the edge, such as one centered on a pole, is not marked down for the part that sticks out past the edge.

Some things matter when you compare the result with another grid:

- The cells are centered on multiples of the cell size, so the 0.25 degree cell
  at longitude 0.0 and latitude 0.0 covers -0.125 to 0.125.
- On a world raster, the column of cells on the date line is one column. Half of
  it is past the raster's western edge, so that half is filled from the raster's
  eastern end, because 180 degrees east and 180 degrees west are the same line.
  A raster that runs once round the globe from some other starting longitude,
  such as 0 to 360 degrees, works the same way, with the column on Greenwich. Which numbers the columns get is the next section.
- Cells next to the poles are cut off at the raster, so they are shorter.
- A cell with no population data is `NaN`, never zero. Pass `fill_value=0.0` if
  you want zeros. Check `data_fraction` to find cells that are only partly
  covered by data.

### Choosing the longitude range

To join the grid to another table, the longitudes in both tables must be the
same numbers. Data providers do not agree on them, and the disagreement is
about the date line. The line at 180 degrees east is the same line as 180 degrees
west, so the column of cells on it can be called -180 or 180. Some data skips
negative numbers and counts east from 0 all the way round to 360.

`longitude_range` picks the range of numbers the longitudes run through. These
are the three choices, with 0.25 degree cells:

| Choice | First column | Last column | Date line column | New York (74 degrees west) |
| --- | --- | --- | --- | --- |
| `STARTS_AT_MINUS_180` (the default) | -180.0 | 179.75 | -180.0 | -74.0 |
| `ENDS_AT_180` | -179.75 | 180.0 | 180.0 | -74.0 |
| `STARTS_AT_ZERO` | 0.0 | 359.75 | 180.0 | 286.0 |

Greenwich is 0.0 in all three, and a place east of Greenwich, such as Tokyo at
139.75, has the same number in all three. The choices differ only for places
west of Greenwich and for the date line column. Each choice uses every number in
its range once, so the grid has the same cells whichever you pick, and no
people move. Only the numbers change.

To pick one, look at the smallest and largest longitude in the table you want to
join to:

```python
climate["longitude"].agg(["min", "max"])
```

| Smallest | Largest | Choice | Where you see it |
| --- | --- | --- | --- |
| -180.0 | 179.75 | `STARTS_AT_MINUS_180` | ECMWF open forecast data |
| -179.75 | 180.0 | `ENDS_AT_180` | ERA5 after its longitudes above 180 are lowered by 360, as ECMWF's own instructions describe |
| 0.0 | 359.75 | `STARTS_AT_ZERO` | ERA5 as downloaded from the Copernicus Climate Data Store |

With 1 degree cells the numbers are whole degrees instead: -180 to 179, then
-179 to 180, then 0 to 359.

### A note on decimal cell sizes

The join matches longitudes and latitudes exactly, so both tables need the very
same numbers. For a cell size of 0.25, they always are: 0.25 can be stored
exactly, and a longitude such as 285.75 is the same however it was written. For
a size like 0.1, a computer cannot store the numbers exactly, and the same place
can be written several ways. Take 285.9 degrees, the cell at 2,859 cells east of
0:

| How it was written | The number you get |
| --- | --- |
| 2859 cells times 0.1, or `np.arange(0, 360, 0.1)` | 285.90000000000003 |
| `np.linspace(0, 359.9, 3600)`, or typed in as 285.9 | 285.9 |
| Saved in a file as 32-bit numbers | 285.8999938964844 |

`sum_population_to_grid()` names every column as a whole number of cells times
the cell size, the first row of this table, which is what `np.arange` gives. If
your table was built another way, the join stops with an error that says how many
rows found no match. Rebuild the longitudes in your table the same way, for
example with `np.rint(longitude / 0.1) * 0.1`, before you join.

```python
import population_exposure as pe

cells = pe.sum_population_to_grid(
    "landscan-global-2024.tif",
    cell_size=0.25,
    longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
)
```

You can also pass the choice as text, such as `longitude_range="starts_at_zero"`.

If the numbers do not match, the join stops with an error, and it says how many
rows found no match. A table that runs from -180 to 179.75 joined to a grid
that runs from 0 to 359.75, for example, fails on every row west of Greenwich, which
is half of them.

The raster is read a few rows of cells at a time (`rows_per_chunk`), so a world
file never has to be loaded whole. The function raises an error if the people
in the grid do not match the people in the raster.

## Recipe: people in each square, and inside one outline

A common job is to start with a table of grid squares, add the people who live
in each square, and then add the people who live in each square *and* inside
one country's outline. The numbers below are made up so you can check every
step. The world has 1 degree cells with 10 people in each, so it holds
360 × 180 × 10 = 648,000 people. The squares are 2 degrees wide, and the
outline is a box from 76.5 to 70.5 degrees west and from 37.5 to 43.5 degrees
north, which holds 6 × 6 cells, or 360 people.

```python
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.transform import from_origin

import population_exposure as pe

# A made-up world of 1 degree cells with 10 people in every cell.
with rasterio.open(
    "toy-world.tif",
    "w",
    driver="GTiff",
    height=180,
    width=360,
    count=1,
    dtype="int32",
    crs="EPSG:4326",
    transform=from_origin(-180, 90, 1, 1),
    nodata=-1,
) as out:
    out.write(np.full((180, 360), 10, dtype="int32"), 1)

# Step 1. A table of 2 degree squares, like a climate table.
people = pe.sum_population_to_grid("toy-world.tif", cell_size=2.0)
squares = people[["longitude", "latitude"]].copy()
squares["heat_days"] = 12.0

# Step 2. Add the people in each square.
squares = pe.assign_population(squares, people)
print(f"{len(squares):,} squares, {squares['population'].sum():,.0f} people")

# Step 3. Add the people inside one outline.
outline = shapely.box(-76.5, 37.5, -70.5, 43.5)
half = 1.0
shapes = gpd.GeoDataFrame(
    squares[["longitude", "latitude"]],
    geometry=[
        shapely.box(lon - half, lat - half, lon + half, lat + half)
        for lon, lat in zip(squares["longitude"], squares["latitude"])
    ],
    crs="EPSG:4326",
)
pieces = shapes[shapes.intersects(outline)].clip(outline).explode(index_parts=False)
pieces = pieces[pieces.geom_type == "Polygon"]
pieces = pe.assign_population(pieces, "toy-world.tif")
inside = (
    pieces.groupby(["longitude", "latitude"])["population"]
    .sum()
    .rename("people_inside")
    .reset_index()
)
squares = squares.merge(
    inside, on=["longitude", "latitude"], how="left", validate="1:1"
)
squares["people_inside"] = squares["people_inside"].fillna(0.0)

# Step 4. Check the numbers.
print(f"People inside the outline: {squares['people_inside'].sum():,.0f}")
whole = squares[squares["people_inside"] == squares["population"]]
print(whole[whole["people_inside"] > 0].shape[0], "squares are wholly inside")
cut = squares[
    (squares["people_inside"] > 0) & (squares["people_inside"] < squares["population"])
]
print(len(cut), "squares are cut by the border")
```

It prints:

```text
16,380 squares, 648,000 people
People inside the outline: 360
4 squares are wholly inside
12 squares are cut by the border
```

What each step does, and what to check:

1. **The squares.** `sum_population_to_grid()` makes one row for each square
   in the world: 91 rows of latitude by 180 columns of longitude, or 16,380
   squares. Use its `longitude` and `latitude` as the table, or join the people
   to a table you already have.
2. **People in each square.** `assign_population()` matches squares by their
   center. The people in all squares add up to the raster's total, 648,000. If
   they do not, a square found the wrong match or none.
3. **People inside the outline.** A border square holds people on both sides
   of the line, so the square's total cannot tell you how many are inside. Cut
   each square at the outline, count the people in each piece, and add the
   pieces back up by square. Clipping can leave a line or a point where a square only touches the
   outline, even inside a shape that also has a polygon. The library only
   accepts shapes with area, so the recipe splits each result into its parts
   and keeps the polygons.
4. **Checks.** The people inside add up to 360, which is the 6 × 6 cells of the
   outline. A square wholly inside has the same number in both columns. A square
   the border cuts has fewer in `people_inside`. For example, the square centered
   at 76 degrees west and 44 degrees north has 40 people, and the part of it
   inside the outline has 7.5: 1.5 cells wide by 0.5 cells tall is 0.75 of a
   cell, or 7.5 people.

Three things to watch with a real world grid:

- **Squares near the date line.** The recipe is for outlines more than one
  square away from the date line. By default, the column of squares on the line
  is centered on -180, but the raster holds that column in two halves, one at
  each end. A box drawn around -180 reaches only the half at the western end, so
  an outline near 180 degrees east would find no people. Count such an outline
  as two pieces, one on each side of the line.
- **The longitude range.** The squares' shapes must use the same numbers as the
  raster and your outline, which run from -180 to 180. If you choose
  `longitude_range="starts_at_zero"`, the square at 76 degrees west is labeled
  284, and a box built from 284 reaches nowhere near the outline. Build the
  shapes from the default numbers, and keep your table's own `longitude` for
  the final merge. Pick the range that matches your table, as in "Choosing the
  longitude range" above.
- **The square's shape.** A square is its center plus or minus half its width.
  If your table gives only centers, build the shapes the way the recipe does, so
  the pieces line up with the squares.

## Reporting checklist

With each result, report:

- the population source or release, the population year, and whether it counts
  residents or ambient (daily average) population;
- the footprint date, and the threshold or rule you used to select the footprint;
- the method used to assign population (coverage-weighted extraction, raster sum
  resampling, or exact table-key match);
- whether you moved data between coordinate systems, and in which direction;
- any gaps in population support and how you handled them. Use the coverage and
  data-support facts the result carries. `population_coverage_fraction` and
  `population_coverage_complete` show how much of the footprint the grid reached
  over. `population_data_fraction` and `population_data_complete` show how much
  of it the grid had values for. Raster results keep the same facts in
  `attrs["population_assignment"]` as `coverage_fraction`,
  `coverage_complete`, `data_fraction` and `data_complete`. Name any option
  you turned on to allow gaps;
  and
- for rasters, the conservation difference, described as a check on the math of
  lining up the grids. It does not validate the source and is not a margin of
  error.

## API reference

The public API is kept small on purpose.

```{eval-rst}
.. autofunction:: population_exposure.assign_population

.. autoclass:: population_exposure.PopulationGrid
   :members: close, closed

.. autofunction:: population_exposure.sum_population_to_grid

.. autoclass:: population_exposure.LongitudeRange

.. autoexception:: population_exposure.CrsMismatchError

.. autoexception:: population_exposure.MissingPopulationDataError

.. autoexception:: population_exposure.PartialCoverageError

.. automodule:: population_exposure.populations
   :members: list, info, download, register, SourceInfo, SelectionInfo, LandScanPrimaryUse, LandScanSector
   :undoc-members:
```

## Links

- [Source code](https://github.com/palewire/population-exposure)
- [Issue tracker](https://github.com/palewire/population-exposure/issues)
- [Changelog](https://github.com/palewire/population-exposure/blob/main/CHANGELOG.md)
- [PyPI package](https://pypi.org/project/population-exposure/)

## About

Ben Welsh and Casey Miller released `population-exposure` in 2026 after developing it for the [Reuters Climate Monitor](https://www.reuters.com/graphics/CLIMATE-AUTOMATED/MONITOR/akpeykqqapr/). GitHub Copilot, an AI-powered text generator, helped
draft this documentation.
