# Assignment and data coverage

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
| `population_column` | The name of the new column or raster variable that holds the population. It defaults to `population`. For tables and map shapes, it cannot be the name of a column the footprint already has. For rasters, it cannot be `footprint`, `x`, `y`, or `spatial_ref`. |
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
4. **Round if needed.** The package never rounds or turns unknown into `0`.
   Keep unknown values separate from real zeroes.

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
exposed["population"] = exposed["population"].round()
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

Allowing partial coverage adds two columns. They make sure nobody mistakes a
partial result for a complete one:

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

The two fractions are measured in different ways. Neither one is a share of the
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
