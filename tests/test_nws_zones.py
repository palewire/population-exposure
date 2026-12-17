"""Tests built from real National Weather Service zones.

The fixture holds four zones from the NWS public API, as simplified by the
Reuters Data Wire build (public domain, see https://www.weather.gov/disclaimer):

* ``FLZ050`` and ``FLC103`` are Florida zones that the API returns as a
  GeometryCollection of overlapping polygons. They also cover almost the same
  ground, as a forecast zone and a county do.
* ``FLZ149`` is an ordinary Florida MultiPolygon.
* ``ASZ004`` is an American Samoa zone, where the population raster has no data.

The population raster is made here: 100 people in every one-degree cell, so
the people in a shape are 100 times its area in square degrees.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon, box

from population_exposure import MissingPopulationDataError, assign_population

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Geometry is in a geographic CRS"),
]

ZONES = Path(__file__).parent / "fixtures" / "nws_zones" / "zones.geojson"


@pytest.fixture
def zones() -> gpd.GeoDataFrame:
    """Return the four real zones, with bundles left as the API sent them."""
    return gpd.read_file(ZONES).set_index("id")


@pytest.fixture
def population(tmp_path: Path) -> Path:
    """Return a raster of 100 people per cell, with no data around American Samoa."""
    data = np.full((46, 92), 100.0)
    data[:, 0:6] = -9999  # longitudes -172 to -166
    path = tmp_path / "population.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=46,
        width=92,
        count=1,
        dtype="float64",
        crs="EPSG:4326",
        transform=from_origin(-172, 31, 1, 1),
        nodata=-9999,
    ) as dataset:
        dataset.write(data, 1)
    return path


def merged(zones: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Flatten bundles the way the docs recommend: explode, then dissolve."""
    parts = zones.reset_index().explode(index_parts=False).explode(index_parts=False)
    return parts.dissolve(by="id", sort=False)


def test_real_bundles_raise_and_say_how_to_fix_them(
    zones: gpd.GeoDataFrame, population: Path
) -> None:
    """A zone sent as a GeometryCollection stops the call with a plain message."""
    assert zones.geom_type["FLZ050"] == "GeometryCollection"

    with pytest.raises(ValueError, match=r"Found GeometryCollection.*explode"):
        assign_population(zones.loc[["FLZ050"]], population)


def test_every_bundle_raises_even_when_it_holds_only_polygons(
    population: Path,
) -> None:
    """There is no switch that lets a GeometryCollection through."""
    for parts in (
        [box(-84, 27, -83, 28)],
        [box(-84, 27, -83, 28), LineString([(-84, 27), (-83, 28)])],
    ):
        footprint = gpd.GeoDataFrame(
            geometry=[GeometryCollection(parts)], crs="EPSG:4326"
        )
        with pytest.raises(ValueError, match="GeometryCollection"):
            assign_population(footprint, population)


def test_the_parts_of_a_real_bundle_overlap(zones: gpd.GeoDataFrame) -> None:
    """Listing the parts together makes an invalid shape, so they must be merged."""
    parts = zones.loc[["FLZ050"]].explode(index_parts=False).explode(index_parts=False)

    assert not MultiPolygon(list(parts.geometry)).is_valid
    assert merged(zones.loc[["FLZ050"]]).is_valid.all()


def test_overlapping_parts_are_refused_when_left_as_a_multipolygon(
    zones: gpd.GeoDataFrame, population: Path
) -> None:
    """The naive fix fails loudly instead of counting the overlap twice."""
    parts = zones.loc[["FLZ050"]].explode(index_parts=False).explode(index_parts=False)
    naive = gpd.GeoDataFrame(
        geometry=[MultiPolygon(list(parts.geometry))], crs="EPSG:4326"
    )

    with pytest.raises(ValueError, match="invalid geometry"):
        assign_population(naive, population)


def test_merged_zone_counts_people_once(
    zones: gpd.GeoDataFrame, population: Path
) -> None:
    """With 100 people per square degree, a zone holds 100 times its area."""
    flat = merged(zones.loc[["FLZ050"]])

    result = assign_population(flat, population)

    assert result["population"].iloc[0] == pytest.approx(100 * flat.area.iloc[0])


def test_forecast_zone_and_county_overlap_and_are_counted_separately(
    zones: gpd.GeoDataFrame, population: Path
) -> None:
    """Overlapping zones need allow_overlaps, and their totals must not be added."""
    flat = merged(zones.loc[["FLZ050", "FLC103"]])

    with pytest.raises(ValueError, match="overlapping polygons"):
        assign_population(flat, population)

    result = assign_population(flat, population, allow_overlaps=True)
    together = 100 * flat.geometry.union_all().area

    assert result["population"].to_list() == pytest.approx(
        [100 * flat.area["FLZ050"], 100 * flat.area["FLC103"]]
    )
    assert result["population"].sum() > together * 1.9


def test_a_zone_with_no_population_data_is_unknown_not_zero(
    zones: gpd.GeoDataFrame, population: Path
) -> None:
    """American Samoa has no data: an error by default, NaN when allowed."""
    footprint = zones.loc[["FLZ149", "ASZ004"]]

    with pytest.raises(MissingPopulationDataError, match="ASZ004"):
        assign_population(footprint, population)

    result = assign_population(
        footprint, population, allow_missing_population_data=True
    )

    assert pd.isna(result["population"]["ASZ004"])
    assert result["population"]["FLZ149"] > 0


def test_nws_zones_need_only_two_options(
    zones: gpd.GeoDataFrame, population: Path
) -> None:
    """No reprojection or partial coverage is needed for zones and LandScan."""
    footprint = merged(zones)

    result = assign_population(
        footprint,
        population,
        allow_overlaps=True,
        allow_missing_population_data=True,
    )

    assert len(result) == 4
    assert result["population"].isna().to_list() == [False, False, False, True]


def test_an_invalid_shape_raises(population: Path) -> None:
    """A bow-tie polygon is refused, with or without other shapes."""
    bowtie = Polygon([(-84, 27), (-82, 29), (-82, 27), (-84, 29)])
    footprint = gpd.GeoDataFrame(geometry=[bowtie], crs="EPSG:4326")

    with pytest.raises(ValueError, match="invalid geometry"):
        assign_population(footprint, population)


def test_docs_recipe_totals_under_overlapping_zones(
    zones: gpd.GeoDataFrame, population: Path
) -> None:
    """The docs recipe: flatten, count each zone, merge once for a true total."""
    zones = zones.reset_index().rename(columns={"id": "zone_id"})
    zones = zones.explode(index_parts=False).explode(index_parts=False)
    zones = zones.dissolve(by="zone_id", sort=False)
    exposed = assign_population(
        zones,
        population,
        allow_overlaps=True,
        allow_missing_population_data=True,
    )
    exposed["population"] = exposed["population"].round().fillna(0)

    overlapping = exposed.loc[["FLZ050", "FLC103"], "population"]
    one_shape = gpd.GeoDataFrame(
        geometry=[zones.loc[["FLZ050", "FLC103"]].union_all()], crs=zones.crs
    )
    total = assign_population(one_shape, population)["population"].iloc[0]

    assert exposed["population"]["ASZ004"] == 0
    assert overlapping.sum() > total * 1.9
    assert total == pytest.approx(100 * one_shape.area.iloc[0])
