"""Regenerate the offline UNOSAT FL20221125COD vector golden fixture.

This maintenance-only script downloads about 910 MB. It is intentionally not
part of the package API or normal test suite.

Example:
    # The final argument is OUTPUT_DIRECTORY and must not already exist.
    uv run python scripts/regenerate_unosat_vector_golden.py \
        --accept-download /tmp/unosat_fl20221125cod_basankusu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import geopandas as gpd
import rasterio
import shapely
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import transform as window_transform

from population_exposure import assign_population, populations
from population_exposure.populations._archives import extract_members

UNOSAT_WORKBOOK_URL = (
    "https://unosat.org/static/unosat_filesystem/3456/"
    "UNOSAT_Population_Exposure_FL20221125COD_November_2019_2020_2021_2022_"
    "Equateur_NordUbangi_SudUbangi_RDC_FR.xlsx"
)
UNOSAT_VECTOR_URL = (
    "https://unosat.org/static/unosat_filesystem/3456/FL20221125COD_SHP.zip"
)
OCHA_BOUNDARIES_URL = (
    "https://data.humdata.org/dataset/f42132b9-8cc6-4201-b020-9259c56e8868/"
    "resource/7514482b-f7af-4654-8ea2-e8a34a6acb6a/download/"
    "cod_admin_boundaries.shp.zip"
)
WORLDPOP_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/"
    "0_Mosaicked/ppp_2020_1km_Aggregated.tif"
)
UNOSAT_WORKBOOK_SHA256 = "e6a68d2b0f1ad8d78c00d126cc04e9fca2ca96c5493727d54219f76b894970c6"  # pragma: allowlist secret
UNOSAT_VECTOR_SHA256 = "1003786f22094ca038b2ab39576614e4ac5d38606f18880257be83d84d819f33"  # pragma: allowlist secret
OCHA_BOUNDARIES_SHA256 = "a819758bebacb042a167701c84e0a227c96ad9ee769b39dfa9d3ec70977161fd"  # pragma: allowlist secret
WORLDPOP_SHA256 = "d98f9efd911ed4afed696dff9024b20a4e3ec5bf6c0e21f241a26725b7df0866"  # pragma: allowlist secret
DOWNLOAD_TIMEOUT_SECONDS = 120
VECTOR_MEMBER = (
    "FL20221125COD_SHP/"
    "VIIRS_20221101_20221128_MaximumFloodWaterExtent_Equateur_NordUbangi_"  # pragma: allowlist secret
    "SudUbangiProvinces_DRC"
)
PUBLISHED_POPULATION = 9570.69032327
PUBLISHED_AREA_SQKM = 393.735


def sha256(path: Path) -> str:
    """Return the SHA-256 digest for one file.

    Args:
        path: File whose bytes will be hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.

    Examples:
        >>> sha256(Path("data.bin"))
        '...'
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_sha256: str) -> None:
    """Download one source file and require its known content digest.

    Args:
        url: Stable official source URL.
        destination: Local path where the source is written.
        expected_sha256: Expected lowercase SHA-256 digest.

    Raises:
        ValueError: If the URL does not use HTTPS, or if the downloaded bytes
            differ from the recorded source digest.

    Examples:
        >>> download("https://example.test/source", Path("source"), "...")
    """
    if urlsplit(url).scheme != "https":
        raise ValueError(f"Source URL must use HTTPS: {url}.")
    with (
        urllib.request.urlopen(  # noqa: S310 -- HTTPS required above.
            url,
            timeout=DOWNLOAD_TIMEOUT_SECONDS,
        ) as response,
        destination.open("wb") as output,
    ):
        shutil.copyfileobj(response, output)
    observed = sha256(destination)
    if observed != expected_sha256:
        raise ValueError(
            f"Source checksum mismatch for {url}: expected {expected_sha256}, "
            f"got {observed}."
        )


def crop_population(
    population_path: Path,
    footprint: gpd.GeoDataFrame,
    destination: Path,
) -> tuple[float, float]:
    """Write a minimal WorldPop crop and calculate two coverage totals.

    Args:
        population_path: Full WorldPop 2020 count raster.
        footprint: Valid, non-empty Basankusu water-extent polygon in raster CRS.
        destination: GeoTIFF location for the cropped population cells.

    Returns:
        Pair containing the full crop total and a cell-center inclusion total.

    Examples:
        >>> crop_population(Path("worldpop.tif"), footprint, Path("crop.tif"))
        (..., ...)
    """
    with rasterio.open(population_path) as source:
        window = geometry_window(source, footprint.geometry, pad_x=1, pad_y=1)
        values = source.read(1, window=window, masked=True)
        profile = source.profile.copy()
        profile.update(
            height=window.height,
            width=window.width,
            transform=window_transform(window, source.transform),
            compress="deflate",
            predictor=3,
            zlevel=9,
        )
        with rasterio.open(destination, "w", **profile) as output:
            output.write(values.filled(source.nodata), 1)

        included = geometry_mask(
            footprint.geometry,
            out_shape=values.shape,
            transform=window_transform(window, source.transform),
            invert=True,
        )
        cell_center_total = float(values[included].sum(dtype="float64"))
        crop_total = float(values.sum(dtype="float64"))
    return crop_total, cell_center_total


def build_fixture(output_directory: Path, sources_directory: Path) -> None:
    """Build the Basankusu water-extent fixture from checked official sources.

    Args:
        output_directory: Directory path that must not already exist and will
            receive offline test data.
        sources_directory: Directory holding the verified source downloads.

    Raises:
        ValueError: If source layers, dates, coordinate systems, or population
            catalog identity differ from the recorded source facts.

    Examples:
        >>> build_fixture(Path("fixture"), Path("downloads"))
    """
    vector_archive = sources_directory / "unosat-vectors.zip"
    boundary_archive = sources_directory / "ocha-boundaries.zip"
    extracted = sources_directory / "extracted"
    extract_members(vector_archive, extracted, (VECTOR_MEMBER,))
    extract_members(
        boundary_archive,
        extracted,
        ("cod_admin2",),
    )

    source_water = gpd.read_file(
        extracted / f"{VECTOR_MEMBER}.shp",
        engine="pyogrio",
    )
    boundary = gpd.read_file(extracted / "cod_admin2.shp", engine="pyogrio")
    if (
        len(source_water) != 1
        or source_water.crs.to_string() != "EPSG:4326"
        or source_water["EventCode"].item() != "FL20221125COD"
        or source_water["Sensor_ID"].item() != "VIIRS-NOAA"
        or source_water["Water_Clas"].item()
        != "Maximum Satellite Observed Water (Cumulative)"
    ):
        raise ValueError("UNOSAT source is not the expected single VIIRS layer.")
    if str(source_water["Sensor_Dat"].item().date()) != "2022-11-28":
        raise ValueError("UNOSAT source date is not 2022-11-28.")
    source_geometry = source_water.geometry.iloc[0]
    invalid_reason = shapely.is_valid_reason(source_geometry)
    if source_water.geometry.is_valid.all() or invalid_reason is None:
        raise ValueError("Expected the recorded invalid UNOSAT source geometry.")

    district = boundary.loc[boundary["adm2_pcode"].eq("CD4107")].copy()
    if len(district) != 1 or district["adm2_name"].item() != "Basankusu":
        raise ValueError("OCHA boundary package does not identify Basankusu as CD4107.")

    repaired_water = shapely.make_valid(source_geometry)
    footprint = gpd.GeoDataFrame(
        {"district": ["Basankusu"], "pcode": ["CD4107"]},
        geometry=[repaired_water.intersection(district.geometry.iloc[0])],
        crs=source_water.crs,
    )
    if not footprint.geometry.is_valid.all() or footprint.geometry.is_empty.any():
        raise ValueError("Repaired Basankusu footprint geometry is not valid.")
    area_sqkm = float(footprint.to_crs(6933).area.item() / 1_000_000)
    if abs(area_sqkm - PUBLISHED_AREA_SQKM) > 0.001:
        raise ValueError(
            f"Basankusu area differs from published value: {area_sqkm} km2."
        )

    selected = populations.info("worldpop-global-1km:2020")
    if selected.official_url != WORLDPOP_URL:
        raise ValueError("WorldPop catalog URL no longer matches this fixture source.")

    output_directory.mkdir(parents=True, exist_ok=False)
    footprint_path = output_directory / "footprint.geojson"
    population_path = output_directory / "population.tif"
    metadata_path = output_directory / "metadata.json"
    footprint.to_file(footprint_path, driver="GeoJSON", engine="pyogrio")
    full_source_assigned = assign_population(
        footprint,
        sources_directory / "worldpop-2020.tif",
    )
    full_source_exactextract_total = float(full_source_assigned["population"].item())
    crop_total, cell_center_total = crop_population(
        sources_directory / "worldpop-2020.tif",
        footprint,
        population_path,
    )
    assigned = assign_population(footprint, population_path)
    exactextract_total = float(assigned["population"].item())
    with rasterio.open(population_path) as crop:
        crop_shape = list(crop.shape)
        crop_bounds = list(crop.bounds)

    metadata = {
        "fixture": "UNOSAT FL20221125COD Basankusu 2022 maximum surface water",
        "evidence": {
            "category": "real-data method comparison",
            "proves": (
                "The documented derived geometry and registry WorldPop comparator "
                "produce stable coverage-weighted ExactExtract-wrapper and "
                "cell-center reference totals, including their measured disagreement "
                "with the published workbook value."
            ),
            "does_not_prove": (
                "The workbook does not provide a population URL, version, hash, or "
                "edge rule, so the registry WorldPop mosaic is only a plausible "
                "comparator. This fixture does not reproduce or validate UNOSAT's "
                "unpublished process."
            ),
        },
        "sources": {
            "unosat_workbook": {
                "citation": (
                    "UNITAR-UNOSAT. Population Exposure FL20221125COD, Equateur, "
                    "Nord-Ubangi, and Sud-Ubangi, Democratic Republic of the Congo."
                ),
                "reuse": (
                    "No specific reuse license is stated in the linked UNOSAT source "
                    "artifact. It is not shipped; the published values are recorded "
                    "only for method comparison."
                ),
                "sha256": UNOSAT_WORKBOOK_SHA256,
                "url": UNOSAT_WORKBOOK_URL,
            },
            "unosat_vector": {
                "citation": (
                    "UNITAR-UNOSAT. FL20221125COD VIIRS maximum satellite observed "
                    "water extent, 2022-11-28."
                ),
                "reuse": (
                    "No specific reuse license is stated in the linked UNOSAT source "
                    "artifact. The shipped geometry is a small test-only derivative; "
                    "its redistribution status is unresolved and the repository's "
                    "MIT license does not grant reuse rights."
                ),
                "sha256": UNOSAT_VECTOR_SHA256,
                "url": UNOSAT_VECTOR_URL,
            },
            "ocha_boundaries": {
                "citation": (
                    "OCHA Democratic Republic of the Congo, OCHA Field Information "
                    "Services, and HDX. Democratic Republic of the Congo - "
                    "Subnational Administrative Boundaries, COD-AB v01."
                ),
                "release": "COD-AB v01, valid 2019-09-11",
                "reuse": (
                    "CC BY-IGO 3.0: "
                    "https://creativecommons.org/licenses/by/3.0/igo/legalcode. "
                    "Retain OCHA, OCHA FIS, and HDX attribution."
                ),
                "sha256": OCHA_BOUNDARIES_SHA256,
                "url": OCHA_BOUNDARIES_URL,
            },
            "worldpop": {
                "catalog_selection": "worldpop-global-1km:2020",
                "citation": (
                    "WorldPop. Unconstrained global mosaics 2000-2020, 1 km "
                    "resolution, 2020."
                ),
                "record_url": "https://hub.worldpop.org/geodata/listing?id=64",
                "reuse": (
                    "CC BY 4.0: https://creativecommons.org/licenses/by/4.0/. "
                    "Retain WorldPop attribution when reusing the cropped raster."
                ),
                "sha256": WORLDPOP_SHA256,
                "url": WORLDPOP_URL,
            },
        },
        "source_layer": {
            "area_sqkm": 6760.57,
            "crs": source_water.crs.to_string(),
            "geometry_valid_before_repair": False,
            "invalid_reason": invalid_reason,
            "layer": f"{VECTOR_MEMBER}.shp",
            "repair": "shapely.make_valid",
            "sensor": "VIIRS-NOAA",
            "sensor_date": "2022-11-28",
            "source_feature_count": 1,
            "source_geometry_sha256": hashlib.sha256(source_geometry.wkb).hexdigest(),
            "source_overlap_pairs": 0,
            "water_class": "Maximum Satellite Observed Water (Cumulative)",
        },
        "district": {"name": "Basankusu", "pcode": "CD4107"},
        "published": {
            "area_sqkm": PUBLISHED_AREA_SQKM,
            "population": PUBLISHED_POPULATION,
        },
        "measured": {
            "area_sqkm": area_sqkm,
            "cell_center_population": cell_center_total,
            "crop_population": crop_total,
            "crop_raster_bounds": crop_bounds,
            "crop_raster_shape": crop_shape,
            "exactextract_population": exactextract_total,
            "exactextract_difference_from_published": (
                exactextract_total - PUBLISHED_POPULATION
            ),
            "cell_center_difference_from_published": (
                cell_center_total - PUBLISHED_POPULATION
            ),
            "full_source_exactextract_population": full_source_exactextract_total,
            "full_source_exactextract_difference_from_published": (
                full_source_exactextract_total - PUBLISHED_POPULATION
            ),
            "fixture_difference_from_full_source": (
                exactextract_total - full_source_exactextract_total
            ),
        },
        "methodology": {
            "exactextract": "Coverage-weighted population-count sum.",
            "cell_center_reference": (
                "Raster cell centers included by geometry_mask; a transparent "
                "reference for ArcGIS-style edge handling, not an ArcGIS result."
            ),
            "published_method_limit": (
                "The workbook names its sources but does not publish its ArcGIS "
                "zonal-statistics edge rule."
            ),
        },
        "derivation": {
            "footprint.geojson": (
                "Select the one UNOSAT VIIRS layer, repair its invalid geometry with "
                "shapely.make_valid, intersect it with OCHA COD-AB district CD4107, "
                "then write the resulting valid geometry as GeoJSON."
            ),
            "population.tif": (
                "Read the registry WorldPop 2020 mosaic in the footprint bounding "
                "window with one-cell padding, preserve cell values and "
                "georeferencing, then write a DEFLATE-compressed GeoTIFF crop."
            ),
        },
        "fixture_files": {
            "footprint.geojson": sha256(footprint_path),
            "population.tif": sha256(population_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Regenerate a fixture only after an explicit large-download acknowledgement.

    Args:
        None.

    Raises:
        ValueError: If a source file has changed from the recorded facts. The
            fixture is written to the supplied output directory and its
            location is printed.

    Examples:
        >>> main()
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accept-download",
        action="store_true",
        help="Confirm the approximately 910 MB official-source download.",
    )
    parser.add_argument(
        "output_directory",
        type=Path,
        help="New directory that will receive the generated fixture.",
    )
    arguments = parser.parse_args()
    if not arguments.accept_download:
        parser.error(
            "--accept-download is required because this downloads about 910 MB."
        )
    if arguments.output_directory.exists():
        parser.error(f"Output directory already exists: {arguments.output_directory}")
    if not WORLDPOP_SHA256:
        raise ValueError("Set WORLDPOP_SHA256 before running this regeneration script.")

    with tempfile.TemporaryDirectory(prefix="population-exposure-unosat-") as temporary:
        downloads = Path(temporary)
        download(
            UNOSAT_WORKBOOK_URL,
            downloads / "unosat-workbook.xlsx",
            UNOSAT_WORKBOOK_SHA256,
        )
        download(
            UNOSAT_VECTOR_URL, downloads / "unosat-vectors.zip", UNOSAT_VECTOR_SHA256
        )
        download(
            OCHA_BOUNDARIES_URL,
            downloads / "ocha-boundaries.zip",
            OCHA_BOUNDARIES_SHA256,
        )
        download(WORLDPOP_URL, downloads / "worldpop-2020.tif", WORLDPOP_SHA256)
        build_fixture(arguments.output_directory, downloads)
    print(f"Wrote UNOSAT vector golden fixture to {arguments.output_directory}")


if __name__ == "__main__":
    main()
