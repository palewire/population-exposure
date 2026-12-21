"""Count the world and United States population in real catalog files.

Shared by ``tests/test_release_population.py`` and
``scripts/update_release_totals.py``. Every count goes through the package's
public functions, so these checks test the same code readers use.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio

import population_exposure as pe
from population_exposure.populations._sources import SOURCES

DATA = Path(__file__).with_name("data") / "release_population"
US_OUTLINE = DATA / "united_states_50m.geojson"
EXPECTED = DATA / "expected_totals.json"
CACHE_ENV = "POPULATION_EXPOSURE_RELEASE_CACHE"
# Set to 1 to count every recorded file instead of the release set.
ALL_ENV = "POPULATION_EXPOSURE_RELEASE_ALL"
# The files counted before each release. Every year of a source goes through
# the same code, so one file per source is enough, plus the grids most unlike
# the rest: the oldest and newest LandScan, whose 2024 file also has ORNL's
# stated world total, and the oldest GHS-POP, which is converted from Mollweide
# like its 2020 file. The other recorded years still feed the quick checks on
# the recorded totals.
RELEASE_SET = (
    "ghsl-r2023a-mollweide-1km:1975",
    "ghsl-r2023a-mollweide-1km:2020",
    "gpwv4-r11-count:2020",
    "landscan-global:2000",
    "landscan-global:2024",
    "landscan-global:2026",
    "worldpop-global-1km:2020",
)
# How many source cells wide each cell of the coarse world footprint is. A raster
# result holds the whole grid in memory, so a coarse footprint keeps the world
# count small: a 1 km world file becomes a grid of about 3,600 by 1,800 cells,
# about 90 MB. Much coarser cells would make each warped block reach over a
# huge part of the source file, which takes far more memory, not less.
COARSE_FACTOR = 10


@dataclass(frozen=True, slots=True)
class Totals:
    """The people counted in one catalog file.

    Attributes:
        selection: The catalog choice, such as ``"landscan-global:2024"``.
        sha256: The fingerprint of the file that was counted.
        file_total: The sum of every valid cell, read from the file's receipt.
        world: The world total counted through the package.
        world_method: How the world was counted: ``"sum_population_to_grid"``
            for files in longitude and latitude, or ``"raster footprint"``
            (``assign_population`` with a footprint grid whose cells are 10
            source cells wide, over the file's whole area) for other map
            systems.
        united_states: The people inside the Natural Earth US outline, from
            ``assign_population``.
    """

    selection: str
    sha256: str
    file_total: float
    world: float
    world_method: str
    united_states: float


def cache_folder() -> Path | None:
    """Return the cache folder named by the environment, if any.

    Returns:
        The folder, or None when ``POPULATION_EXPOSURE_RELEASE_CACHE`` is unset.

    Examples:
        >>> cache_folder() is None or cache_folder().is_dir()
        True
    """
    value = os.environ.get(CACHE_ENV)
    return Path(value).expanduser() if value else None


def release_selections(recorded: dict[str, dict[str, object]]) -> list[str]:
    """Return the files to count in a release check.

    Args:
        recorded: The recorded totals, keyed by selection.

    Returns:
        The release set, or every recorded selection when
        ``POPULATION_EXPOSURE_RELEASE_ALL`` is ``1``.

    Examples:
        >>> release_selections({}) == list(RELEASE_SET)  # doctest: +SKIP
        True
    """
    if os.environ.get(ALL_ENV) == "1":
        return sorted(recorded)
    return list(RELEASE_SET)


def cached_selections(cache: Path) -> list[str]:
    """List every catalog choice with a checked file in the cache.

    Args:
        cache: The cache folder.

    Returns:
        The choices, in catalog order.

    Examples:
        >>> cached_selections(Path("missing"))
        []
    """
    found = []
    for source in SOURCES.values():
        for year in source.years:
            selection = f"{source.source_id}:{year}"
            try:
                pe.populations.download(selection, cache_dir=cache, offline=True)
            except ValueError:
                continue
            found.append(selection)
    return found


def count(selection: str, cache: Path) -> Totals:
    """Count the world and United States population in one cached file.

    Args:
        selection: The catalog choice.
        cache: The cache folder that holds its checked file.

    Returns:
        The counts.

    Examples:
        >>> count("landscan-global:2024", Path("cache"))  # doctest: +SKIP
    """
    path = pe.populations.download(selection, cache_dir=cache, offline=True)
    receipt = json.loads(path.with_suffix(".tif.json").read_text())
    if SOURCES[selection.split(":")[0]].crs == "EPSG:4326":
        cells = pe.sum_population_to_grid(path, cell_size=1.0)
        world = float(np.nansum(cells["population"].to_numpy()))
        method = "sum_population_to_grid"
    else:
        world = count_through_a_coarse_footprint(path)
        method = "raster footprint"
    with pe.PopulationGrid(path) as grid:
        united_states = pe.assign_population(
            gpd.read_file(US_OUTLINE),
            grid,
            allow_reprojection=True,
            antimeridian="split",
        )
    return Totals(
        selection=selection,
        sha256=str(receipt["local_sha256"]),
        file_total=float(receipt["observed"]["population_total"]),
        world=world,
        world_method=method,
        united_states=float(united_states["population"].iloc[0]),
    )


def count_through_a_coarse_footprint(path: Path) -> float:
    """Count a world file through the raster path, on a much coarser footprint.

    The footprint uses the file's own map system and corner, with cells
    ``COARSE_FACTOR`` source cells wide. It reaches a little past the file's
    last row and column, so partial coverage is allowed, and every person in
    the file falls inside it.

    Args:
        path: A population GeoTIFF.

    Returns:
        The people counted on the coarse footprint grid.

    Examples:
        >>> count_through_a_coarse_footprint(Path("ghsl.tif"))  # doctest: +SKIP
        7840952947.0
    """
    with rasterio.open(path) as source:
        transform = source.transform * source.transform.scale(COARSE_FACTOR)
        shape = (
            math.ceil(source.height / COARSE_FACTOR),
            math.ceil(source.width / COARSE_FACTOR),
        )
        crs = source.crs
    with tempfile.TemporaryDirectory() as folder:
        footprint = Path(folder) / "coarse-footprint.tif"
        with rasterio.open(
            footprint,
            "w",
            driver="GTiff",
            height=shape[0],
            width=shape[1],
            count=1,
            dtype="uint8",
            crs=crs,
            transform=transform,
        ) as dataset:
            dataset.write(np.ones(shape, dtype="uint8"), 1)
        result = pe.assign_population(footprint, path, allow_partial_coverage=True)
    return float(result.attrs["population_assignment"]["aligned_total"])


def read_expected() -> dict[str, dict[str, object]]:
    """Read the recorded expected totals.

    Returns:
        A mapping from selection to its recorded totals.

    Examples:
        >>> isinstance(read_expected(), dict)
        True
    """
    if not EXPECTED.exists():
        return {}
    return json.loads(EXPECTED.read_text())


def write_expected(totals: list[Totals]) -> None:
    """Record expected totals, keeping entries for files not counted this time.

    Args:
        totals: The new counts.

    Examples:
        >>> write_expected([])  # doctest: +SKIP
    """
    merged = read_expected()
    for entry in totals:
        merged[entry.selection] = asdict(entry)
    order = {selection: index for index, selection in enumerate(_catalog_order())}
    ordered = dict(sorted(merged.items(), key=lambda item: order.get(item[0], 10**6)))
    EXPECTED.write_text(json.dumps(ordered, indent=2) + "\n")


def _catalog_order() -> list[str]:
    """List every catalog choice in catalog order.

    Returns:
        The choices.

    Examples:
        >>> _catalog_order()[0].startswith("worldpop-global-1km:")
        True
    """
    return [
        f"{source.source_id}:{year}"
        for source in SOURCES.values()
        for year in source.years
    ]
