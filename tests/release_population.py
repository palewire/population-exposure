"""Count the world and United States population in real catalog files.

Shared by ``tests/test_release_population.py`` and
``scripts/update_release_totals.py``. Every count goes through the package's
public functions, so these checks test the same code readers use.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np

import population_exposure as pe
from population_exposure.populations._sources import SOURCES

DATA = Path(__file__).with_name("data") / "release_population"
US_OUTLINE = DATA / "united_states_50m.geojson"
EXPECTED = DATA / "expected_totals.json"
CACHE_ENV = "POPULATION_EXPOSURE_RELEASE_CACHE"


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
            (``assign_population`` with the file as its own footprint) for
            other map systems.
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
        assignment = pe.assign_population(path, path)
        world = float(assignment.attrs["population_assignment"]["aligned_total"])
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
