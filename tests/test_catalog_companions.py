"""Catalog rasters must be single files, so their fingerprint covers everything GDAL reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import rasterio
from rasterio.enums import MaskFlags

from population_exposure import populations
from tests.test_populations import use_tiny_source, write_population

if TYPE_CHECKING:
    from pathlib import Path

SELECTION = "worldpop-global-1km:2020"


def add_external_mask(path: Path) -> Path:
    """Give a raster an external ``.msk`` file that hides one cell."""
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK="NO"), rasterio.open(path, "r+") as ds:
        ds.write_mask(np.array([[255, 0], [255, 255]], dtype="uint8"))
    assert MaskFlags.per_dataset in rasterio.open(path).mask_flag_enums[0]
    mask = path.with_name(f"{path.name}.msk")
    assert mask.is_file()
    return mask


def test_registering_a_raster_with_an_external_mask_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mask beside the file would change the population without the checksum."""
    use_tiny_source(monkeypatch, "worldpop-global-1km")
    original = write_population(tmp_path / "worldpop-global-1km-2020.tif")
    mask = add_external_mask(original)

    with pytest.raises(ValueError, match=r"single GeoTIFF.*\.msk"):
        populations.register(SELECTION, original, cache_dir=tmp_path / "cache")

    assert mask.is_file()


def test_a_clean_raster_still_registers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single-file GeoTIFF is accepted as before."""
    use_tiny_source(monkeypatch, "worldpop-global-1km")
    original = write_population(tmp_path / "worldpop-global-1km-2020.tif")

    registered = populations.register(SELECTION, original, cache_dir=tmp_path / "cache")

    assert registered.is_file()


def test_reregistering_removes_a_stale_mask_from_the_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mask left from an earlier file is deleted when a clean file is installed."""
    use_tiny_source(monkeypatch, "worldpop-global-1km")
    cache = tmp_path / "cache"
    original = write_population(tmp_path / "worldpop-global-1km-2020.tif")
    registered = populations.register(SELECTION, original, cache_dir=cache)
    stale = registered.with_name(f"{registered.name}.msk")
    stale.write_bytes(b"stale")

    populations.register(SELECTION, original, cache_dir=cache)

    assert not stale.exists()


def test_a_cached_raster_with_a_mask_is_refused_at_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mask that appears next to a cached raster is refused, not trusted."""
    use_tiny_source(monkeypatch, "worldpop-global-1km")
    cache = tmp_path / "cache"
    original = write_population(tmp_path / "worldpop-global-1km-2020.tif")
    registered = populations.register(SELECTION, original, cache_dir=cache)
    stale = add_external_mask(registered)

    with pytest.raises(ValueError, match=r"single GeoTIFF.*\.msk"):
        populations.download(SELECTION, cache_dir=cache)

    assert stale.is_file()
