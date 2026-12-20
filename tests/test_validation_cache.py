"""Tests for remembering population-raster checks between calls and runs."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import from_origin
from shapely.geometry import box

import population_exposure.populations as populations
from population_exposure import (
    PopulationGrid,
    assign_population,
    sum_population_to_grid,
)
from population_exposure._raster_checks import RasterChecks
from population_exposure._validation_cache import (
    FileKey,
    PopulationCheck,
    ValidationCache,
)
from population_exposure.populations import _cache
from population_exposure.populations._api import ResolvedPopulation
from population_exposure.populations._http import sha256_file

PROFILE = {
    "driver": "GTiff",
    "width": 2,
    "height": 2,
    "count": 1,
    "dtype": "float64",
    "crs": "EPSG:4326",
    "transform": from_origin(0, 2, 1, 1),
    "nodata": -9999.0,
}


def write_population(path: Path, values: list[list[float]] | None = None) -> Path:
    """Write a two-by-two population raster that sums to 10 by default."""
    data = np.array(values or [[1.0, 2.0], [3.0, 4.0]])
    with rasterio.open(path, "w", **PROFILE) as dataset:
        dataset.write(data, 1)
    return path


def footprint() -> gpd.GeoDataFrame:
    """Return one square covering the whole population raster."""
    return gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:4326")


def bump_time(path: Path) -> None:
    """Move a file's modified time forward so it counts as changed."""
    seen = path.stat().st_mtime_ns
    os.utime(path, ns=(seen + 5_000_000_000, seen + 5_000_000_000))


@pytest.fixture
def scans(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count how many times the whole raster is read cell by cell."""
    calls: list[int] = []
    original = RasterChecks.scan_values

    def spy(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(RasterChecks, "scan_values", spy)
    return calls


def test_second_call_skips_the_full_read(tmp_path: Path, scans: list[int]) -> None:
    path = write_population(tmp_path / "pop.tif")
    first = assign_population(footprint(), path)
    second = assign_population(footprint(), path)
    assert len(scans) == 1
    assert first["population"].iloc[0] == second["population"].iloc[0] == 10.0
    assert second.attrs["population_source"]["observed"]["population_total"] == 10.0


@pytest.mark.parametrize(("scale", "offset"), [(10.0, 0.0), (1.0, 100.0)])
def test_packed_counts_are_rejected_before_using_saved_total(
    tmp_path: Path, scale: float, offset: float
) -> None:
    """Reject either transform on every entry point, even with a cached total."""
    path = write_population(tmp_path / "packed.tif")
    with rasterio.open(path, "r+") as dataset:
        dataset.scales = (scale,)
        dataset.offsets = (offset,)
    key = FileKey.from_path(path)
    assert key is not None
    ValidationCache.default().remember(key, population_total=10.0)
    hazard = write_population(tmp_path / "hazard.tif")

    message = "Write the actual population counts to a new raster"
    with pytest.raises(ValueError, match=message):
        assign_population(footprint(), path)
    with pytest.raises(ValueError, match=message):
        assign_population(hazard, path)
    with pytest.raises(ValueError, match=message):
        sum_population_to_grid(path, cell_size=90.0)
    with pytest.raises(ValueError, match=message):
        PopulationGrid(path)
    with rasterio.open(path) as reader:
        with pytest.raises(ValueError, match=message):
            RasterChecks(reader).validate_population()


def test_saved_record_is_used_by_a_fresh_process(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    ValidationCache.default().forget_memory()
    assign_population(footprint(), path)
    assert len(scans) == 1


def test_changed_file_is_read_again_and_rejected(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    write_population(path, [[1.0, -2.0], [3.0, 4.0]])
    bump_time(path)
    with pytest.raises(ValueError, match="cannot be negative"):
        assign_population(footprint(), path)
    assert len(scans) == 2
    # The failure is never saved as valid.
    with pytest.raises(ValueError, match="cannot be negative"):
        assign_population(footprint(), path)
    assert len(scans) == 3


def test_changed_size_is_read_again(tmp_path: Path, scans: list[int]) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    write_population(path, [[1.0, 1.0], [1.0, 1.0]])
    stale = path.stat()
    os.utime(path, ns=(stale.st_atime_ns, stale.st_mtime_ns))
    key = FileKey.from_path(path)
    assert key is not None
    ValidationCache.default().forget_memory()
    # Same name, different time or size means a different key and a new read.
    bump_time(path)
    result = assign_population(footprint(), path)
    assert result["population"].iloc[0] == 4.0
    assert len(scans) == 2


def test_garbled_record_is_ignored(tmp_path: Path, scans: list[int]) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    folder = _cache.Cache.resolve().root / "validation"
    records = list(folder.glob("*.json"))
    assert records
    for record in records:
        record.write_text("{not json", encoding="utf-8")
    ValidationCache.default().forget_memory()
    assert assign_population(footprint(), path)["population"].iloc[0] == 10.0
    assert len(scans) == 2


def test_record_for_other_file_version_is_ignored(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    folder = _cache.Cache.resolve().root / "validation"
    for record in folder.glob("*.json"):
        data = json.loads(record.read_text(encoding="utf-8"))
        data["population_total"] = 999.0
        data["mtime_ns"] += 1
        record.write_text(json.dumps(data), encoding="utf-8")
    ValidationCache.default().forget_memory()
    assert assign_population(footprint(), path)["population"].iloc[0] == 10.0
    assert len(scans) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores folder permissions")
def test_read_only_cache_folder_does_not_break_assignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scans: list[int],
) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(stat.S_IREAD | stat.S_IEXEC)
    monkeypatch.setenv("POPULATION_EXPOSURE_CACHE_DIR", str(locked / "inner"))
    try:
        path = write_population(tmp_path / "pop.tif")
        assert assign_population(footprint(), path)["population"].iloc[0] == 10.0
        # Memory still helps within the process.
        assign_population(footprint(), path)
        assert len(scans) == 1
    finally:
        locked.chmod(stat.S_IRWXU)


def test_cache_folder_that_is_a_file_does_not_break_assignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder")
    monkeypatch.setenv("POPULATION_EXPOSURE_CACHE_DIR", str(blocker))
    path = write_population(tmp_path / "pop.tif")
    assert assign_population(footprint(), path)["population"].iloc[0] == 10.0


def test_file_with_a_sidecar_is_never_reused(tmp_path: Path, scans: list[int]) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    sidecar = path.with_suffix(".tif.aux.xml")
    sidecar.write_text(
        "<PAMDataset><PAMRasterBand band='1'><Description>x</Description>"
        "</PAMRasterBand></PAMDataset>",
        encoding="utf-8",
    )
    with rasterio.open(path) as dataset:
        assert len(dataset.files) == 2
    assign_population(footprint(), path)
    assign_population(footprint(), path)
    assert len(scans) == 3


def test_huge_number_in_a_record_is_ignored(tmp_path: Path, scans: list[int]) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    for record in (_cache.Cache.resolve().root / "validation").glob("*.json"):
        text = record.read_text(encoding="utf-8")
        data = json.loads(text)
        data["population_total"] = 10**400
        record.write_text(json.dumps(data), encoding="utf-8")
    ValidationCache.default().forget_memory()
    assert assign_population(footprint(), path)["population"].iloc[0] == 10.0
    assert len(scans) == 2


def test_virtual_raster_file_is_refused(tmp_path: Path, scans: list[int]) -> None:
    """A VRT file points at other files, so it cannot be vouched for. Only GeoTIFFs are accepted."""
    source = write_population(tmp_path / "pop.tif")
    virtual = tmp_path / "pop.vrt"
    virtual.write_text(
        f"""<VRTDataset rasterXSize="2" rasterYSize="2">
<SRS>EPSG:4326</SRS>
<GeoTransform>0, 1, 0, 2, 0, -1</GeoTransform>
<VRTRasterBand dataType="Float64" band="1">
<NoDataValue>-9999</NoDataValue>
<SimpleSource><SourceFilename relativeToVRT="1">{source.name}</SourceFilename>
<SourceBand>1</SourceBand></SimpleSource>
</VRTRasterBand></VRTDataset>""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a GeoTIFF"):
        assign_population(footprint(), virtual)
    assert not scans


def test_fingerprint_is_saved_and_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_population(tmp_path / "pop.tif")
    first = assign_population(footprint(), path)
    calls: list[int] = []

    def fail(_path):
        calls.append(1)
        raise AssertionError("fingerprint worked out again")

    monkeypatch.setattr("population_exposure.populations._deliveries.sha256_file", fail)
    second = assign_population(footprint(), path)
    assert not calls
    assert (
        second.attrs["population_source"]["local_sha256"]
        == first.attrs["population_source"]["local_sha256"]
        == sha256_file(path)
    )


def test_verified_receipt_total_skips_the_full_read(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    receipt = path.with_suffix(".tif.json")
    _cache.Receipt(path, receipt).write(
        info=populations.info("worldpop-global-1km:2020"),
        sha256=sha256_file(path),
        observed={"population_total": 10.0},
        processing_note="Test.",
    )
    result = assign_population(footprint(), path)
    assert result["population"].iloc[0] == 10.0
    assert not scans
    assert result.attrs["population_source"]["source_id"] == "worldpop-global-1km"


@pytest.mark.parametrize("adjacent_receipt", [False, True])
def test_external_mask_changes_input_identity_and_total(
    tmp_path: Path, scans: list[int], adjacent_receipt: bool
) -> None:
    """Record the mask used during each assignment, including via an open grid."""
    path = write_population(tmp_path / "pop.tif", [[27.0, 31.0], [0.0, 0.0]])
    digest = sha256_file(path)
    if adjacent_receipt:
        _cache.Receipt(path, path.with_suffix(".tif.json")).write(
            info=populations.info("worldpop-global-1km:2020"),
            sha256=digest,
            observed={"population_total": 58.0},
            processing_note="Test.",
        )
    assert assign_population(footprint(), path)["population"].iloc[0] == 58.0
    scans.clear()

    mask = path.with_suffix(".tif.msk")
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=False),
        rasterio.open(path, "r+") as raster,
    ):
        raster.write_mask(np.array([[255, 0], [0, 0]], dtype=np.uint8))
    first_mask = sha256_file(mask)
    first = assign_population(footprint(), path)

    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=False),
        rasterio.open(path, "r+") as raster,
    ):
        raster.write_mask(np.array([[0, 255], [0, 0]], dtype=np.uint8))
    second_mask = sha256_file(mask)
    with PopulationGrid(path) as grid:
        second = assign_population(footprint(), grid)
        repeated = assign_population(footprint(), grid)

    assert first_mask != second_mask
    assert sha256_file(path) == digest
    assert len(scans) == 2
    for result, total, mask_digest in (
        (first, 27.0, first_mask),
        (second, 31.0, second_mask),
        (repeated, 31.0, second_mask),
    ):
        metadata = result.attrs["population_source"]
        assert result["population"].iloc[0] == total
        assert metadata["observed"]["population_total"] == total
        assert metadata["local_sha256"] == digest
        assert metadata["companion_files"] == {mask.name: mask_digest}
        assert metadata["source_id"] == (
            "worldpop-global-1km" if adjacent_receipt else "custom"
        )


def test_receipt_that_no_longer_matches_the_file_is_not_trusted(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    receipt = path.with_suffix(".tif.json")
    _cache.Receipt(path, receipt).write(
        info=populations.info("worldpop-global-1km:2020"),
        sha256=sha256_file(path),
        observed={"population_total": 10.0},
        processing_note="Test.",
    )
    write_population(path, [[1.0, -2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="cannot be negative"):
        assign_population(footprint(), path)
    assert len(scans) == 1


def test_download_time_check_always_reads_every_cell(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    with rasterio.open(path) as dataset:
        assert RasterChecks(dataset).validate_population() == 10.0
    assert len(scans) == 2


@settings(max_examples=15, deadline=None)
@given(
    values=st.lists(
        st.floats(min_value=-5, max_value=1000, allow_nan=False),
        min_size=4,
        max_size=4,
    )
)
def test_saved_answer_always_matches_a_fresh_check(values: list[float]) -> None:
    """Whether a file is valid and its total never depend on the saved record."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        path = write_population(Path(folder) / "pop.tif", [values[:2], values[2:]])
        resolved = ResolvedPopulation(path, {})
        outcomes = []
        for _ in range(2):
            with rasterio.open(path) as dataset:
                try:
                    outcomes.append(
                        PopulationCheck().total(
                            dataset, resolved, FileKey.from_path(path)
                        )
                    )
                except ValueError as error:
                    outcomes.append(str(error))
        with rasterio.open(path) as dataset:
            try:
                fresh: float | str = RasterChecks(dataset).validate_population()
            except ValueError as error:
                fresh = str(error)
        assert outcomes == [fresh, fresh]


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f.update(population_total=float("nan")),
        lambda f: f.update(population_total=float("inf")),
        lambda f: f.update(population_total=-1.0),
        lambda f: f.update(population_total=True),
        lambda f: f.update(population_total="10"),
        lambda f: f.update(population_total=10**400),
        lambda f: f.update(sha256="not-a-fingerprint"),
        lambda f: f.update(sha256="A" * 64),
        lambda f: f.update(size_bytes="1"),
        lambda f: f.update(mtime_ns=True),
        lambda f: f.update(extra_field=1),
        lambda f: f.pop("path"),
        lambda f: f.pop("size_bytes"),
        lambda f: f.pop("mtime_ns"),
        lambda f: f.pop("ctime_ns"),
        lambda f: f.update(inode=f["inode"] + 1),
        lambda f: f.update(device=f["device"] + 1),
        lambda f: f.update(ctime_ns=f["ctime_ns"] + 1),
    ],
)
def test_bad_saved_record_is_ignored_and_the_file_is_read_again(
    tmp_path: Path, scans: list[int], change
) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    key = FileKey.from_path(path)
    assert key is not None
    record = _cache.Cache.resolve().root / "validation" / key.record_name
    fields = json.loads(record.read_text(encoding="utf-8"))
    fields["population_total"] = 999.0
    change(fields)
    record.write_text(json.dumps(fields), encoding="utf-8")
    ValidationCache.default().forget_memory()
    assert assign_population(footprint(), path)["population"].iloc[0] == 10.0
    assert len(scans) == 2


def test_a_bad_receipt_total_is_not_trusted() -> None:
    for bad in (float("nan"), float("inf"), -1.0, True, "10", 10**400):
        resolved = ResolvedPopulation(
            Path("a.tif"), {"observed": {"population_total": bad}}
        )
        assert resolved.receipt_total() is None
    good = ResolvedPopulation(Path("a.tif"), {"observed": {"population_total": 5}})
    assert good.receipt_total() == 5.0


def test_a_cache_with_its_own_folder_keeps_its_own_records(tmp_path: Path) -> None:
    key = FileKey("/a.tif", 1, 2)
    cache = ValidationCache(tmp_path / "records")
    cache.remember(key, population_total=3.0, sha256="b" * 64)
    other = ValidationCache(tmp_path / "records")
    assert other.lookup(key) == {"population_total": 3.0, "sha256": "b" * 64}
    assert ValidationCache(tmp_path / "elsewhere").lookup(key) == {}


def test_same_size_rewrite_with_the_old_modified_time_is_read_again(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    assign_population(footprint(), path)
    before = path.stat()
    write_population(path, [[1.0, 1.0], [1.0, 1.0]])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    result = assign_population(footprint(), path)
    assert result["population"].iloc[0] == 4.0
    assert len(scans) == 2


def test_file_replaced_after_it_was_identified_is_not_recorded(
    tmp_path: Path, scans: list[int]
) -> None:
    path = write_population(tmp_path / "pop.tif")
    resolved = ResolvedPopulation(path, {})
    seen = PopulationCheck.identify(resolved)
    write_population(path, [[1.0, 1.0], [1.0, 1.0]])
    bump_time(path)
    check = PopulationCheck()
    for _ in range(2):
        with rasterio.open(path) as dataset:
            assert check.total(dataset, resolved, seen) == 4.0
    assert len(scans) == 2
