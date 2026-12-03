"""Public population catalog API and assignment integration helpers."""

from __future__ import annotations

import os
import shutil
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

from filelock import FileLock, Timeout
from rasterio.io import DatasetReader

from population_exposure.populations._cache import (
    assignment_metadata,
    cache_entry,
    cache_root,
    offline_enabled,
    source_cache_directory,
    verified_receipt,
    write_receipt,
)
from population_exposure.populations._chambers import derive_chambers_year
from population_exposure.populations._http import download_file, sha256_file
from population_exposure.populations._raster import (
    observed_raster_facts,
    validate_catalog_raster,
)
from population_exposure.populations._selection import (
    looks_like_selection,
    parse_selection,
)
from population_exposure.populations._sources import SOURCES

if TYPE_CHECKING:
    from collections.abc import Mapping
    from os import PathLike

    from population_exposure.populations._models import SelectionInfo, SourceInfo
    from population_exposure.populations._sources import SourceSpec
    from population_exposure.raster import RasterSource

_EARTHDATA_TOKEN_ENV = "EARTHDATA_TOKEN"  # noqa: S105
_COPY_CHUNK_SIZE = 1024 * 1024
_MAX_REGISTERED_BYTES = 10_000_000_000
_MAX_EXTRACTED_BYTES = 10_000_000_000
_LOCK_TIMEOUT_SECONDS = 300
_CHAMBERS_FILENAME = "demographics_hybrid_1950_2020_15_min.nc"


@dataclass(frozen=True, slots=True)
class ResolvedPopulation:
    """A local or caller-owned raster plus source facts for result attrs."""

    source: RasterSource
    metadata: Mapping[str, object]


def list() -> tuple[SourceInfo, ...]:
    """Return the five built-in population sources in stable order."""
    return tuple(source.source_info() for source in SOURCES.values())


def info(selection: str) -> SelectionInfo:
    """Return license, citation, size, and acquisition facts without downloading."""
    source, year = parse_selection(selection)
    return source.selection_info(year)


def download(
    selection: str,
    *,
    cache_dir: str | PathLike[str] | None = None,
    refresh: bool = False,
    offline: bool | None = None,
    earthdata_token: str | None = None,
) -> Path:
    """Return a structurally checked cached raster for one catalog selection.

    Args:
        selection: Exact ``source:year`` choice, such as
            ``"worldpop-global-1km:2020"``.
        cache_dir: Folder to keep downloads in, or None to use the default
            cache location.
        refresh: Whether to replace an existing cached file.
        offline: True to forbid network use, False to allow it, or None to read
            the ``POPULATION_EXPOSURE_OFFLINE`` environment variable.
        earthdata_token: Earthdata token for sources that require one, or None
            to read the ``EARTHDATA_TOKEN`` environment variable.

    Returns:
        Path to the cached GeoTIFF.

    Raises:
        TypeError: If ``refresh`` is not a boolean.
        ValueError: If the selection is invalid, a manual source has not been
            registered, offline mode has no cached copy, another process holds
            the lock too long, or the download fails its checks.

    Examples:
        >>> download("worldpop-global-1km:2020")  # doctest: +SKIP
        PosixPath('.../worldpop-global-1km/.../2020/....tif')
    """
    if not isinstance(refresh, bool):
        raise TypeError("refresh must be a boolean.")
    source, year = parse_selection(selection)
    selected = source.selection_info(year)
    entry = cache_entry(cache_root(cache_dir), source, year)
    is_offline = offline_enabled(offline)

    cached = verified_receipt(entry.raster, entry.receipt, selection=selection)
    if cached is not None and not refresh:
        return entry.raster
    if is_offline and (source.delivery != "chambers" or refresh):
        raise ValueError(_offline_message(selected))

    entry.directory.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(entry.lock, timeout=_LOCK_TIMEOUT_SECONDS):
            cached = verified_receipt(
                entry.raster,
                entry.receipt,
                selection=selection,
            )
            if cached is not None and not refresh:
                return entry.raster
            if source.delivery == "manual":
                if cached is not None:
                    raise ValueError(
                        f"{selection!r} is manually registered and cannot be "
                        "refreshed automatically. Register a newly acquired ORNL "
                        "file to replace it; the structurally checked cached file "
                        "was retained."
                    )
                raise ValueError(_manual_message(selected))
            if refresh:
                _remove_if_file(entry.partial)
                _remove_if_file(entry.partial.with_suffix(".zip.partial"))
            if source.delivery == "chambers":
                return _download_chambers(
                    source,
                    selected,
                    entry.raster,
                    entry.receipt,
                    entry.partial,
                    root=cache_root(cache_dir),
                    refresh=refresh,
                    offline=is_offline,
                    earthdata_token=earthdata_token,
                )
            return _download_raster(
                source,
                selected,
                entry.raster,
                entry.receipt,
                entry.partial,
                earthdata_token=earthdata_token,
            )
    except Timeout as error:
        raise ValueError(
            f"Timed out waiting for another process to finish {selection!r}."
        ) from error


def register(
    selection: str,
    path: str | PathLike[str],
    *,
    cache_dir: str | PathLike[str] | None = None,
) -> Path:
    """Copy, validate, and receipt a caller-owned annual population GeoTIFF.

    Args:
        selection: Exact ``source:year`` choice the file belongs to.
        path: Path to the GeoTIFF you downloaded yourself.
        cache_dir: Folder to keep the registered copy in, or None to use the
            default cache location.

    Returns:
        Path to the registered copy in the cache.

    Raises:
        OSError: If copying the file fails. The partly copied file is removed
            first.
        ValueError: If the file is missing, too large, or fails the year, grid,
            or population checks, or if another process holds the lock too long.

    Examples:
        >>> register(
        ...     "landscan-global:2022", "landscan-global-2022.tif"
        ... )  # doctest: +SKIP
        PosixPath('.../2022/....tif')
    """
    source, year = parse_selection(selection)
    selected = source.selection_info(year)
    original = Path(path).expanduser()
    if not original.is_file():
        raise ValueError(
            f"Population file to register does not exist or is not a file: {original}."
        )
    entry = cache_entry(cache_root(cache_dir), source, year)
    entry.directory.mkdir(parents=True, exist_ok=True)

    try:
        with FileLock(entry.lock, timeout=_LOCK_TIMEOUT_SECONDS):
            validate_catalog_raster(
                original,
                source,
                year,
                require_year_marker=True,
            )
            same_file = _same_file(original, entry.raster)
            if not same_file:
                _remove_if_file(entry.partial)
                try:
                    sha256 = _copy_bounded(
                        original,
                        entry.partial,
                        max_bytes=_MAX_REGISTERED_BYTES,
                    )
                    observed = validate_catalog_raster(
                        entry.partial,
                        source,
                        year,
                        require_year_marker=False,
                    )
                except (OSError, ValueError):
                    _remove_if_file(entry.partial)
                    raise
                _install_with_receipt(
                    entry.partial,
                    entry.raster,
                    entry.receipt,
                    info=selected,
                    sha256=sha256,
                    observed=observed,
                    processing_note=(
                        "Copied from a caller-owned file after year, grid, and "
                        "population-count checks; source identity remains the "
                        "registrant's responsibility. The original file was not modified."
                    ),
                )
            else:
                observed = validate_catalog_raster(
                    entry.raster,
                    source,
                    year,
                    require_year_marker=True,
                )
                sha256 = sha256_file(entry.raster)
                write_receipt(
                    entry.raster,
                    entry.receipt,
                    info=selected,
                    sha256=sha256,
                    observed=observed,
                    processing_note=(
                        "Copied from a caller-owned file after year, grid, and "
                        "population-count checks; source identity remains the "
                        "registrant's responsibility. The original file was not modified."
                    ),
                )
            return entry.raster
    except Timeout as error:
        raise ValueError(
            f"Timed out waiting for another process to finish {selection!r}."
        ) from error


def resolve_for_assignment(population: RasterSource) -> ResolvedPopulation:
    """Resolve exact catalog strings while preserving paths and open readers.

    Args:
        population: A catalog selection string, a file path, or an open Rasterio
            reader.

    Returns:
        The raster to use plus any trusted catalog facts found in a receipt.

    Raises:
        TypeError: If ``population`` is not a path, string, or open reader.
        ValueError: If a path does not point to a file. Catalog selections are
            downloaded through ``download``, which raises it for bad
            selections or failed downloads.

    Examples:
        >>> resolve_for_assignment("population.tif")  # doctest: +SKIP
        ResolvedPopulation(source=PosixPath('population.tif'), metadata=mappingproxy({}))
    """
    if isinstance(population, DatasetReader):
        return ResolvedPopulation(population, MappingProxyType({}))
    if isinstance(population, os.PathLike):
        path = Path(population).expanduser()
        if not path.is_file():
            raise ValueError(
                f"population raster path does not exist or is not a file: {path}."
            )
        return ResolvedPopulation(path, _metadata_from_adjacent_receipt(path))
    if isinstance(population, str):
        path = Path(population).expanduser()
        if path.is_file():
            return ResolvedPopulation(path, _metadata_from_adjacent_receipt(path))
        if looks_like_selection(population):
            downloaded = download(population)
            return ResolvedPopulation(
                downloaded,
                _metadata_from_adjacent_receipt(downloaded),
            )
        raise ValueError(
            f"population raster path does not exist or is not a file: {path}."
        )
    raise TypeError("population must be a GeoTIFF path or open Rasterio DatasetReader.")


def metadata_for_reader(
    resolved: ResolvedPopulation,
    reader: DatasetReader,
    *,
    total: float,
) -> Mapping[str, object]:
    """Return catalog receipt facts or observed facts for a custom source.

    Args:
        resolved: Result of ``resolve_for_assignment``.
        reader: Open raster reader.
        total: Population total already measured from the raster.

    Returns:
        Receipt facts for catalog files, or facts observed from the raster for a
        caller-supplied file.

    Examples:
        >>> metadata_for_reader(resolved, reader, total=1000.0)  # doctest: +SKIP
        {'source_id': 'custom', ...}
    """
    if resolved.metadata:
        return dict(resolved.metadata)
    observed = observed_raster_facts(reader, total=total)
    metadata: dict[str, object] = {
        "source_id": "custom",
        "units": observed.get("units"),
        "population_meaning": "caller-supplied",
        "observed": observed,
        "processing_note": (
            "Caller-supplied population-count raster; no publisher license or "
            "citation was inferred."
        ),
    }
    path = _reader_local_path(resolved.source, reader)
    if path is not None:
        metadata["local_path"] = str(path.resolve())
        metadata["local_sha256"] = sha256_file(path)
    return metadata


def _download_raster(
    source: SourceSpec,
    selected: SelectionInfo,
    raster_path: Path,
    receipt_path: Path,
    partial_path: Path,
    *,
    earthdata_token: str | None,
) -> Path:
    """Download a direct GeoTIFF or one exact GeoTIFF from a publisher ZIP.

    Args:
        source: Catalog source being downloaded.
        selected: Facts about the chosen source and year.
        raster_path: Final location of the raster.
        receipt_path: Final location of the receipt.
        partial_path: Temporary location used while downloading.
        earthdata_token: Earthdata token, or None.

    Returns:
        Path to the installed raster.

    Raises:
        BadZipFile: If a publisher archive is not a readable ZIP file.
        OSError: If a file cannot be read or written.
        ValueError: If the downloaded raster fails its checks. Helpers also
            raise it for a failed download or a missing token.

    Examples:
        >>> _download_raster(
        ...     source, selected, raster, receipt, partial, earthdata_token=None
        ... )  # doctest: +SKIP
    """
    headers = _authentication_headers(source, earthdata_token)
    if source.delivery == "geotiff":
        result = download_file(
            selected.official_url,
            partial_path,
            headers=headers,
            max_bytes=source.max_download_bytes,
            exact_bytes=source.exact_download_bytes,
            publisher_checksum=source.publisher_checksum,
        )
        try:
            observed = validate_catalog_raster(
                partial_path,
                source,
                selected.year,
                require_year_marker=False,
            )
            sha256 = result.sha256
        except (OSError, ValueError):
            _remove_if_file(partial_path)
            raise
        processing = (
            "Downloaded anonymously from the official publisher route without "
            "transforming the GeoTIFF."
        )
    else:
        archive_path = partial_path.with_suffix(".zip.partial")
        download_file(
            selected.official_url,
            archive_path,
            headers=headers,
            max_bytes=source.max_download_bytes,
            exact_bytes=source.exact_download_bytes,
            publisher_checksum=source.publisher_checksum,
        )
        member = source.archive_member(selected.year)
        assert member is not None
        try:
            _extract_member(archive_path, partial_path, member)
            observed = validate_catalog_raster(
                partial_path,
                source,
                selected.year,
                require_year_marker=False,
            )
            sha256 = sha256_file(partial_path)
        except (BadZipFile, OSError, ValueError):
            _remove_if_file(partial_path)
            _remove_if_file(archive_path)
            raise
        _remove_if_file(archive_path)
        if source.acquisition == "earthdata":
            processing = (
                "Downloaded from the official Earthdata route with a transient "
                "user-owned token, then extracted the exact population-count "
                "GeoTIFF; the token was not stored."
            )
        else:
            processing = (
                "Downloaded the official publisher archive and extracted the exact "
                "population-count GeoTIFF without changing cell values."
            )

    _install_with_receipt(
        partial_path,
        raster_path,
        receipt_path,
        info=selected,
        sha256=sha256,
        observed=observed,
        processing_note=processing,
    )
    return raster_path


def _download_chambers(
    source: SourceSpec,
    selected: SelectionInfo,
    raster_path: Path,
    receipt_path: Path,
    partial_path: Path,
    *,
    root: Path,
    refresh: bool,
    offline: bool,
    earthdata_token: str | None,
) -> Path:
    """Reuse one verified multi-year source and derive one annual total.

    Args:
        source: Catalog source being derived.
        selected: Facts about the chosen source and year.
        raster_path: Final location of the annual raster.
        receipt_path: Final location of the receipt.
        partial_path: Temporary location used while deriving.
        root: Cache root folder.
        refresh: Whether to download the shared source again.
        offline: Whether network use is forbidden.
        earthdata_token: Earthdata token, or None.

    Returns:
        Path to the installed annual raster.

    Raises:
        OSError: If a file cannot be read or written. The unfinished file is
            removed first.
        ValueError: If offline mode has no cached source, another process holds
            the lock too long, or the derived raster fails its checks.

    Examples:
        >>> _download_chambers(
        ...     source,
        ...     selected,
        ...     raster,
        ...     receipt,
        ...     partial,
        ...     root=Path("cache"),
        ...     refresh=False,
        ...     offline=False,
        ...     earthdata_token=None,
        ... )  # doctest: +SKIP
    """
    shared = source_cache_directory(root, source) / "source"
    source_path = shared / _CHAMBERS_FILENAME
    source_receipt_path = source_path.with_suffix(f"{source_path.suffix}.json")
    source_partial = shared / f"{_CHAMBERS_FILENAME}.partial"
    source_lock = shared / ".lock"
    shared.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(source_lock, timeout=_LOCK_TIMEOUT_SECONDS):
            cached_source = verified_receipt(
                source_path,
                source_receipt_path,
                selection=None,
            )
            if refresh:
                _remove_if_file(source_partial)
                cached_source = None
            if cached_source is None:
                if offline:
                    raise ValueError(_offline_message(selected))
                result = download_file(
                    selected.official_url,
                    source_partial,
                    headers=_authentication_headers(source, earthdata_token),
                    max_bytes=source.max_download_bytes,
                    exact_bytes=source.exact_download_bytes,
                    publisher_checksum=source.publisher_checksum,
                )
                cached_source = _install_with_receipt(
                    source_partial,
                    source_path,
                    source_receipt_path,
                    info=selected,
                    sha256=result.sha256,
                    observed={
                        "format": "NetCDF-4",
                        "variable": "demographic_totals",
                        "year_coverage": "1950-2020",
                        "age_bands": 14,
                    },
                    processing_note=(
                        "Downloaded once from immutable Zenodo record 6011021 for "
                        "reuse across requested annual derivations."
                    ),
                )
    except Timeout as error:
        raise ValueError(
            "Timed out waiting for another process to finish the Chambers source."
        ) from error

    try:
        derive_chambers_year(source_path, partial_path, selected.year)
        observed = validate_catalog_raster(
            partial_path,
            source,
            selected.year,
            require_year_marker=True,
        )
        sha256 = sha256_file(partial_path)
    except (OSError, ValueError):
        _remove_if_file(partial_path)
        raise
    source_sha256 = cached_source.get("local_sha256")
    assert isinstance(source_sha256, str)
    _install_with_receipt(
        partial_path,
        raster_path,
        receipt_path,
        info=selected,
        sha256=sha256,
        observed=observed,
        source_file_sha256=source_sha256,
        processing_note=(
            "Derived from the one cached NetCDF-4 source by summing the selected "
            "year's 14 age bands in bounded windows."
        ),
    )
    return raster_path


def _install_with_receipt(
    staged_path: Path,
    final_path: Path,
    receipt_path: Path,
    *,
    info: SelectionInfo,
    sha256: str,
    observed: Mapping[str, object],
    processing_note: str,
    source_file_sha256: str | None = None,
) -> dict[str, object]:
    """Install new bytes and roll back if their receipt cannot be persisted.

    Args:
        staged_path: Checked file waiting to be installed.
        final_path: Where the file should end up.
        receipt_path: Where the receipt should end up.
        info: Facts about the chosen source and year.
        sha256: SHA-256 digest of the file.
        observed: Facts read directly from the raster.
        processing_note: Plain-language note on how the file was obtained.
        source_file_sha256: Digest of the larger source file the raster was
            derived from, if any.

    Returns:
        The receipt data that was written.

    Raises:
        OSError: If a file cannot be moved or the receipt cannot be written.
            Earlier files are put back first.

    Examples:
        >>> _install_with_receipt(
        ...     partial,
        ...     final,
        ...     receipt,
        ...     info=selected,
        ...     sha256="0" * 64,
        ...     observed={},
        ...     processing_note="Example.",
        ... )  # doctest: +SKIP
    """
    file_backup = final_path.with_name(f"{final_path.name}.backup")
    receipt_backup = receipt_path.with_name(f"{receipt_path.name}.backup")
    _remove_if_file(file_backup)
    _remove_if_file(receipt_backup)
    file_was_backed_up = False
    receipt_was_backed_up = False
    try:
        if final_path.is_file():
            final_path.replace(file_backup)
            file_was_backed_up = True
        if receipt_path.is_file():
            receipt_path.replace(receipt_backup)
            receipt_was_backed_up = True
        staged_path.replace(final_path)
        receipt = write_receipt(
            final_path,
            receipt_path,
            info=info,
            sha256=sha256,
            observed=observed,
            processing_note=processing_note,
            source_file_sha256=source_file_sha256,
        )
    except OSError:
        _remove_if_file(final_path)
        _remove_if_file(receipt_path)
        _remove_if_file(receipt_path.with_suffix(f"{receipt_path.suffix}.partial"))
        if file_was_backed_up:
            file_backup.replace(final_path)
        if receipt_was_backed_up:
            receipt_backup.replace(receipt_path)
        raise
    _remove_if_file(file_backup)
    _remove_if_file(receipt_backup)
    return receipt


def _authentication_headers(
    source: SourceSpec,
    earthdata_token: str | None,
) -> dict[str, str] | None:
    """Return a transient authorization header only for the Earthdata source.

    Args:
        source: Catalog source being downloaded.
        earthdata_token: Token passed by the caller, or None to read the
            ``EARTHDATA_TOKEN`` environment variable.

    Returns:
        A header dictionary for Earthdata sources, otherwise None.

    Raises:
        ValueError: If the source needs a token and none was supplied.

    Examples:
        >>> _authentication_headers(source, "abc")  # doctest: +SKIP
        {'Authorization': 'Bearer abc'}
    """
    if source.acquisition != "earthdata":
        return None
    token = (
        earthdata_token
        if earthdata_token is not None
        else os.environ.get(_EARTHDATA_TOKEN_ENV)
    )
    if token is None or not token.strip():
        raise ValueError(
            "GPWv4 requires your Earthdata token. Pass earthdata_token=... or set "
            "EARTHDATA_TOKEN, or download the official 30 arc-second population "
            "count GeoTIFF and call populations.register(). The token is used only "
            "for the request and is never stored or logged."
        )
    token = token.strip()
    authorization = "Bearer " + token
    return {"Authorization": authorization}


def _extract_member(archive_path: Path, output_path: Path, expected: str) -> None:
    """Copy one exact archive member without extracting arbitrary paths.

    Args:
        archive_path: ZIP archive to read.
        output_path: Where to write the member's bytes.
        expected: File name the one matching member must have.

    Raises:
        ValueError: If the archive does not hold exactly one matching file, or
            the file is larger than the safety limit.

    Examples:
        >>> _extract_member(
        ...     Path("a.zip"), Path("a.tif"), "population.tif"
        ... )  # doctest: +SKIP
    """
    with ZipFile(archive_path) as archive:
        matches = [
            member
            for member in archive.infolist()
            if not member.is_dir() and Path(member.filename).name == expected
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Official archive must contain exactly one {expected!r} GeoTIFF."
            )
        member = matches[0]
        if member.file_size > _MAX_EXTRACTED_BYTES:
            raise ValueError("Archived GeoTIFF exceeds the extraction safety limit.")
        with archive.open(member) as source, output_path.open("wb") as output:
            while chunk := source.read(_COPY_CHUNK_SIZE):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())


def _copy_bounded(source: Path, destination: Path, *, max_bytes: int) -> str:
    """Copy a local file without mutating it and enforce a size limit.

    Args:
        source: File to copy.
        destination: Where to write the copy.
        max_bytes: Largest allowed file size, in bytes.

    Returns:
        SHA-256 digest of the copied file.

    Raises:
        ValueError: If the file is larger than ``max_bytes``.

    Examples:
        >>> _copy_bounded(Path("a.tif"), Path("b.tif"), max_bytes=100)  # doctest: +SKIP
        '...'
    """
    if source.stat().st_size > max_bytes:
        raise ValueError(
            f"Population file exceeds the {max_bytes}-byte registration safety limit."
        )
    with source.open("rb") as input_file, destination.open("wb") as output_file:
        shutil.copyfileobj(input_file, output_file, length=_COPY_CHUNK_SIZE)
        output_file.flush()
        os.fsync(output_file.fileno())
    return sha256_file(destination)


def _metadata_from_adjacent_receipt(path: Path) -> Mapping[str, object]:
    """Load trusted catalog attrs only from a valid adjacent receipt.

    Args:
        path: Path to a local raster whose receipt sits beside it.

    Returns:
        Read-only catalog facts from the receipt, or an empty mapping if there
        is no valid receipt.

    Examples:
        >>> dict(_metadata_from_adjacent_receipt(Path("missing.tif")))
        {}
    """
    receipt_path = path.with_suffix(f"{path.suffix}.json")
    receipt = verified_receipt(path, receipt_path, selection=None)
    if receipt is None:
        return MappingProxyType({})
    return MappingProxyType(assignment_metadata(receipt))


def _reader_local_path(
    source: RasterSource,
    reader: DatasetReader,
) -> Path | None:
    """Return a real local path when one can be observed."""
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
    else:
        path = Path(reader.name)
    return path if path.is_file() else None


def _same_file(left: Path, right: Path) -> bool:
    """Return whether two existing paths name the same file."""
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def _remove_if_file(path: Path) -> None:
    """Remove one known cache file when present."""
    with suppress(FileNotFoundError):
        path.unlink()


def _offline_message(selected: SelectionInfo) -> str:
    """Return an actionable no-network cache miss."""
    return (
        f"Offline mode made no network request, but {selected.selection!r} has no "
        "structurally checked cached or registered raster. Run "
        "populations.download() online or populations.register() first."
    )


def _manual_message(selected: SelectionInfo) -> str:
    """Return the official LandScan manual acquisition instructions."""
    return (
        f"{selected.selection!r} requires manual acquisition from the official ORNL "
        f"LandScan portal at {selected.landing_page}. Complete ORNL registration and "
        "license acceptance, extract the selected year's GeoTIFF, then call "
        f"populations.register({selected.selection!r}, path). The package does not "
        "automate the form or use mirrors."
    )
