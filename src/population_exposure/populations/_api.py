"""The public population catalog: list, describe, download and register sources.

It also has helpers that let ``assign_population`` accept a catalog choice such
as ``"worldpop-global-1km:2020"``.
"""

from __future__ import annotations

import os
import shutil
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from filelock import FileLock, Timeout
from rasterio.io import DatasetReader

from population_exposure._validation_cache import ValidationCache, ValidationRecord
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
from population_exposure.populations._http import (
    DownloadError,
    download_file,
    sha256_file,
)
from population_exposure.populations._landscan import (
    DEFAULT_EMAIL,
    LandScanForm,
    LandScanPrimaryUse,
    LandScanSector,
)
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
    from collections.abc import Callable, Mapping
    from os import PathLike

    from population_exposure.grid import PopulationSource
    from population_exposure.populations._models import SelectionInfo, SourceInfo
    from population_exposure.populations._sources import SourceSpec
    from population_exposure.raster import RasterSource

_EARTHDATA_TOKEN_ENV = "EARTHDATA_TOKEN"  # noqa: S105
_COPY_CHUNK_SIZE = 1024 * 1024
_MAX_REGISTERED_BYTES = 10_000_000_000
_MAX_EXTRACTED_BYTES = 10_000_000_000
_LOCK_TIMEOUT_SECONDS = 300
_MAX_RETRIES = 10
_FIRST_WAIT_SECONDS = 2.0
_LONGEST_WAIT_SECONDS = 60.0
# A server that asks for a longer wait than this is treated as unavailable.
_LONGEST_RETRY_AFTER_SECONDS = 300.0
_sleep = time.sleep
_T = TypeVar("_T")
_CHAMBERS_FILENAME = "demographics_hybrid_1950_2020_15_min.nc"


@dataclass(frozen=True, slots=True)
class ResolvedPopulation:
    """A population raster, plus facts about where it came from.

    Attributes:
        source: A local file path or an open raster reader.
        metadata: Facts about the source, to be saved in the ``attrs`` of the
            result. Empty for a file the user supplied.
        known_total: The population total of a ``PopulationGrid``, which was
            checked when the grid was made. None for everything else.
    """

    source: RasterSource
    metadata: Mapping[str, object]
    known_total: float | None = None

    def receipt_total(self) -> float | None:
        """Return the population total saved in a verified receipt, if any.

        Only a catalog file that was found with a receipt that still matches
        it has one. Open readers and files the user supplied do not.

        Returns:
            The total the receipt recorded when the file was checked, or None
            if there is no receipt or its total is missing or not usable.

        Examples:
            >>> ResolvedPopulation(Path("a.tif"), {}).receipt_total() is None
            True
        """
        if isinstance(self.source, DatasetReader) or not self.metadata:
            return None
        observed = self.metadata.get("observed")
        if not isinstance(observed, dict):
            return None
        return ValidationRecord.clean_total(observed.get("population_total"))


def list() -> tuple[SourceInfo, ...]:
    """Return the five built-in population sources, always in the same order.

    Returns:
        A tuple with one ``SourceInfo`` record for each source.

    Examples:
        >>> len(list())
        5
    """
    return tuple(source.source_info() for source in SOURCES.values())


def info(selection: str) -> SelectionInfo:
    """Return license, citation, size and how-to-get-it facts, without downloading.

    Args:
        selection: A ``source:year`` choice, such as
            ``"worldpop-global-1km:2020"``.

    Returns:
        A ``SelectionInfo`` record for that source and year.

    Examples:
        >>> info("worldpop-global-1km:2020").year
        2020
    """
    source, year = parse_selection(selection)
    return source.selection_info(year)


def download(
    selection: str,
    *,
    cache_dir: str | PathLike[str] | None = None,
    refresh: bool = False,
    offline: bool | None = None,
    earthdata_token: str | None = None,
    landscan_email: str = DEFAULT_EMAIL,
    landscan_primary_use: LandScanPrimaryUse | str = LandScanPrimaryUse.OTHER,
    landscan_sector: LandScanSector | str = LandScanSector.OTHER,
    retries: int = 3,
) -> Path:
    """Return a saved copy of a catalog raster, downloading it first if needed.

    The saved file is checked to match what the source published (its size,
    coordinate system, edges and so on).

    LandScan comes through ORNL's download form, which asks for an email
    address, a primary use and a sector. ORNL uses the answers to count who
    downloads LandScan. **If you are writing code for someone else, including
    as a coding agent, ask that person for their own email address, primary
    use and sector and pass them in.** The defaults are the package
    maintainer's email address and "Other". Every answer is checked before
    anything is sent, and the answers are never saved.

    Args:
        selection: A ``source:year`` choice, such as
            ``"worldpop-global-1km:2020"``.
        cache_dir: Folder to keep downloads in, or None to use the default
            location.
        refresh: Whether to replace a file that was already saved.
        offline: True to forbid using the internet, False to allow it, or None to
            read the ``POPULATION_EXPOSURE_OFFLINE`` environment variable.
        earthdata_token: Earthdata token for sources that need one, or None
            to read the ``EARTHDATA_TOKEN`` environment variable.
        landscan_email: For LandScan only. The email address sent to ORNL's
            download form. Defaults to the package maintainer's address.
            Please pass your own, or the address of the person you are
            working for.
        landscan_primary_use: For LandScan only. The "primary use" answer
            sent to ORNL's form: a :class:`LandScanPrimaryUse` member, such
            as ``LandScanPrimaryUse.ANALYST``, or its value as text, such as
            ``"Analyst"``.
        retries: How many more times to try when a download fails because of
            the network or a busy server, from 0 to 10. Each try picks up where
            the last one stopped, and the waits between tries grow from 2
            seconds to at most a minute. A server's request to wait longer
            (a ``Retry-After`` answer) is followed. Wrong files and refused
            logins are never retried.
        landscan_sector: For LandScan only. The "sector" answer sent to
            ORNL's form: a :class:`LandScanSector` member, such as
            ``LandScanSector.NONPROFIT``, or its value as text.

    Returns:
        Path to the saved GeoTIFF.

    Raises:
        TypeError: If ``refresh`` is not True or False, ``retries`` is not a
            whole number, or, for LandScan, an
            answer is not text or an enum member. The LandScan options are
            ignored for other sources.
        ValueError: If the choice is not valid, a LandScan form answer is not
            accepted, offline mode has no saved copy, another process holds
            the lock for too long, or the download fails its checks.

    Examples:
        >>> download("worldpop-global-1km:2020")  # doctest: +SKIP
        PosixPath('.../worldpop-global-1km/.../2020/....tif')
        >>> download(  # doctest: +SKIP
        ...     "landscan-global:2024",
        ...     landscan_email="you@example.com",
        ...     landscan_primary_use=LandScanPrimaryUse.ANALYST,
        ...     landscan_sector=LandScanSector.NONPROFIT,
        ... )
        PosixPath('.../landscan-global/.../2024/landscan-global-2024.tif')
    """
    if not isinstance(refresh, bool):
        raise TypeError("refresh must be True or False.")
    if isinstance(retries, bool) or not isinstance(retries, int):
        raise TypeError("retries must be a whole number, such as 3.")
    if not 0 <= retries <= _MAX_RETRIES:
        raise ValueError(f"retries must be from 0 to {_MAX_RETRIES}; got {retries}.")
    source, year = parse_selection(selection)
    selected = source.selection_info(year)
    # The LandScan answers are checked only for LandScan, so they never block
    # another source. They are checked before the cache, so a mistake shows up
    # on the first call rather than only when a new download is needed.
    landscan_form = (
        LandScanForm.from_options(
            email=landscan_email,
            primary_use=landscan_primary_use,
            sector=landscan_sector,
        )
        if source.delivery == "landscan"
        else None
    )
    entry = cache_entry(cache_root(cache_dir), source, year)
    is_offline = offline_enabled(offline)

    cached = verified_receipt(entry.raster, entry.receipt, selection=selection)
    if cached is not None and not refresh:
        _require_cached_fingerprint(source, selected, cached)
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
                _require_cached_fingerprint(source, selected, cached)
                return entry.raster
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
                    retries=retries,
                )
            return _download_raster(
                source,
                selected,
                entry.raster,
                entry.receipt,
                entry.partial,
                earthdata_token=earthdata_token,
                landscan_form=landscan_form,
                retries=retries,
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
    """Copy a population GeoTIFF that you downloaded yourself into the cache.

    The file is checked, and a receipt (a saved record of where it came from)
    is written beside it.

    Args:
        selection: The ``source:year`` choice the file belongs to.
        path: Path to the GeoTIFF you downloaded yourself.
        cache_dir: Folder to keep the registered copy in, or None to use the
            default location.

    Returns:
        Path to the registered copy.

    Raises:
        OSError: If copying the file fails. The partly copied file is removed
            first.
        ValueError: If the file is missing, too large, or fails the year, grid or
            population checks, or if another process holds the lock for too
            long.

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
            f"The population file to register does not exist or is not a file: {original}."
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
                    _require_known_checksum(source, selected, sha256)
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
                    processing_note=_registration_note(source, year),
                )
            else:
                observed = validate_catalog_raster(
                    entry.raster,
                    source,
                    year,
                    require_year_marker=True,
                )
                sha256 = sha256_file(entry.raster)
                _require_known_checksum(source, selected, sha256)
                write_receipt(
                    entry.raster,
                    entry.receipt,
                    info=selected,
                    sha256=sha256,
                    observed=observed,
                    processing_note=_registration_note(source, year),
                )
            return entry.raster
    except Timeout as error:
        raise ValueError(
            f"Timed out waiting for another process to finish {selection!r}."
        ) from error


def resolve_for_assignment(population: PopulationSource) -> ResolvedPopulation:
    """Turn a catalog choice into a file, and pass paths and open readers through.

    Args:
        population: A catalog choice, a file path, an open Rasterio reader, or
            a ``PopulationGrid``.

    Returns:
        The raster to use, plus any catalog facts found in a trusted receipt.

    Raises:
        TypeError: If ``population`` is not a path, text, or open reader.
        ValueError: If a path does not point to a file. Catalog choices are
            downloaded with ``download``, which raises it for a bad choice or
            a failed download.

    Examples:
        >>> resolve_for_assignment("population.tif")  # doctest: +SKIP
        ResolvedPopulation(source=PosixPath('population.tif'), metadata=mappingproxy({}))
    """
    # Imported here because the grid module imports this one.
    from population_exposure.grid import PopulationGrid

    if isinstance(population, PopulationGrid):
        return population.resolved
    if isinstance(population, DatasetReader):
        return ResolvedPopulation(population, MappingProxyType({}))
    if isinstance(population, os.PathLike):
        path = Path(population).expanduser()
        if not path.is_file():
            raise ValueError(
                f"The population raster path does not exist or is not a file: {path}."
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
            f"The population raster path does not exist or is not a file: {path}."
        )
    raise TypeError(
        "population must be a GeoTIFF path, a catalog choice, or an open Rasterio "
        "DatasetReader."
    )


def metadata_for_reader(
    resolved: ResolvedPopulation,
    reader: DatasetReader,
    *,
    total: float,
) -> Mapping[str, object]:
    """Return facts about the population source, for the result.

    For a catalog file, the facts come from its receipt. For a file the user
    supplied, they are read from the raster.

    Args:
        resolved: The result of ``resolve_for_assignment``.
        reader: The open raster reader.
        total: The population total, already measured from the raster.

    Returns:
        Receipt facts for catalog files, or facts read from the raster for a
        file the user supplied.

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
            "Population-count raster supplied by the user. No publisher license or "
            "citation was guessed."
        ),
    }
    path = _reader_local_path(resolved.source, reader)
    if path is not None:
        metadata["local_path"] = str(path.resolve())
        metadata["local_sha256"] = (
            sha256_file(path)
            if isinstance(resolved.source, DatasetReader)
            else ValidationCache.default().sha256_for(path)
        )
    return metadata


def _download_raster(
    source: SourceSpec,
    selected: SelectionInfo,
    raster_path: Path,
    receipt_path: Path,
    partial_path: Path,
    *,
    earthdata_token: str | None,
    landscan_form: LandScanForm | None = None,
    retries: int = 0,
) -> Path:
    """Download a GeoTIFF, or the one GeoTIFF inside a publisher ZIP file.

    For LandScan, ORNL's download form is filled in first to get a short-lived
    link to the year's ZIP file.

    Args:
        source: The catalog source being downloaded.
        selected: Facts about the chosen source and year.
        raster_path: Where the raster is finally saved.
        receipt_path: Where the receipt is finally saved.
        partial_path: A temporary place used while downloading.
        earthdata_token: Earthdata token, or None.
        landscan_form: The answers to send to ORNL's LandScan form, or None
            to use the defaults.
        retries: How many more times to try after a network failure.

    Returns:
        Path to the saved raster.

    Raises:
        BadZipFile: If a publisher ZIP file cannot be read.
        OSError: If a file cannot be read or written.
        ValueError: If the downloaded raster fails its checks. Helper functions also
            raise it for a failed download or a missing token.

    Examples:
        >>> _download_raster(
        ...     source, selected, raster, receipt, partial, earthdata_token=None
        ... )  # doctest: +SKIP
    """
    headers = _authentication_headers(source, earthdata_token)
    if source.delivery == "geotiff":
        result = _with_retries(
            lambda: download_file(
                selected.official_url,
                partial_path,
                headers=headers,
                max_bytes=source.max_download_bytes,
                exact_bytes=source.exact_download_bytes,
                publisher_checksum=source.publisher_checksum,
            ),
            selected,
            retries=retries,
        )
        try:
            observed = validate_catalog_raster(
                partial_path,
                source,
                selected.year,
                require_year_marker=False,
            )
            sha256 = result.sha256
            _require_known_checksum(source, selected, sha256)
        except (OSError, ValueError):
            _remove_if_file(partial_path)
            raise
        processing = (
            "Downloaded anonymously from the official publisher route without "
            "transforming the GeoTIFF."
        )
    else:
        archive_path = partial_path.with_suffix(".zip.partial")
        url = selected.official_url
        if source.delivery == "landscan":
            # ORNL's links expire, so a partial file from an older link
            # cannot be resumed.
            _remove_if_file(archive_path)
            form = landscan_form or LandScanForm()
            url = _with_retries(
                lambda: form.request_link(selected.year),
                selected,
                retries=retries,
            )
        _with_retries(
            lambda: download_file(
                url,
                archive_path,
                headers=headers,
                max_bytes=source.max_download_bytes,
                exact_bytes=source.exact_download_bytes,
                publisher_checksum=source.publisher_checksum,
            ),
            selected,
            retries=retries,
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
            _require_known_checksum(source, selected, sha256)
        except (BadZipFile, OSError, ValueError):
            _remove_if_file(partial_path)
            _remove_if_file(archive_path)
            raise
        _remove_if_file(archive_path)
        if source.delivery == "landscan":
            processing = (
                "Filled in ORNL's LandScan download form, downloaded the official "
                "archive from the link it returned and extracted the exact "
                "population-count GeoTIFF without changing cell values."
            )
        elif source.acquisition == "earthdata":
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
    retries: int = 0,
) -> Path:
    """Make a one-year raster from the shared multi-year Chambers file.

    The big shared file is downloaded once and reused. Each year is worked out
    from it by adding up its age bands.

    Args:
        source: The catalog source being worked out.
        selected: Facts about the chosen source and year.
        raster_path: Where the one-year raster is finally saved.
        receipt_path: Where the receipt is finally saved.
        partial_path: A temporary place used while working it out.
        root: The top folder of the cache.
        refresh: Whether to download the shared file again.
        offline: Whether using the internet is forbidden.
        earthdata_token: Earthdata token, or None.
        retries: How many more times to try after a network failure.

    Returns:
        Path to the saved one-year raster.

    Raises:
        OSError: If a file cannot be read or written. The unfinished file is
            removed first.
        ValueError: If offline mode has no saved copy of the shared file, another
            process holds the lock for too long, or the new raster fails its
            checks.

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
                headers = _authentication_headers(source, earthdata_token)
                result = _with_retries(
                    lambda: download_file(
                        selected.official_url,
                        source_partial,
                        headers=headers,
                        max_bytes=source.max_download_bytes,
                        exact_bytes=source.exact_download_bytes,
                        publisher_checksum=source.publisher_checksum,
                    ),
                    selected,
                    retries=retries,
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
                        "Downloaded once from Zenodo record 6011021, which never changes, "
                        "so it can be reused for every requested year."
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
            "Worked out from the one saved NetCDF-4 source by adding up the "
            "selected year's 14 age bands, one block of cells at a time."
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
    """Move a new file into place with its receipt, and undo it if that fails.

    Args:
        staged_path: The checked file that is waiting to be moved into place.
        final_path: Where the file should end up.
        receipt_path: Where the receipt should end up.
        info: Facts about the chosen source and year.
        sha256: The SHA-256 fingerprint of the file.
        observed: Facts read directly from the raster.
        processing_note: A note on how the file was obtained.
        source_file_sha256: The SHA-256 fingerprint of the larger source file the
            raster was worked out from, if any.

    Returns:
        The receipt data that was written.

    Raises:
        OSError: If a file cannot be moved or the receipt cannot be written.
            The earlier files are put back first.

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
    """Return a sign-in header for the Earthdata source, and None for others.

    The header is used for one request only.

    Args:
        source: Catalog source being downloaded.
        earthdata_token: The token passed by the caller, or None to read the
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
            "EARTHDATA_TOKEN. Or download the official 30 arc-second population "
            "count GeoTIFF and call populations.register(). The token is used only "
            "for the download request. It is never saved or logged."
        )
    token = token.strip()
    authorization = "Bearer " + token
    return {"Authorization": authorization}


def _extract_member(archive_path: Path, output_path: Path, expected: str) -> None:
    """Copy one named file out of a ZIP file, and nothing else.

    Only the one file is written, and only to the path given. Other paths
    inside the ZIP file are never written to disk.

    Args:
        archive_path: The ZIP file to read.
        output_path: Where to write the file.
        expected: The file name that exactly one file in the ZIP must have.

    Raises:
        ValueError: If the ZIP file does not hold exactly one matching file, or the
            file is larger than the safety limit.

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
                f"The official archive must contain exactly one {expected!r} GeoTIFF."
            )
        member = matches[0]
        if member.file_size > _MAX_EXTRACTED_BYTES:
            raise ValueError(
                "The GeoTIFF inside the archive is larger than the extraction safety limit."
            )
        with archive.open(member) as source, output_path.open("wb") as output:
            while chunk := source.read(_COPY_CHUNK_SIZE):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())


def _copy_bounded(source: Path, destination: Path, *, max_bytes: int) -> str:
    """Copy a local file without changing the original, and enforce a size limit.

    Args:
        source: File to copy.
        destination: Where to write the copy.
        max_bytes: The largest file size allowed, in bytes.

    Returns:
        The SHA-256 fingerprint of the copied file.

    Raises:
        ValueError: If the file is larger than ``max_bytes``.

    Examples:
        >>> _copy_bounded(Path("a.tif"), Path("b.tif"), max_bytes=100)  # doctest: +SKIP
        '...'
    """
    if source.stat().st_size > max_bytes:
        raise ValueError(
            f"The population file is larger than the registration safety limit of {max_bytes} bytes."
        )
    with source.open("rb") as input_file, destination.open("wb") as output_file:
        shutil.copyfileobj(input_file, output_file, length=_COPY_CHUNK_SIZE)
        output_file.flush()
        os.fsync(output_file.fileno())
    return sha256_file(destination)


def _metadata_from_adjacent_receipt(path: Path) -> Mapping[str, object]:
    """Load catalog facts, but only from a valid receipt saved beside the file.

    Args:
        path: Path to a local raster. Its receipt sits beside it.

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
    """Return the local file path of a raster, if it has one.

    Args:
        source: The path or open reader that was passed in.
        reader: The open raster reader.

    Returns:
        The path if it points to a real file, otherwise None.

    Examples:
        >>> _reader_local_path("missing.tif", reader)  # doctest: +SKIP
    """
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
    else:
        path = Path(reader.name)
    return path if path.is_file() else None


def _same_file(left: Path, right: Path) -> bool:
    """Return True if two paths point to the same file.

    Args:
        left: The first path.
        right: The second path.

    Returns:
        True if both paths are the same file. False if they differ or if the
        second file is missing.

    Examples:
        >>> _same_file(Path(__file__), Path(__file__))
        True
    """
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def _remove_if_file(path: Path) -> None:
    """Delete a cache file if it exists.

    Args:
        path: The file to delete.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     _remove_if_file(Path(folder) / "missing-file.tmp")
    """
    with suppress(FileNotFoundError):
        path.unlink()


def _offline_message(selected: SelectionInfo) -> str:
    """Return the error text for a choice that is not saved and cannot be downloaded offline.

    Args:
        selected: Facts about the chosen source and year.

    Returns:
        The error message.

    Examples:
        >>> _offline_message(info("worldpop-global-1km:2020")).startswith(
        ...     "Offline mode"
        ... )
        True
    """
    return (
        f"Offline mode made no internet request, but {selected.selection!r} has no "
        "saved or registered raster that passed the checks. Run "
        "populations.download() while online, or run populations.register() first."
    )


def _require_known_checksum(
    source: SourceSpec,
    selected: SelectionInfo,
    sha256: str,
) -> None:
    """Stop if a file's fingerprint differs from the one known for its year.

    Years with no known fingerprint pass. They are still checked for their
    grid and counts.

    Args:
        source: The catalog source.
        selected: Facts about the chosen source and year.
        sha256: The file's SHA-256 fingerprint.

    Raises:
        ValueError: If a fingerprint is known for the year and does not match.

    Examples:
        >>> _require_known_checksum(
        ...     SOURCES["chambers-hybrid"], info("chambers-hybrid:2020"), "0" * 64
        ... )
    """
    known = source.known_sha256_for(selected.year)
    if known is None or known == sha256:
        return
    raise ValueError(
        f"The file for {selected.selection!r} is not the one the package knows "
        f"the publisher released. Its SHA-256 fingerprint is {sha256}, but the "
        f"known fingerprint is {known}. The file was not saved. It may be damaged "
        "or come from somewhere other than the publisher, or the publisher may "
        "have replaced the file. Download it again, or check "
        f"{selected.landing_page} and report a changed file at "
        "https://github.com/palewire/population-exposure/issues."
    )


def _registration_note(source: SourceSpec, year: int) -> str:
    """Describe a registered file for its receipt.

    Args:
        source: The catalog source.
        year: The year registered.

    Returns:
        The receipt's processing note.

    Examples:
        >>> "known fingerprint" in _registration_note(SOURCES["landscan-global"], 2024)
        True
    """
    if source.known_sha256_for(year) is not None:
        return (
            "Copied from a caller-owned file after year, grid, and population-count "
            "checks; its SHA-256 matches the known fingerprint of the publisher's "
            "file. The original file was not modified."
        )
    return (
        "Copied from a caller-owned file after year, grid, and population-count "
        "checks; source identity remains the registrant's responsibility. The "
        "original file was not modified."
    )


def _with_retries(
    attempt: Callable[[], _T],
    selected: SelectionInfo,
    *,
    retries: int,
) -> _T:
    """Run one network step, trying again after failures that may clear up.

    Args:
        attempt: The step to run, such as one call to ``download_file``.
        selected: Facts about the chosen source and year, for the message.
        retries: How many more times to try after the first failure.

    Returns:
        What the step returned.

    Raises:
        ValueError: If the step still fails after every try, or fails in a
            way that trying again would not fix. The message says what to do
            next.

    Examples:
        >>> _with_retries(lambda: 1, info("gpwv4-r11-count:2020"), retries=0)
        1
    """
    tries = 0
    while True:
        tries += 1
        try:
            return attempt()
        except DownloadError as error:
            wait = _wait_before_retry(error, tries)
            if not error.retryable or tries > retries or wait is None:
                message = _download_failure_message(selected, error, tries)
                raise ValueError(message) from error
            _sleep(wait)


def _wait_before_retry(error: DownloadError, tries: int) -> float | None:
    """Return how long to wait before the next try.

    Args:
        error: The failure from the last try.
        tries: How many tries have run so far.

    Returns:
        Seconds to wait, or None if the server asked for a wait too long to
        sit through.

    Examples:
        >>> _wait_before_retry(DownloadError("https://a.test/f", "reset"), 1)
        2.0
        >>> _wait_before_retry(DownloadError("https://a.test/f", "reset"), 9)
        60.0
    """
    if error.retry_after is not None:
        if error.retry_after > _LONGEST_RETRY_AFTER_SECONDS:
            return None
        return error.retry_after
    return min(_LONGEST_WAIT_SECONDS, _FIRST_WAIT_SECONDS * 2 ** (tries - 1))


def _download_failure_message(
    selected: SelectionInfo,
    error: DownloadError,
    tries: int,
) -> str:
    """Explain a failed download and what to try next.

    Args:
        selected: Facts about the chosen source and year.
        error: The last failure.
        tries: How many tries ran.

    Returns:
        The error message.

    Examples:
        >>> error = DownloadError(
        ...     "https://data.example.org/a.tif", "the connection was reset"
        ... )
        >>> message = _download_failure_message(
        ...     info("ghsl-r2023a-mollweide-1km:2020"), error, 4
        ... )
        >>> "after 4 tries" in message and "populations.register(" in message
        True
    """
    host = urlsplit(error.url).netloc or error.url
    attempts = "1 try" if tries == 1 else f"{tries} tries"
    lines = [
        f"Could not download {selected.selection!r} from {host} after {attempts}: "
        f"{error.reason}.",
        "What to try:",
    ]
    if error.status in {401, 403} and selected.source_id == "gpwv4-r11-count":
        lines.append(
            "- Check your Earthdata token. Tokens expire after about 60 days; make "
            "a new one at https://urs.earthdata.nasa.gov."
        )
    if (
        error.retry_after is not None
        and error.retry_after > _LONGEST_RETRY_AFTER_SECONDS
    ):
        minutes = round(error.retry_after / 60)
        lines.append(
            f"- The server asked to wait about {minutes} minutes. Try again then."
        )
    elif error.retryable and selected.source_id == "landscan-global":
        # ORNL's links expire, so a new run asks for a new link and starts over.
        lines.append(
            "- Run the same command again later. LandScan's download links "
            "expire, so a new run starts the file over. Pass retries= to try "
            "more times within one run."
        )
    elif error.retryable:
        lines.append(
            "- Run the same command again later. Anything already downloaded was "
            "kept, so the download picks up where it stopped. Pass retries= to "
            "try more times."
        )
    lines.append(
        f"- On a work or school network, a firewall or proxy may be blocking {host}. "
        "Check that the address opens in a web browser, or ask your network team. "
        "Python uses the HTTPS_PROXY setting for proxies."
    )
    if selected.source_id == "chambers-hybrid":
        # Chambers' yearly files are made from one shared multi-year file, so a
        # hand download cannot be registered in their place.
        lines.append(
            f"- Check that {selected.landing_page} is up. Chambers files can "
            "only be made from the package's own download of the shared source "
            "file."
        )
    else:
        lines.append(
            f"- Download the file by hand from {selected.landing_page}, then add "
            f"it with populations.register({selected.selection!r}, path)."
        )
    return "\n".join(lines)


def _require_cached_fingerprint(
    source: SourceSpec,
    selected: SelectionInfo,
    receipt: Mapping[str, object],
) -> None:
    """Stop if a saved copy's receipt shows a fingerprint other than the known one.

    The receipt already records the file's SHA-256, and ``verified_receipt``
    has checked that the file is unchanged since, so this needs no new
    hashing. It catches copies saved before the fingerprint was known.

    Args:
        source: The catalog source.
        selected: Facts about the chosen source and year.
        receipt: The saved copy's checked receipt.

    Raises:
        ValueError: If a fingerprint is known for the year and the saved copy
            does not have it.

    Examples:
        >>> _require_cached_fingerprint(
        ...     SOURCES["chambers-hybrid"], info("chambers-hybrid:2020"), {}
        ... )
    """
    known = source.known_sha256_for(selected.year)
    if known is None or receipt.get("local_sha256") == known:
        return
    raise ValueError(
        f"The saved copy of {selected.selection!r} is not the file the package "
        "knows the publisher released, so it was not used. It may have been "
        "registered from another copy or saved by an older version of the "
        f"package. Run populations.download({selected.selection!r}, refresh=True) "
        "to replace it with the publisher's file, or register a fresh copy."
    )
