"""The public population catalog: list, describe, download and register sources.

It also has helpers that let ``assign_population`` accept a catalog choice such
as ``"worldpop-global-1km:2020"``.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from filelock import FileLock, Timeout
from rasterio.io import DatasetReader

from population_exposure._validation_cache import ValidationCache, ValidationRecord
from population_exposure.populations._cache import (
    assignment_metadata,
    cache_entry,
    cache_root,
    offline_enabled,
    verified_receipt,
    write_receipt,
)
from population_exposure.populations._deliveries import (
    Delivery,
    RetryPolicy,
    remove_if_file,
)
from population_exposure.populations._http import sha256_file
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
    from collections.abc import Mapping
    from os import PathLike

    from population_exposure.grid import PopulationSource
    from population_exposure.populations._models import SelectionInfo, SourceInfo
    from population_exposure.populations._sources import SourceSpec
    from population_exposure.raster import RasterSource

_COPY_CHUNK_SIZE = 1024 * 1024
_MAX_REGISTERED_BYTES = 10_000_000_000
_LOCK_TIMEOUT_SECONDS = 300
_MAX_RETRIES = 10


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
    """Return the four built-in population sources, always in the same order.

    Returns:
        A tuple with one ``SourceInfo`` record for each source.

    Examples:
        >>> len(list())
        4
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
    if is_offline:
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
                remove_if_file(entry.partial)
                remove_if_file(entry.partial.with_suffix(".zip.partial"))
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
                remove_if_file(entry.partial)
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
                    source.require_known_checksum(selected, sha256)
                except (OSError, ValueError):
                    remove_if_file(entry.partial)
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
                source.require_known_checksum(selected, sha256)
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
    """Download a catalog raster with the right delivery, then save it with a receipt.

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

    Examples:
        >>> _download_raster(
        ...     source, selected, raster, receipt, partial, earthdata_token=None
        ... )  # doctest: +SKIP
    """
    delivery = Delivery.for_source(
        source,
        selected,
        partial_path,
        retry=RetryPolicy(retries=retries),
        earthdata_token=earthdata_token,
        landscan_form=landscan_form,
    )
    delivered = delivery.fetch()
    _install_with_receipt(
        partial_path,
        raster_path,
        receipt_path,
        info=selected,
        sha256=delivered.sha256,
        observed=delivered.observed,
        processing_note=delivered.processing_note,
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
    remove_if_file(file_backup)
    remove_if_file(receipt_backup)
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
        remove_if_file(final_path)
        remove_if_file(receipt_path)
        remove_if_file(receipt_path.with_suffix(f"{receipt_path.suffix}.partial"))
        if file_was_backed_up:
            file_backup.replace(final_path)
        if receipt_was_backed_up:
            receipt_backup.replace(receipt_path)
        raise
    remove_if_file(file_backup)
    remove_if_file(receipt_backup)
    return receipt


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
        ...     SOURCES["worldpop-global-1km"], info("worldpop-global-1km:2020"), {}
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
