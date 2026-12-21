"""The public population catalog: list, describe, download and register sources.

It also has helpers that let ``assign_population`` accept a catalog choice such
as ``"worldpop-global-1km:2020"``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from rasterio.io import DatasetReader

from population_exposure._validation_cache import ValidationCache, ValidationRecord
from population_exposure.populations._cache import Receipt
from population_exposure.populations._downloads import CatalogDownload
from population_exposure.populations._landscan import (
    DEFAULT_EMAIL,
    LandScanPrimaryUse,
    LandScanSector,
)
from population_exposure.populations._raster import observed_raster_facts
from population_exposure.populations._registration import Registration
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
    from population_exposure.raster import RasterSource


@dataclass(frozen=True, slots=True)
class ResolvedPopulation:
    """A population raster, plus facts about where it came from.

    Attributes:
        source: A local file path, or the open reader that a ``PopulationGrid``
            owns. A reader a caller opens is never accepted.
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

    @classmethod
    def from_input(cls, population: PopulationSource) -> ResolvedPopulation:
        """Turn a catalog choice into a file, and pass paths and open readers through.

        Args:
            population: A catalog choice, a file path, or a ``PopulationGrid``.

        Returns:
            The raster to use, plus any catalog facts found in a trusted
            receipt.

        Raises:
            TypeError: If ``population`` is not a path, text, or ``PopulationGrid``
                (an open Rasterio reader is refused).
            ValueError: If a path does not point to a file. Catalog choices are
                downloaded with ``download``, which raises it for a bad choice
                or a failed download.

        Examples:
            >>> ResolvedPopulation.from_input("population.tif")  # doctest: +SKIP
            ResolvedPopulation(source=PosixPath('population.tif'), metadata=mappingproxy({}))
        """
        # Imported here because the grid module imports this one.
        from population_exposure.grid import PopulationGrid

        if isinstance(population, PopulationGrid):
            return population.resolved
        if isinstance(population, os.PathLike):
            return cls._from_file(Path(population).expanduser())
        if isinstance(population, str):
            path = Path(population).expanduser()
            if path.is_file():
                return cls._from_file(path)
            if looks_like_selection(population):
                request = CatalogDownload.from_arguments(population)
                return cls._from_file(request.run(implicit=True))
            raise ValueError(
                f"The population raster path does not exist or is not a file: {path}."
            )
        raise TypeError(
            "population must be a catalog choice such as 'landscan-global:2024', "
            "the path to a GeoTIFF, or a pe.PopulationGrid. An open Rasterio "
            "reader is not accepted: pass its path, or make a pe.PopulationGrid, "
            "so the file is checked once and remembered."
        )

    @classmethod
    def _from_file(cls, path: Path) -> ResolvedPopulation:
        """Wrap a local file, with the facts from a receipt saved beside it.

        Args:
            path: Path to a local raster.

        Returns:
            The raster to use, plus any facts found in a trusted receipt.

        Raises:
            ValueError: If the path does not point to a file.

        Examples:
            >>> ResolvedPopulation._from_file(Path("population.tif"))  # doctest: +SKIP
        """
        if not path.is_file():
            raise ValueError(
                f"The population raster path does not exist or is not a file: {path}."
            )
        return cls(path, cls._adjacent_receipt_metadata(path))

    @staticmethod
    def _adjacent_receipt_metadata(path: Path) -> Mapping[str, object]:
        """Load catalog facts, but only from a valid receipt saved beside the file.

        Args:
            path: Path to a local raster. Its receipt sits beside it.

        Returns:
            Read-only catalog facts from the receipt, or an empty mapping if
            there is no valid receipt.

        Examples:
            >>> dict(ResolvedPopulation._adjacent_receipt_metadata(Path("missing.tif")))
            {}
        """
        receipt_path = path.with_suffix(f"{path.suffix}.json")
        receipt = Receipt(path, receipt_path).verified(selection=None)
        if receipt is None:
            return MappingProxyType({})
        return MappingProxyType(Receipt.assignment_metadata(receipt))

    def metadata_for(
        self,
        reader: DatasetReader,
        *,
        total: float,
    ) -> Mapping[str, object]:
        """Return facts about the population source, for the result.

        Catalog facts come from the receipt when available. A reader with
        companion files adds their fingerprints and reports the observations
        from the current reader.

        Args:
            reader: The open raster reader.
            total: The population total, already measured from the raster.

        Returns:
            Facts about the population raster and any companion files.

        Examples:
            >>> resolved.metadata_for(reader, total=1000.0)  # doctest: +SKIP
            {'source_id': 'custom', ...}
        """
        if self.known_total is not None:
            return dict(self.metadata)
        metadata = dict(self.metadata)
        path = self._local_path(reader)
        if not metadata:
            observed = observed_raster_facts(reader, total=total)
            metadata = {
                "source_id": "custom",
                "units": observed.get("units"),
                "population_meaning": "caller-supplied",
                "observed": observed,
                "processing_note": (
                    "Population-count raster supplied by the user. No publisher "
                    "license or citation was guessed."
                ),
            }
            if path is not None:
                metadata["local_path"] = str(path.resolve())
                metadata["local_sha256"] = ValidationCache.default().sha256_for(path)
        if path is not None:
            companions = self._companion_hashes(reader, path)
            if companions:
                metadata["companion_files"] = companions
                metadata["observed"] = observed_raster_facts(reader, total=total)
        return metadata

    @staticmethod
    def _companion_hashes(reader: DatasetReader, path: Path) -> dict[str, str]:
        """Fingerprint the files GDAL uses alongside the primary raster.

        Args:
            reader: The open raster reader.
            path: The path to the primary raster.

        Returns:
            SHA-256 fingerprints keyed by path relative to the raster's folder.

        Examples:
            >>> ResolvedPopulation._companion_hashes(
            ...     reader, Path("a.tif")
            ... )  # doctest: +SKIP
            {'a.tif.msk': '...'}
        """
        cache = ValidationCache.default()
        main_file = path.resolve()
        companions = sorted({Path(filename).absolute() for filename in reader.files})
        return {
            os.path.relpath(companion, path.absolute().parent): cache.sha256_for(
                companion
            )
            for companion in companions
            if companion.resolve() != main_file
        }

    def _local_path(self, reader: DatasetReader) -> Path | None:
        """Return the local file path of the raster, if it has one.

        Args:
            reader: The open raster reader.

        Returns:
            The path if it points to a real file, otherwise None.

        Examples:
            >>> resolved._local_path(reader)  # doctest: +SKIP
        """
        if isinstance(self.source, (str, os.PathLike)):
            path = Path(self.source)
        else:
            path = Path(reader.name)
        return path if path.is_file() else None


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
            the network or a busy server, from 0 to 10. A retry can resume
            a partial file when a publisher checksum is available and the
            server supports byte ranges. The waits between tries grow from
            2 seconds to at most a minute. A server's request to wait longer
            (a ``Retry-After`` answer) is followed. Wrong files and refused
            logins are never retried.
        landscan_sector: For LandScan only. The "sector" answer sent to
            ORNL's form: a :class:`LandScanSector` member, such as
            ``LandScanSector.NONPROFIT``, or its value as text.

    Returns:
        Path to the saved GeoTIFF.

    Note:
        Helpers raise ``TypeError`` if ``refresh`` is not True or False,
        ``retries`` is not a whole number, or, for LandScan, an answer is not
        text or an enum member. The LandScan options are ignored for other
        sources. They raise ``ValueError`` if the choice is not valid, a LandScan
        form answer is not accepted, offline mode has no saved copy, another
        process holds the lock for too long, or the download fails its checks.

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
    return CatalogDownload.from_arguments(
        selection,
        cache_dir=cache_dir,
        refresh=refresh,
        offline=offline,
        earthdata_token=earthdata_token,
        landscan_email=landscan_email,
        landscan_primary_use=landscan_primary_use,
        landscan_sector=landscan_sector,
        retries=retries,
    ).run()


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

    Note:
        Helpers raise ``OSError`` if copying the file fails (the partly copied
        file is removed first). They raise ``ValueError`` if the file is missing,
        too large, or fails the year, grid or population checks, or if another
        process holds the lock for too long.

    Examples:
        >>> register(
        ...     "landscan-global:2022", "landscan-global-2022.tif"
        ... )  # doctest: +SKIP
        PosixPath('.../2022/....tif')
    """
    return Registration.from_arguments(selection, path, cache_dir=cache_dir).run()
