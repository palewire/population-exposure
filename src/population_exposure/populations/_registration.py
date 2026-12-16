"""One request to add a file you downloaded yourself to the cache."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from population_exposure.populations._cache import Cache
from population_exposure.populations._deliveries import remove_if_file
from population_exposure.populations._http import sha256_file
from population_exposure.populations._installer import Installer
from population_exposure.populations._raster import validate_catalog_raster
from population_exposure.populations._selection import parse_selection

if TYPE_CHECKING:
    from os import PathLike

    from population_exposure.populations._cache import CacheEntry
    from population_exposure.populations._models import SelectionInfo
    from population_exposure.populations._sources import SourceSpec

_COPY_CHUNK_SIZE = 1024 * 1024
_MAX_REGISTERED_BYTES = 10_000_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Registration:
    """A request to copy a file you downloaded into the cache, after checking it.

    Attributes:
        selection: The ``source:year`` choice the file belongs to.
        source: The catalog source.
        year: The year registered.
        selected: Facts about the chosen source and year.
        original: The file you downloaded.
        entry: The cache paths for this source and year.
    """

    selection: str
    source: SourceSpec
    year: int
    selected: SelectionInfo
    original: Path
    entry: CacheEntry

    @classmethod
    def from_arguments(
        cls,
        selection: str,
        path: str | PathLike[str],
        *,
        cache_dir: str | PathLike[str] | None,
    ) -> Registration:
        """Check the options of ``register()`` and build the request.

        Args:
            selection: The ``source:year`` choice.
            path: Path to the GeoTIFF you downloaded yourself.
            cache_dir: Folder to keep the registered copy in, or None.

        Returns:
            The request, ready to run.

        Raises:
            ValueError: If the choice is not valid or the file is missing.

        Examples:
            >>> Registration.from_arguments  # doctest: +SKIP
        """
        source, year = parse_selection(selection)
        original = Path(path).expanduser()
        if not original.is_file():
            raise ValueError(
                "The population file to register does not exist or is not a "
                f"file: {original}."
            )
        return cls(
            selection=selection,
            source=source,
            year=year,
            selected=source.selection_info(year),
            original=original,
            entry=Cache.resolve(cache_dir).entry(source, year),
        )

    @property
    def note(self) -> str:
        """Describe a registered file for its receipt.

        Returns:
            The receipt's processing note.

        Examples:
            >>> registration.note  # doctest: +SKIP
        """
        if self.source.known_sha256_for(self.year) is not None:
            return (
                "Copied from a caller-owned file after year, grid, and "
                "population-count checks; its SHA-256 matches the known "
                "fingerprint of the publisher's file. The original file was not "
                "modified."
            )
        return (
            "Copied from a caller-owned file after year, grid, and "
            "population-count checks; source identity remains the registrant's "
            "responsibility. The original file was not modified."
        )

    def run(self) -> Path:
        """Check the file and put it in the cache with a receipt.

        Returns:
            Path to the registered copy.

        Note:
            Helpers raise ``OSError`` if copying the file fails (the partly copied
            file is removed first). They raise ``ValueError`` if the file is too
            large or fails the year, grid or population checks, or if another
            process holds the lock for too long.

        Examples:
            >>> registration.run()  # doctest: +SKIP
        """
        self.entry.directory.mkdir(parents=True, exist_ok=True)
        with self.entry.locked(self.selection):
            validate_catalog_raster(
                self.original,
                self.source,
                self.year,
                require_year_marker=True,
            )
            if self._is_the_cached_file():
                self._rewrite_receipt()
            else:
                self._copy_in()
            return self.entry.raster

    def _is_the_cached_file(self) -> bool:
        """Say whether the file you gave is already the cache's own copy.

        Returns:
            True if both paths point to the same file.

        Examples:
            >>> registration._is_the_cached_file()  # doctest: +SKIP
            False
        """
        try:
            return self.original.samefile(self.entry.raster)
        except FileNotFoundError:
            return False

    def _copy_in(self) -> None:
        """Copy the file into the cache, check the copy and install it.

        Raises:
            OSError: If the copy fails. The partly copied file is removed.
            ValueError: If the copy is too large or fails its checks.

        Examples:
            >>> registration._copy_in()  # doctest: +SKIP
        """
        remove_if_file(self.entry.partial)
        try:
            sha256 = self.copy_bounded(
                self.original,
                self.entry.partial,
                max_bytes=_MAX_REGISTERED_BYTES,
            )
            observed = validate_catalog_raster(
                self.entry.partial,
                self.source,
                self.year,
                require_year_marker=False,
            )
            self.source.require_known_checksum(self.selected, sha256)
        except (OSError, ValueError):
            remove_if_file(self.entry.partial)
            raise
        Installer(self.entry.raster, self.entry.receipt).install(
            self.entry.partial,
            info=self.selected,
            sha256=sha256,
            observed=observed,
            processing_note=self.note,
        )

    def _rewrite_receipt(self) -> None:
        """Check the cache's own copy again and write a fresh receipt for it.

        Note:
            A helper raises ``ValueError`` if the file fails its checks.

        Examples:
            >>> registration._rewrite_receipt()  # doctest: +SKIP
        """
        observed = validate_catalog_raster(
            self.entry.raster,
            self.source,
            self.year,
            require_year_marker=True,
        )
        sha256 = sha256_file(self.entry.raster)
        self.source.require_known_checksum(self.selected, sha256)
        self.entry.stored_receipt.write(
            info=self.selected,
            sha256=sha256,
            observed=observed,
            processing_note=self.note,
        )

    @staticmethod
    def copy_bounded(source: Path, destination: Path, *, max_bytes: int) -> str:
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
            >>> Registration.copy_bounded(
            ...     Path("a.tif"), Path("b.tif"), max_bytes=100
            ... )  # doctest: +SKIP
            '...'
        """
        if source.stat().st_size > max_bytes:
            raise ValueError(
                "The population file is larger than the registration safety "
                f"limit of {max_bytes} bytes."
            )
        with source.open("rb") as input_file, destination.open("wb") as output_file:
            shutil.copyfileobj(input_file, output_file, length=_COPY_CHUNK_SIZE)
            output_file.flush()
            os.fsync(output_file.fileno())
        return sha256_file(destination)
