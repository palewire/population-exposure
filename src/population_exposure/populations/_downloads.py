"""One request to download a catalog raster: check the cache, then fetch it if needed."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

from population_exposure.populations._cache import Cache, offline_enabled
from population_exposure.populations._deliveries import (
    Delivery,
    RetryPolicy,
    remove_if_file,
)
from population_exposure.populations._installer import Installer
from population_exposure.populations._landscan import (
    DEFAULT_EMAIL,
    LandScanForm,
    LandScanPrimaryUse,
    LandScanSector,
)
from population_exposure.populations._raster import require_self_contained_file
from population_exposure.populations._selection import parse_selection

if TYPE_CHECKING:
    from collections.abc import Mapping
    from os import PathLike
    from pathlib import Path

    from population_exposure.populations._cache import CacheEntry
    from population_exposure.populations._models import SelectionInfo
    from population_exposure.populations._sources import SourceSpec

_MAX_RETRIES = 10
_logger = logging.getLogger("population_exposure.populations")


@dataclass(frozen=True, slots=True, kw_only=True)
class CatalogDownload:
    """A request for one catalog raster, from the cache or from the publisher.

    Attributes:
        selection: The ``source:year`` choice.
        source: The catalog source.
        selected: Facts about the chosen source and year.
        entry: The cache paths for this source and year.
        offline: Whether the internet may not be used.
        refresh: Whether to replace a file that was already saved.
        retries: How many more times to try after a network failure.
        earthdata_token: Earthdata token, or None.
        landscan_form: The answers for ORNL's form, or None for other sources.
    """

    selection: str
    source: SourceSpec
    selected: SelectionInfo
    entry: CacheEntry
    offline: bool
    refresh: bool
    retries: int
    earthdata_token: str | None
    landscan_form: LandScanForm | None

    @classmethod
    def from_arguments(
        cls,
        selection: str,
        *,
        cache_dir: str | PathLike[str] | None = None,
        refresh: object = False,
        offline: bool | None = None,
        earthdata_token: str | None = None,
        landscan_email: object = DEFAULT_EMAIL,
        landscan_primary_use: object = LandScanPrimaryUse.OTHER,
        landscan_sector: object = LandScanSector.OTHER,
        retries: object = 3,
    ) -> CatalogDownload:
        """Check the options of ``download()`` and build the request.

        Args:
            selection: A ``source:year`` choice.
            cache_dir: Folder to keep downloads in, or None for the default.
            refresh: Whether to replace a saved file. Must be True or False.
            offline: True, False, or None to read the environment variable.
            earthdata_token: Earthdata token, or None.
            landscan_email: The email address for ORNL's form.
            landscan_primary_use: The "primary use" answer for ORNL's form.
            landscan_sector: The "sector" answer for ORNL's form.
            retries: How many more times to try, from 0 to 10.

        Returns:
            The request, ready to run.

        Raises:
            TypeError: If ``refresh`` is not True or False, ``retries`` is not a
                whole number, or a LandScan answer is not text or an enum
                member.
            ValueError: If ``retries`` is out of range, the choice is not
                valid, or a LandScan answer is not accepted.

        Examples:
            >>> CatalogDownload.from_arguments  # doctest: +SKIP
        """
        if not isinstance(refresh, bool):
            raise TypeError("refresh must be True or False.")
        if isinstance(retries, bool) or not isinstance(retries, int):
            raise TypeError("retries must be a whole number, such as 3.")
        if not 0 <= retries <= _MAX_RETRIES:
            raise ValueError(
                f"retries must be from 0 to {_MAX_RETRIES}; got {retries}."
            )
        source, year = parse_selection(selection)
        # The LandScan answers are checked only for LandScan, so they never block
        # another source. They are checked before the cache, so a mistake shows
        # up on the first call rather than only when a new download is needed.
        landscan_form = (
            LandScanForm.from_options(
                email=landscan_email,
                primary_use=landscan_primary_use,
                sector=landscan_sector,
            )
            if source.delivery == "landscan"
            else None
        )
        return cls(
            selection=selection,
            source=source,
            selected=source.selection_info(year),
            entry=Cache.resolve(cache_dir).entry(source, year),
            offline=offline_enabled(offline),
            refresh=refresh,
            retries=retries,
            earthdata_token=earthdata_token,
            landscan_form=landscan_form,
        )

    def run(self, *, implicit: bool = False) -> Path:
        """Return the saved raster, downloading it first if needed.

        Args:
            implicit: Warn before fetching if the caller used shorthand.

        Returns:
            Path to the saved GeoTIFF.

        Raises:
            ValueError: If offline mode has no saved copy, another process
                holds the lock for too long, or the download fails its checks.

        Examples:
            >>> request.run()  # doctest: +SKIP
            PosixPath('.../2020/....tif')
        """
        saved = self._saved_copy()
        if saved is not None:
            return saved
        if self.offline:
            raise ValueError(self._offline_message())

        self.entry.directory.mkdir(parents=True, exist_ok=True)
        with self.entry.locked(self.selection):
            saved = self._saved_copy()
            if saved is not None:
                return saved
            if self.refresh:
                remove_if_file(self.entry.partial)
                remove_if_file(self.entry.partial.with_suffix(".zip.partial"))
            return self._fetch(implicit=implicit)

    def _saved_copy(self) -> Path | None:
        """Return the saved raster if it is still good, and no refresh was asked for.

        Returns:
            Path to the saved GeoTIFF, or None if there is none to use.

        Note:
            A helper raises ``ValueError`` if the saved copy is not the file the
            package knows the publisher released.

        Examples:
            >>> request._saved_copy()  # doctest: +SKIP
        """
        if self.refresh:
            return None
        receipt = self.entry.stored_receipt.verified(selection=self.selection)
        if receipt is None:
            return None
        self._require_known_fingerprint(receipt)
        require_self_contained_file(self.entry.raster)
        _logger.info("Reusing cached population data for %s.", self.selection)
        return self.entry.raster

    def _fetch(self, *, implicit: bool) -> Path:
        """Download the raster with the right delivery, then save it with a receipt.

        Args:
            implicit: Warn before fetching if the caller used shorthand.

        Returns:
            Path to the saved raster.

        Examples:
            >>> request._fetch(implicit=True)  # doctest: +SKIP
        """

        def announce() -> None:
            """Report the start of the transfer before contacting the publisher."""
            if implicit:
                warnings.warn(
                    f"Downloading population data for {self.selection} "
                    f"({self.selected.download_size}) into the cache at "
                    f"{str(self.entry.directory.absolute())!r}.",
                    UserWarning,
                    stacklevel=5,
                )
            _logger.info("Starting population download for %s.", self.selection)

        delivery = Delivery.for_source(
            self.source,
            self.selected,
            self.entry.partial,
            retry=RetryPolicy(retries=self.retries),
            earthdata_token=self.earthdata_token,
            landscan_form=self.landscan_form,
        )
        delivered = delivery.fetch(before_request=announce)
        Installer(self.entry.raster, self.entry.receipt).install(
            self.entry.partial,
            info=self.selected,
            sha256=delivered.sha256,
            observed=delivered.observed,
            processing_note=delivered.processing_note,
        )
        _logger.info("Finished caching population data for %s.", self.selection)
        return self.entry.raster

    def _offline_message(self) -> str:
        """Return the error text for a choice that is not saved and cannot be downloaded offline.

        Returns:
            The error message.

        Examples:
            >>> request._offline_message().startswith("Offline mode")  # doctest: +SKIP
            True
        """
        return (
            f"Offline mode made no internet request, but {self.selected.selection!r} "
            "has no saved or registered raster that passed the checks. Run "
            "populations.download() while online, or run populations.register() "
            "first."
        )

    def _require_known_fingerprint(self, receipt: Mapping[str, object]) -> None:
        """Stop if a saved copy's receipt shows a fingerprint other than the known one.

        The receipt already records the file's SHA-256, and ``Receipt.verified``
        has checked that the file is unchanged since, so this needs no new
        hashing. It catches copies saved before the fingerprint was known.

        Args:
            receipt: The saved copy's checked receipt.

        Raises:
            ValueError: If a fingerprint is known for the year and the saved
                copy does not have it.

        Examples:
            >>> request._require_known_fingerprint({})  # doctest: +SKIP
        """
        known = self.source.known_sha256_for(self.selected.year)
        if known is None or receipt.get("local_sha256") == known:
            return
        raise ValueError(
            f"The saved copy of {self.selection!r} is not the file the package "
            "knows the publisher released, so it was not used. It may have been "
            "registered from another copy or saved by an older version of the "
            f"package. Run populations.download({self.selection!r}, refresh=True) "
            "to replace it with the publisher's file, or register a fresh copy."
        )
