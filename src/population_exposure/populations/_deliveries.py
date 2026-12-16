"""The ways a catalog raster reaches this computer, and how failed tries are retried.

Each publisher hands out its file differently. A ``Delivery`` class knows how
one of those ways works from start to finish: get the file, unpack it, check
it, and describe how it was obtained. ``RetryPolicy`` decides how often and how
long to wait when the network fails.
"""

from __future__ import annotations

import os
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from population_exposure.populations._http import (
    DownloadError,
    DownloadResult,
    download_file,
    sha256_file,
)
from population_exposure.populations._landscan import LandScanForm
from population_exposure.populations._raster import validate_catalog_raster

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from population_exposure.populations._models import SelectionInfo
    from population_exposure.populations._sources import SourceSpec

_EARTHDATA_TOKEN_ENV = "EARTHDATA_TOKEN"  # noqa: S105
_COPY_CHUNK_SIZE = 1024 * 1024
_MAX_EXTRACTED_BYTES = 10_000_000_000
_FIRST_WAIT_SECONDS = 2.0
_LONGEST_WAIT_SECONDS = 60.0
# A server that asks for a longer wait than this is treated as unavailable.
_LONGEST_RETRY_AFTER_SECONDS = 300.0
_sleep = time.sleep
_T = TypeVar("_T")


def remove_if_file(path: Path) -> None:
    """Delete a file if it exists.

    Args:
        path: The file to delete.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     remove_if_file(Path(folder) / "missing-file.tmp")
    """
    with suppress(FileNotFoundError):
        path.unlink()


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How often to try again after a network failure, and what to tell the user.

    Attributes:
        retries: How many more times to try after the first failure.

    Examples:
        >>> RetryPolicy(retries=3).retries
        3
    """

    retries: int = 0

    def run(self, attempt: Callable[[], _T], selected: SelectionInfo) -> _T:
        """Run one network step, trying again after failures that may clear up.

        Args:
            attempt: The step to run, such as one call to ``download_file``.
            selected: Facts about the chosen source and year, for the message.

        Returns:
            What the step returned.

        Raises:
            ValueError: If the step still fails after every try, or fails in a
                way that trying again would not fix. The message says what to
                do next.

        Examples:
            >>> from population_exposure.populations import info
            >>> RetryPolicy().run(lambda: 1, info("gpwv4-r11-count:2020"))
            1
        """
        tries = 0
        while True:
            tries += 1
            try:
                return attempt()
            except DownloadError as error:
                wait = self.wait_before_retry(error, tries)
                if not error.retryable or tries > self.retries or wait is None:
                    message = self.explain(selected, error, tries)
                    raise ValueError(message) from error
                _sleep(wait)

    def wait_before_retry(self, error: DownloadError, tries: int) -> float | None:
        """Return how long to wait before the next try.

        Args:
            error: The failure from the last try.
            tries: How many tries have run so far.

        Returns:
            Seconds to wait, or None if the server asked for a wait too long
            to sit through.

        Examples:
            >>> policy = RetryPolicy()
            >>> policy.wait_before_retry(DownloadError("https://a.test/f", "reset"), 1)
            2.0
            >>> policy.wait_before_retry(DownloadError("https://a.test/f", "reset"), 9)
            60.0
        """
        if error.retry_after is not None:
            if error.retry_after > _LONGEST_RETRY_AFTER_SECONDS:
                return None
            return error.retry_after
        return min(_LONGEST_WAIT_SECONDS, _FIRST_WAIT_SECONDS * 2 ** (tries - 1))

    def explain(
        self,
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
            >>> from population_exposure.populations import info
            >>> error = DownloadError(
            ...     "https://data.example.org/a.tif", "the connection was reset"
            ... )
            >>> message = RetryPolicy().explain(
            ...     info("ghsl-r2023a-mollweide-1km:2020"), error, 4
            ... )
            >>> "after 4 tries" in message and "populations.register(" in message
            True
        """
        host = urlsplit(error.url).netloc or error.url
        attempts = "1 try" if tries == 1 else f"{tries} tries"
        lines = [
            f"Could not download {selected.selection!r} from {host} after "
            f"{attempts}: {error.reason}.",
            "What to try:",
        ]
        if error.status in {401, 403} and selected.source_id == "gpwv4-r11-count":
            lines.append(
                "- Check your Earthdata token. Tokens expire after about 60 days; "
                "make a new one at https://urs.earthdata.nasa.gov."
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
                "- Run the same command again later. Anything already downloaded "
                "was kept, so the download picks up where it stopped. Pass "
                "retries= to try more times."
            )
        lines.append(
            f"- On a work or school network, a firewall or proxy may be blocking "
            f"{host}. Check that the address opens in a web browser, or ask your "
            "network team. Python uses the HTTPS_PROXY setting for proxies."
        )
        lines.append(
            f"- Download the file by hand from {selected.landing_page}, then add "
            f"it with populations.register({selected.selection!r}, path)."
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class DeliveredRaster:
    """A raster that was downloaded and checked, but not yet saved in the cache.

    Attributes:
        sha256: The SHA-256 fingerprint of the raster file.
        observed: Facts read directly from the raster.
        processing_note: A note on how the file was obtained.
    """

    sha256: str
    observed: Mapping[str, object]
    processing_note: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Delivery:
    """One way of getting a catalog raster: download it, check it, say how.

    This base class handles a plain GeoTIFF that is downloaded as is. The
    subclasses handle the sources that arrive inside a ZIP file.

    Attributes:
        source: The catalog source being downloaded.
        selected: Facts about the chosen source and year.
        partial_path: A temporary place used while downloading.
        retry: How to retry network failures.
        earthdata_token: Earthdata token, or None.
        landscan_form: The answers to send to ORNL's form, or None.
    """

    source: SourceSpec
    selected: SelectionInfo
    partial_path: Path
    retry: RetryPolicy
    earthdata_token: str | None = None
    landscan_form: LandScanForm | None = None

    @classmethod
    def for_source(
        cls,
        source: SourceSpec,
        selected: SelectionInfo,
        partial_path: Path,
        *,
        retry: RetryPolicy,
        earthdata_token: str | None = None,
        landscan_form: LandScanForm | None = None,
    ) -> Delivery:
        """Pick the delivery class that matches how the source is published.

        Args:
            source: The catalog source being downloaded.
            selected: Facts about the chosen source and year.
            partial_path: A temporary place used while downloading.
            retry: How to retry network failures.
            earthdata_token: Earthdata token, or None.
            landscan_form: The answers to send to ORNL's form, or None.

        Returns:
            A delivery ready to run.

        Examples:
            >>> Delivery.for_source  # doctest: +SKIP
        """
        if source.delivery == "geotiff":
            kind: type[Delivery] = Delivery
        elif source.delivery == "landscan":
            kind = LandScanDelivery
        elif source.acquisition == "earthdata":
            kind = EarthdataDelivery
        else:
            kind = ArchiveDelivery
        return kind(
            source=source,
            selected=selected,
            partial_path=partial_path,
            retry=retry,
            earthdata_token=earthdata_token,
            landscan_form=landscan_form,
        )

    @staticmethod
    def authentication_headers(
        source: SourceSpec,
        earthdata_token: str | None,
    ) -> dict[str, str] | None:
        """Return a sign-in header for the Earthdata source, and None for others.

        The header is used for one request only.

        Args:
            source: Catalog source being downloaded.
            earthdata_token: The token passed by the caller, or None to read
                the ``EARTHDATA_TOKEN`` environment variable.

        Returns:
            A header dictionary for Earthdata sources, otherwise None.

        Raises:
            ValueError: If the source needs a token and none was supplied.

        Examples:
            >>> Delivery.authentication_headers(source, "abc")  # doctest: +SKIP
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
                "GPWv4 requires your Earthdata token. Pass earthdata_token=... or "
                "set EARTHDATA_TOKEN. Or download the official 30 arc-second "
                "population count GeoTIFF and call populations.register(). The "
                "token is used only for the download request. It is never saved "
                "or logged."
            )
        return {"Authorization": "Bearer " + token.strip()}

    @property
    def processing_note(self) -> str:
        """Describe how the file was obtained, for the receipt.

        Returns:
            The receipt's processing note.
        """
        return (
            "Downloaded anonymously from the official publisher route without "
            "transforming the GeoTIFF."
        )

    def fetch(self) -> DeliveredRaster:
        """Download the raster to ``partial_path`` and check it.

        Returns:
            The checked raster's fingerprint, facts and processing note. The
            file stays at ``partial_path`` for the caller to move into place.

        Raises:
            OSError: If a file cannot be read or written.
            ValueError: If the downloaded raster fails its checks, a download
                fails, or a token is missing.

        Examples:
            >>> delivery.fetch()  # doctest: +SKIP
        """
        headers = self.authentication_headers(self.source, self.earthdata_token)
        result = self._download(self._url(), self.partial_path, headers)
        try:
            observed = self._validate()
            self.source.require_known_checksum(self.selected, result.sha256)
        except (OSError, ValueError):
            remove_if_file(self.partial_path)
            raise
        return DeliveredRaster(result.sha256, observed, self.processing_note)

    def _url(self) -> str:
        """Return the address to download from.

        Returns:
            The publisher's address for the chosen year.
        """
        return self.selected.official_url

    def _download(
        self,
        url: str,
        path: Path,
        headers: dict[str, str] | None,
    ) -> DownloadResult:
        """Download one file, retrying network failures as the policy says.

        Args:
            url: The address to download.
            path: Where to save the file while downloading.
            headers: Extra request headers, or None.

        Returns:
            The download result, with the file's size and fingerprint.

        Examples:
            >>> delivery._download(url, path, None)  # doctest: +SKIP
        """
        return self.retry.run(
            lambda: download_file(
                url,
                path,
                headers=headers,
                max_bytes=self.source.max_download_bytes,
                exact_bytes=self.source.exact_download_bytes,
                publisher_checksum=self.source.publisher_checksum,
            ),
            self.selected,
        )

    def _validate(self) -> Mapping[str, object]:
        """Check the raster at ``partial_path`` against the catalog.

        Returns:
            Facts read directly from the raster.

        Examples:
            >>> delivery._validate()  # doctest: +SKIP
        """
        return validate_catalog_raster(
            self.partial_path,
            self.source,
            self.selected.year,
            require_year_marker=False,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ArchiveDelivery(Delivery):
    """A raster that arrives inside the publisher's ZIP file.

    The ZIP file is downloaded, the one population-count GeoTIFF is copied out,
    and the ZIP file is removed.
    """

    @property
    def archive_path(self) -> Path:
        """Return where the ZIP file is kept while downloading.

        Returns:
            The temporary ZIP file path.
        """
        return self.partial_path.with_suffix(".zip.partial")

    @property
    def processing_note(self) -> str:
        """Describe how the file was obtained, for the receipt.

        Returns:
            The receipt's processing note.
        """
        return (
            "Downloaded the official publisher archive and extracted the exact "
            "population-count GeoTIFF without changing cell values."
        )

    def fetch(self) -> DeliveredRaster:
        """Download the ZIP file, extract the raster and check it.

        Returns:
            The checked raster's fingerprint, facts and processing note. The
            raster stays at ``partial_path`` for the caller to move into place.

        Raises:
            BadZipFile: If the ZIP file cannot be read.
            OSError: If a file cannot be read or written.
            ValueError: If the raster fails its checks, a download fails, or a
                token is missing.

        Examples:
            >>> delivery.fetch()  # doctest: +SKIP
        """
        headers = self.authentication_headers(self.source, self.earthdata_token)
        url = self._prepare_link()
        self._download(url, self.archive_path, headers)
        member = self.source.archive_member(self.selected.year)
        assert member is not None
        try:
            self.extract_member(self.archive_path, self.partial_path, member)
            observed = self._validate()
            sha256 = sha256_file(self.partial_path)
            self.source.require_known_checksum(self.selected, sha256)
        except (BadZipFile, OSError, ValueError):
            remove_if_file(self.partial_path)
            remove_if_file(self.archive_path)
            raise
        remove_if_file(self.archive_path)
        return DeliveredRaster(sha256, observed, self.processing_note)

    def _prepare_link(self) -> str:
        """Return the address of the ZIP file.

        Returns:
            The publisher's address for the chosen year.
        """
        return self._url()

    @staticmethod
    def extract_member(archive_path: Path, output_path: Path, expected: str) -> None:
        """Copy one named file out of a ZIP file, and nothing else.

        Only the one file is written, and only to the path given. Other paths
        inside the ZIP file are never written to disk.

        Args:
            archive_path: The ZIP file to read.
            output_path: Where to write the file.
            expected: The file name that exactly one file in the ZIP must have.

        Raises:
            ValueError: If the ZIP file does not hold exactly one matching
                file, or the file is larger than the safety limit.

        Examples:
            >>> ArchiveDelivery.extract_member(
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
                    f"The official archive must contain exactly one {expected!r} "
                    "GeoTIFF."
                )
            member = matches[0]
            if member.file_size > _MAX_EXTRACTED_BYTES:
                raise ValueError(
                    "The GeoTIFF inside the archive is larger than the extraction "
                    "safety limit."
                )
            with archive.open(member) as source, output_path.open("wb") as output:
                while chunk := source.read(_COPY_CHUNK_SIZE):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())


@dataclass(frozen=True, slots=True, kw_only=True)
class EarthdataDelivery(ArchiveDelivery):
    """A ZIP file from NASA Earthdata, downloaded with the caller's token."""

    @property
    def processing_note(self) -> str:
        """Describe how the file was obtained, for the receipt.

        Returns:
            The receipt's processing note.
        """
        return (
            "Downloaded from the official Earthdata route with a transient "
            "user-owned token, then extracted the exact population-count "
            "GeoTIFF; the token was not stored."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class LandScanDelivery(ArchiveDelivery):
    """A ZIP file from ORNL, reached by filling in its download form first."""

    @property
    def processing_note(self) -> str:
        """Describe how the file was obtained, for the receipt.

        Returns:
            The receipt's processing note.
        """
        return (
            "Filled in ORNL's LandScan download form, downloaded the official "
            "archive from the link it returned and extracted the exact "
            "population-count GeoTIFF without changing cell values."
        )

    def _prepare_link(self) -> str:
        """Ask ORNL's form for a short-lived link to the year's ZIP file.

        ORNL's links expire, so a partial file from an older link cannot be
        resumed and is removed first.

        Returns:
            The link ORNL returned.
        """
        remove_if_file(self.archive_path)
        form = self.landscan_form or LandScanForm()
        return self.retry.run(
            lambda: form.request_link(self.selected.year),
            self.selected,
        )
