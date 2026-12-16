"""The ways a catalog raster reaches this computer, and how failed tries are retried.

Each publisher hands out its file differently. A ``Delivery`` class knows how
one of those ways works from start to finish: get the file, unpack it, check
it, and describe how it was obtained. ``RetryPolicy`` decides how often and how
long to wait when the network fails.
"""

from __future__ import annotations

import os
import time
import warnings
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from population_exposure.populations._cache import CacheLock, Receipt
from population_exposure.populations._chambers import derive_chambers_year
from population_exposure.populations._http import (
    DownloadError,
    DownloadResult,
    download_file,
    sha256_file,
)
from population_exposure.populations._landscan import LandScanForm
from population_exposure.populations._raster import validate_catalog_raster

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from population_exposure.populations._models import SelectionInfo
    from population_exposure.populations._sources import SourceSpec

_EARTHDATA_TOKEN_ENV = "EARTHDATA_TOKEN"  # noqa: S105
_COPY_CHUNK_SIZE = 1024 * 1024
_MAX_EXTRACTED_BYTES = 10_000_000_000
_CHAMBERS_FILENAME = "demographics_hybrid_1950_2020_15_min.nc"
_FIRST_WAIT_SECONDS = 2.0
_LONGEST_WAIT_SECONDS = 60.0
# A server that asks for a longer wait than this is treated as unavailable.
_LONGEST_RETRY_AFTER_SECONDS = 300.0
_sleep = time.sleep
RETRY_ADVICE = (
    "- Run the same command again later. Anything already downloaded was kept, "
    "so the download picks up where it stopped. Pass retries= to try more times."
)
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

    def run(
        self,
        attempt: Callable[[], _T],
        describe: Callable[[DownloadError, int], str],
    ) -> _T:
        """Run one network step, trying again after failures that may clear up.

        Args:
            attempt: The step to run, such as one call to ``download_file``.
            describe: Builds the error message from the last failure and the
                number of tries. A delivery's ``explain_failure`` does this.

        Returns:
            What the step returned.

        Raises:
            ValueError: If the step still fails after every try, or fails in a
                way that trying again would not fix. The message says what to
                do next.

        Examples:
            >>> RetryPolicy().run(lambda: 1, lambda error, tries: "failed")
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
                    message = describe(error, tries)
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
        *,
        hints: Sequence[str] = (),
        retry_advice: str = RETRY_ADVICE,
        manual_advice: str | None = None,
    ) -> str:
        """Explain a failed download and what to try next.

        This knows nothing about any one publisher. A delivery passes in the
        tips that only apply to its own source.

        Args:
            selected: Facts about the chosen source and year.
            error: The last failure.
            tries: How many tries ran.
            hints: Extra tips from the source's delivery, shown first.
            retry_advice: What to say when a later try may work.
            manual_advice: What to say about getting the file another way, or
                None to suggest downloading it by hand and registering it.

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
        lines.extend(hints)
        if (
            error.retry_after is not None
            and error.retry_after > _LONGEST_RETRY_AFTER_SECONDS
        ):
            minutes = round(error.retry_after / 60)
            lines.append(
                f"- The server asked to wait about {minutes} minutes. Try again then."
            )
        elif error.retryable:
            lines.append(retry_advice)
        lines.append(
            f"- On a work or school network, a firewall or proxy may be blocking "
            f"{host}. Check that the address opens in a web browser, or ask your "
            "network team. Python uses the HTTPS_PROXY setting for proxies."
        )
        lines.append(
            manual_advice
            or (
                f"- Download the file by hand from {selected.landing_page}, then "
                f"add it with populations.register({selected.selection!r}, path)."
            )
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class DeliveredRaster:
    """A raster that was downloaded and checked, but not yet saved in the cache.

    Attributes:
        sha256: The SHA-256 fingerprint of the raster file.
        observed: Facts read directly from the raster.
        processing_note: A note on how the file was obtained.
        source_file_sha256: The fingerprint of the larger source file the
            raster was worked out from, if any.
    """

    sha256: str
    observed: Mapping[str, object]
    processing_note: str
    source_file_sha256: str | None = None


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
        refresh: Whether the caller asked to replace files that were saved.
        offline: Whether using the internet is forbidden.
    """

    source: SourceSpec
    selected: SelectionInfo
    partial_path: Path
    retry: RetryPolicy
    refresh: bool = False
    offline: bool = False

    @classmethod
    def for_source(
        cls,
        source: SourceSpec,
        selected: SelectionInfo,
        partial_path: Path,
        *,
        retry: RetryPolicy,
        refresh: bool = False,
        offline: bool = False,
        earthdata_token: str | None = None,
        landscan_form: LandScanForm | None = None,
    ) -> Delivery:
        """Pick the delivery class that matches how the source is published.

        Args:
            source: The catalog source being downloaded.
            selected: Facts about the chosen source and year.
            partial_path: A temporary place used while downloading.
            retry: How to retry network failures.
            refresh: Whether the caller asked to replace files that were saved.
            offline: Whether using the internet is forbidden.
            earthdata_token: Earthdata token, or None.
            landscan_form: The answers to send to ORNL's form, or None.

        Returns:
            A delivery ready to run.

        Examples:
            >>> Delivery.for_source  # doctest: +SKIP
        """
        key = (
            source.acquisition if source.acquisition == "earthdata" else source.delivery
        )
        kind = _DELIVERIES[key]
        delivery = kind._create(
            source=source,
            selected=selected,
            partial_path=partial_path,
            retry=retry,
            earthdata_token=earthdata_token,
            landscan_form=landscan_form,
        )
        return replace(delivery, refresh=refresh, offline=offline)

    @classmethod
    def _create(
        cls,
        *,
        source: SourceSpec,
        selected: SelectionInfo,
        partial_path: Path,
        retry: RetryPolicy,
        earthdata_token: str | None,
        landscan_form: LandScanForm | None,
    ) -> Delivery:
        """Build this kind of delivery, keeping only the options it uses.

        Subclasses that need an option override this to pick it up.

        Args:
            source: The catalog source being downloaded.
            selected: Facts about the chosen source and year.
            partial_path: A temporary place used while downloading.
            retry: How to retry network failures.
            earthdata_token: Earthdata token, or None. Ignored here.
            landscan_form: The answers to ORNL's form, or None. Ignored here.

        Returns:
            A delivery ready to run.

        Examples:
            >>> Delivery._create  # doctest: +SKIP
        """
        del earthdata_token, landscan_form
        return cls(
            source=source, selected=selected, partial_path=partial_path, retry=retry
        )

    def headers(self) -> dict[str, str] | None:
        """Return extra request headers, such as login details.

        Returns:
            None, because a plain download needs no sign-in.

        Examples:
            >>> delivery.headers()  # doctest: +SKIP
        """
        return None

    @property
    def retry_advice(self) -> str:
        """Return what to say when trying again later may work.

        Returns:
            One line that starts with ``"- "``.
        """
        return RETRY_ADVICE

    @property
    def manual_advice(self) -> str | None:
        """Return what to say about getting the file another way.

        Returns:
            One line that starts with ``"- "``, or None to suggest a hand
            download that is then registered.
        """
        return None

    def works_offline(self) -> bool:
        """Say whether this delivery can finish without the internet.

        Returns:
            False for a plain download, which always needs the internet.

        Examples:
            >>> delivery.works_offline()  # doctest: +SKIP
            False
        """
        return False

    def explain_failure(self, error: DownloadError, tries: int) -> str:
        """Explain a failed download, with tips that fit this source.

        Args:
            error: The last failure.
            tries: How many tries ran.

        Returns:
            The error message.

        Examples:
            >>> delivery.explain_failure(error, 3)  # doctest: +SKIP
        """
        return self.retry.explain(
            self.selected,
            error,
            tries,
            hints=self.failure_hints(error),
            retry_advice=self.retry_advice,
            manual_advice=self.manual_advice,
        )

    def failure_hints(self, error: DownloadError) -> tuple[str, ...]:
        """Return tips that depend on what went wrong.

        Args:
            error: The last failure.

        Returns:
            Lines that start with ``"- "``.

        Examples:
            >>> delivery.failure_hints(error)  # doctest: +SKIP
        """
        del error
        return ()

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
        headers = self.headers()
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
            self.explain_failure,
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
        headers = self.headers()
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
    """A ZIP file from NASA Earthdata, downloaded with the caller's token.

    Attributes:
        earthdata_token: The caller's token, or None to read the
            ``EARTHDATA_TOKEN`` environment variable.
    """

    earthdata_token: str | None = None

    @classmethod
    def _create(
        cls,
        *,
        source: SourceSpec,
        selected: SelectionInfo,
        partial_path: Path,
        retry: RetryPolicy,
        earthdata_token: str | None,
        landscan_form: LandScanForm | None,
    ) -> Delivery:
        """Build an Earthdata delivery that carries the caller's token.

        Args:
            source: The catalog source being downloaded.
            selected: Facts about the chosen source and year.
            partial_path: A temporary place used while downloading.
            retry: How to retry network failures.
            earthdata_token: Earthdata token, or None.
            landscan_form: The answers to ORNL's form. Ignored here.

        Returns:
            A delivery ready to run.

        Examples:
            >>> EarthdataDelivery._create  # doctest: +SKIP
        """
        del landscan_form
        return cls(
            source=source,
            selected=selected,
            partial_path=partial_path,
            retry=retry,
            earthdata_token=earthdata_token,
        )

    @staticmethod
    def authentication_headers(earthdata_token: str | None) -> dict[str, str]:
        """Return the sign-in header for an Earthdata download.

        The header is used for one request only.

        Args:
            earthdata_token: The token passed by the caller, or None to read
                the ``EARTHDATA_TOKEN`` environment variable.

        Returns:
            A header dictionary.

        Raises:
            ValueError: If no token was supplied.

        Examples:
            >>> EarthdataDelivery.authentication_headers("abc")
            {'Authorization': 'Bearer abc'}
        """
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

    def headers(self) -> dict[str, str]:
        """Return the sign-in header built from the caller's token.

        Returns:
            A header dictionary.

        Examples:
            >>> delivery.headers()  # doctest: +SKIP
        """
        return self.authentication_headers(self.earthdata_token)

    def failure_hints(self, error: DownloadError) -> tuple[str, ...]:
        """Suggest checking the token when Earthdata refuses the request.

        Args:
            error: The last failure.

        Returns:
            A tip about the token for HTTP 401 and 403, otherwise nothing.

        Examples:
            >>> delivery.failure_hints(error)  # doctest: +SKIP
        """
        if error.status in {401, 403}:
            return (
                "- Check your Earthdata token. Tokens expire after about 60 days; "
                "make a new one at https://urs.earthdata.nasa.gov.",
            )
        return ()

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
    """A ZIP file from ORNL, reached by filling in its download form first.

    Attributes:
        landscan_form: The answers to send to ORNL's form, or None to use the
            defaults.
    """

    landscan_form: LandScanForm | None = None

    @classmethod
    def _create(
        cls,
        *,
        source: SourceSpec,
        selected: SelectionInfo,
        partial_path: Path,
        retry: RetryPolicy,
        earthdata_token: str | None,
        landscan_form: LandScanForm | None,
    ) -> Delivery:
        """Build a LandScan delivery that carries the form answers.

        Args:
            source: The catalog source being downloaded.
            selected: Facts about the chosen source and year.
            partial_path: A temporary place used while downloading.
            retry: How to retry network failures.
            earthdata_token: Earthdata token. Ignored here.
            landscan_form: The answers to send to ORNL's form, or None.

        Returns:
            A delivery ready to run.

        Examples:
            >>> LandScanDelivery._create  # doctest: +SKIP
        """
        del earthdata_token
        return cls(
            source=source,
            selected=selected,
            partial_path=partial_path,
            retry=retry,
            landscan_form=landscan_form,
        )

    @property
    def retry_advice(self) -> str:
        """Say that a new run starts the file over, because ORNL's links expire.

        Returns:
            One line that starts with ``"- "``.
        """
        return (
            "- Run the same command again later. LandScan's download links "
            "expire, so a new run starts the file over. Pass retries= to try "
            "more times within one run."
        )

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
        if form.uses_default_email:
            warnings.warn(
                "Filling in ORNL's LandScan download form with the default email "
                "address. ORNL uses the answers to count who downloads LandScan, "
                "so please pass your own with landscan_email=..., "
                "landscan_primary_use=... and landscan_sector=....",
                UserWarning,
                stacklevel=2,
            )
        return self.retry.run(
            lambda: form.request_link(self.selected.year),
            self.explain_failure,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ChambersDelivery(Delivery):
    """A one-year raster worked out from one big multi-year NetCDF file.

    The big file is downloaded once from Zenodo and reused for every year. Each
    year is worked out from it by adding up its 14 age bands. Once the big file
    is saved, any year can be made without the internet.
    """

    @property
    def shared_directory(self) -> Path:
        """Return the folder that holds the shared source file.

        The year's own folder sits inside the source's folder, and the shared
        folder sits beside it.

        Returns:
            The folder path.
        """
        return self.partial_path.parent.parent / "source"

    @property
    def source_path(self) -> Path:
        """Return where the shared NetCDF file is saved.

        Returns:
            The file path.
        """
        return self.shared_directory / _CHAMBERS_FILENAME

    @property
    def source_receipt(self) -> Receipt:
        """Return the receipt that belongs to the shared file.

        Returns:
            The receipt, which may not exist on disk yet.
        """
        return Receipt(
            self.source_path,
            self.source_path.with_suffix(f"{self.source_path.suffix}.json"),
        )

    @property
    def source_partial(self) -> Path:
        """Return the temporary file used while the shared file downloads.

        Returns:
            The file path.
        """
        return self.shared_directory / f"{_CHAMBERS_FILENAME}.partial"

    @property
    def manual_advice(self) -> str:
        """Say that a hand download cannot be registered in place of a year.

        Returns:
            One line that starts with ``"- "``.
        """
        return (
            f"- Check that {self.selected.landing_page} is up. Chambers files can "
            "only be made from the package's own download of the shared source "
            "file."
        )

    @property
    def processing_note(self) -> str:
        """Describe how the file was obtained, for the receipt.

        Returns:
            The receipt's processing note.
        """
        return (
            "Worked out from the one saved NetCDF-4 source by adding up the "
            "selected year's 14 age bands, one block of cells at a time."
        )

    def works_offline(self) -> bool:
        """Say whether the shared file is saved and no refresh was asked for.

        Returns:
            True if every year can be worked out from the saved file.

        Examples:
            >>> delivery.works_offline()  # doctest: +SKIP
            True
        """
        if self.refresh:
            return False
        return self.source_receipt.verified(selection=None) is not None

    def fetch(self) -> DeliveredRaster:
        """Make sure the shared file is saved, then work out this year from it.

        Returns:
            The checked raster's fingerprint, facts and processing note, with
            the fingerprint of the shared file. The raster stays at
            ``partial_path`` for the caller to move into place.

        Raises:
            OSError: If a file cannot be read or written. The unfinished file
                is removed first.
            ValueError: If offline mode has no saved copy of the shared file,
                another process holds its lock for too long, or the new raster
                fails its checks.

        Examples:
            >>> delivery.fetch()  # doctest: +SKIP
        """
        self.shared_directory.mkdir(parents=True, exist_ok=True)
        lock = CacheLock(self.shared_directory / ".lock")
        with lock.hold(
            "Timed out waiting for another process to finish the Chambers source."
        ):
            source_sha256 = self._ensure_shared_source()
        try:
            derive_chambers_year(
                self.source_path, self.partial_path, self.selected.year
            )
            observed = validate_catalog_raster(
                self.partial_path,
                self.source,
                self.selected.year,
                require_year_marker=True,
            )
            sha256 = sha256_file(self.partial_path)
        except (OSError, ValueError):
            remove_if_file(self.partial_path)
            raise
        return DeliveredRaster(
            sha256,
            observed,
            self.processing_note,
            source_file_sha256=source_sha256,
        )

    def _ensure_shared_source(self) -> str:
        """Download the shared file unless a checked copy is already saved.

        Returns:
            The fingerprint of the shared file.

        Raises:
            ValueError: If offline mode has no saved copy of the shared file.

        Examples:
            >>> delivery._ensure_shared_source()  # doctest: +SKIP
            '...'
        """
        # Imported here because the installer imports this module.
        from population_exposure.populations._installer import Installer

        if self.refresh:
            remove_if_file(self.source_partial)
        saved = None if self.refresh else self.source_receipt.verified(selection=None)
        if saved is None:
            if self.offline:
                raise ValueError(
                    f"Offline mode made no internet request, but "
                    f"{self.selected.selection!r} has no saved or registered "
                    "raster that passed the checks. Run populations.download() "
                    "while online, or run populations.register() first."
                )
            result = self._download(
                self.selected.official_url, self.source_partial, self.headers()
            )
            saved = Installer(self.source_path, self.source_receipt.path).install(
                self.source_partial,
                info=self.selected,
                sha256=result.sha256,
                observed={
                    "format": "NetCDF-4",
                    "variable": "demographic_totals",
                    "year_coverage": "1950-2020",
                    "age_bands": 14,
                },
                processing_note=(
                    "Downloaded once from Zenodo record 6011021, which never "
                    "changes, so it can be reused for every requested year."
                ),
            )
        sha256 = saved.get("local_sha256")
        assert isinstance(sha256, str)
        return sha256


_DELIVERIES: dict[str, type[Delivery]] = {
    "geotiff": Delivery,
    "zip": ArchiveDelivery,
    "earthdata": EarthdataDelivery,
    "landscan": LandScanDelivery,
    "chambers": ChambersDelivery,
}
